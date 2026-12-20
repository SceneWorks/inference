//! Adaptive speculative decoding policy: candidate pool resolution, per-step cost accounting,
//! dynamic depth adaptation, and bounded mid-request proposer switching (feature SW-F357,
//! story SW-7237).
//!
//! Both native engines (`mlx-llm` and `candle-llm`) drive this one backend-neutral controller
//! under [`Speculative::Auto`](crate::Speculative::Auto):
//!
//! * **Candidate pool ([`resolve_auto_candidates`])**: evaluates plain decode (`none`), `mtp`,
//!   `prompt_lookup`, compatible resident `draft_model` (within its context window), and eligible
//!   installed `block_draft` (DFlash2 / DSpine) from [`TextLlmCapabilities`](crate::TextLlmCapabilities).
//!   Never selects an unadvertised proposer or an out-of-context draft model.
//! * **Cost-aware decisions ([`StepCost`], [`AdaptiveSpeculativeController`])**: accounts for
//!   proposal, verification, rollback, and synchronization costs (`total_ns / committed_tokens`),
//!   skipping per-shape warm-up steps ([`SHAPE_WARMUP_STEPS`]) and filtering host stalls
//!   ([`STALL_STEP_FACTOR`](super::STALL_STEP_FACTOR)), while keeping MLX's pipelined-plain guard ([`PlainDecode::MlxPipelined`]).
//! * **Depth from the steps it ran**: a step's first drafts do not depend on how many follow, so the
//!   steps run at a depth also say what each shallower one would have accepted; with that depth's
//!   measured cost they say which is faster (SW-7386). A shallower depth is measured before it
//!   replaces one that gains, and that one is tried again before drafting stops.
//! * **Bounded adaptation without oscillation**: resizes proposal depth within advertised and
//!   provisioned bounds (`1..=max_depth`), switches proposers via bounded probing
//!   ([`ADAPTIVE_PROBE_STEPS`]) with improvement hysteresis ([`ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN`]),
//!   enforces cooldown ([`ADAPTIVE_COOLDOWN_VERIFIES`]), caps total depth changes and switches per
//!   request, remembers ruled-out arms, and caps regressed depth growth so oscillation cannot occur.
//! * **Pausing, not giving up**: a proposer that loses to plain decoding pauses drafting (SW-7386).
//!   While the request decodes plain, prompt lookup is judged on what it would have proposed, and a
//!   proposer that runs a model is tried for a few steps at a time, the more rarely the more it
//!   loses; either drafts again once it gains.
//! * **Authoritative explicit controls**: explicit `off` and `{proposer, depth}` never resize,
//!   probe, switch, or demote, while still producing a structured [`AdaptiveSpeculativeReport`].

use super::{
    demotion_threshold, ngram_propose, DemotionBasis, MonitorDecision, PlainDecode, ProposerKind,
    Stretch, TimedStep, ACCEPTANCE_PROBE_VERIFIES, AUTO_BLOCK_DRAFT_NOT_ADMITTED, CLEAR_LOSS_GAIN,
    CLEAR_LOSS_MAX_TIMED_STEPS, CLEAR_LOSS_MIN_TIMED_STEPS, MEASURED_GAIN_MARGIN,
    MIN_TIMED_WINDOW_STEPS, PLAIN_PROBE_MAX_STEPS, PLAIN_PROBE_STEPS, PROMPT_LOOKUP_DEMOTE_BELOW,
    PROMPT_LOOKUP_MAX_NGRAM, SHAPE_WARMUP_STEPS,
};

/// Fallback named when `auto`'s compatible draft model did not fit this request's memory and
/// `auto` resolved again without it (SW-7237): a request `auto` would admit without a draft
/// model is never refused for it.
pub const AUTO_DRAFT_MODEL_NOT_ADMITTED: &str = "speculative: auto's draft model did not fit this \
     request's memory; resolved without it";

/// Verify steps in a bounded alternate-proposer probe: shape warm-up plus four timed steps.
pub const ADAPTIVE_PROBE_STEPS: u32 = SHAPE_WARMUP_STEPS + 4;

/// Minimum post-warmup timed steps required for a timed probe comparison to decide.
pub const ADAPTIVE_PROBE_MIN_TIMED_STEPS: u32 = 2;

/// Minimum verify steps between mid-request depth changes or proposer switches (anti-oscillation).
pub const ADAPTIVE_COOLDOWN_VERIFIES: u32 = 8;

/// Hard cap on mid-request proposal depth changes per request (anti-oscillation).
pub const ADAPTIVE_MAX_DEPTH_CHANGES: u32 = 6;

/// Hard cap on mid-request proposer switches per request, including fallback to plain.
pub const ADAPTIVE_MAX_SWITCHES: u32 = 4;

/// Acceptance ratio (`accepted / proposed`) and depth saturation (`accepted / (verifies * depth)`)
/// at or above which depth may grow toward `max_depth`.
pub const ADAPTIVE_GROW_ACCEPTANCE_RATIO: f64 = 0.75;

/// Minimum fraction of the depth window (`proposed / (verifies * depth)`) that must be filled
/// before depth may grow. Fixed-width proposers always have fill ratio `1.0`; for variable-width
/// `prompt_lookup`, this prevents growing depth when matches only partially fill the current depth.
pub const ADAPTIVE_GROW_FILL_RATIO: f64 = 0.80;

/// Acceptance ratio (`accepted / proposed`) below which a depth that gains is compared with
/// shallower ones (when `accepted > 0`).
pub const ADAPTIVE_SHRINK_ACCEPTANCE_RATIO: f64 = 0.35;

/// The most steps at the active depth that judge it: eight windows' worth, the newest. More would
/// hold on to a proposer that stopped gaining for longer; fewer give up more of those whose
/// acceptance is lumpy.
const DEPTH_STEPS: usize = 8 * ACCEPTANCE_PROBE_VERIFIES as usize;

/// Plain-step times kept, the newest.
const PLAIN_STEPS: usize = ACCEPTANCE_PROBE_VERIFIES as usize;

/// What a paused proposer must gain over plain decoding to draft again.
const RESUME_GAIN: f64 = 1.05;

/// Plain tokens before the first try of a paused proposer that runs a model.
const FIRST_ATTEMPT_WAIT_TOKENS: u32 = 48;

/// Verify steps of one such try, and those after which it ends where nothing was accepted.
const ATTEMPT_STEPS: usize = 8;
const ATTEMPT_DRY_STEPS: usize = 2;

/// The share of a pause's plain decoding its tries may cost: a try that lost `n` plain steps is
/// followed by `n` over this many plain tokens, within the bounds, before the next one.
const ATTEMPT_LOSS_SHARE: f64 = 0.03;
const ATTEMPT_WAIT_TOKENS: (f64, f64) = (32.0, 512.0);

/// The imagined steps whose gain together decides that prompt lookup drafts again: the fewer at
/// first, twice as many after each time it resumed and lost, up to the most.
const LOOKUP_WATCH_STEPS: usize = 8;
const LOOKUP_WATCH_MAX_STEPS: usize = 64;

/// How many standard errors below their mean those steps must still gain: one lucky match in a few
/// steps is not a text lookup can continue.
const LOOKUP_RESUME_Z: f64 = 1.3;

/// Relative reduction in `ns / committed_token` an alternate proposer probe must achieve over
/// the incumbent to commit a mid-request switch, and a shallower depth over a depth that gains to
/// replace it (8% hysteresis margin).
pub const ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN: f64 = 0.08;

/// Relative increase in `tokens / verify` required on an untimed run for an alternate proposer
/// probe to commit a switch over the incumbent.
pub const ADAPTIVE_UNTIMED_SWITCH_GAIN: f64 = 1.25;

/// Consecutive steps where CPU `prompt_lookup` peek finds a match challenging the incumbent depth
/// before triggering a bounded probe from a GPU proposer to `prompt_lookup`.
pub const ADAPTIVE_LOOKUP_TRIGGER_MATCHES: u32 = 3;

/// Minimum incumbent verify steps observed before a GPU proposer may be interrupted to probe
/// `prompt_lookup`.
pub const ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES: u32 = 4;

/// Incumbent acceptance ratio (`accepted / proposed`) at or above which a GPU proposer is
/// considered near saturation and will not be interrupted to probe `prompt_lookup` on MLX.
pub const ADAPTIVE_LOOKUP_MAX_INCUMBENT_ACCEPT_RATIO: f64 = 0.70;

/// Stricter incumbent acceptance-ratio ceiling on Candle/CUDA, where probing variable-width
/// `prompt_lookup` incurs eager CUDA graph warm-ups and captures for new verify shapes.
pub const ADAPTIVE_LOOKUP_MAX_INCUMBENT_ACCEPT_RATIO_CANDLE: f64 = 0.55;

/// Consecutive zero-acceptance steps under `prompt_lookup` before probing an eligible synced
/// GPU proposer (if one is available and not ruled out).
pub const ADAPTIVE_LOOKUP_DRY_STEPS: u32 = 4;

/// Maximum trailing history tokens scanned by [`ngram_peek_match_len`] so CPU match peeking
/// stays O(1) bounded even on long prompts.
pub const NGRAM_PEEK_WINDOW_TOKENS: usize = 2048;

/// Most tokens of hidden rows an engine keeps for an `mtp` or block-draft proposer that is not
/// drafting: it catches the proposer up on them then, which bounds their memory.
pub const MAX_MTP_CATCHUP_TOKENS: usize = 128;

/// Most tokens a `draft_model` that is not drafting falls behind by: the engine catches it up on
/// them then, which bounds the width of that forward.
pub const MAX_DRAFT_CATCHUP_TOKENS: usize = 256;

/// Path-normalized tree acceptance ratio (`accepted / (tree_steps * depth)`) below which a
/// 16-row adaptive tree steps down to the 8-row bucket (`SW-7354 AC3`).
pub const ADAPTIVE_TREE_SHRINK_ACCEPTANCE_RATIO: f64 = 0.25;

/// Path-normalized tree acceptance ratio (`accepted / (tree_steps * depth)`) below which an
/// 8-row adaptive tree disables tree verification back to linear (`0`) (`SW-7354 AC3`).
pub const ADAPTIVE_TREE_DISABLE_ACCEPTANCE_RATIO: f64 = 0.12;

/// Path-normalized tree acceptance ratio (`accepted / (tree_steps * depth)`) at or above which
/// an 8-row adaptive tree promotes to the 16-row bucket when provisioned headroom and measured
/// gain permit (`SW-7354 AC3`).
pub const ADAPTIVE_TREE_GROW_ACCEPTANCE_RATIO: f64 = 0.50;

/// Hard cap on mid-request tree width changes (`16 <-> 8 -> 0`) per request (anti-oscillation).
pub const ADAPTIVE_MAX_TREE_RESIZES: u32 = 6;

/// Zero-cost-on-GPU CPU check: how many draft tokens `prompt_lookup` would propose at the end of
/// `tokens`, scanning at most the trailing `max_window` tokens (0 = full history).
pub fn ngram_peek_match_len(
    tokens: &[i32],
    max_ngram: usize,
    max_proposal: usize,
    max_window: usize,
) -> usize {
    let slice = if max_window > 0 && tokens.len() > max_window {
        &tokens[tokens.len() - max_window..]
    } else {
        tokens
    };
    ngram_propose(slice, max_ngram, max_proposal).len()
}

/// Whether a request's memory refusal `error` withdraws `auto`'s draft model: the request asked
/// for `auto`, the route priced `draft_model`, and the refusal is request memory exhaustion.
pub fn withdraws_auto_draft_model(
    mode: crate::Speculative,
    route: ProposerKind,
    error: &crate::Error,
) -> bool {
    mode == crate::Speculative::Auto
        && route == ProposerKind::DraftModel
        && matches!(error, crate::Error::RequestResourceExhausted(_))
}

/// The fallback a request names when its MTP route did not fit the request's memory and it
/// resolved again without the head.
pub const MTP_NOT_ADMITTED: &str = "speculative: drafting with the MTP head did not fit this \
     request's memory; resolved without it";

/// The fallback a request names when prompt lookup did not fit its memory either, at any depth.
pub const PROMPT_LOOKUP_NOT_ADMITTED: &str = "speculative: prompt lookup did not fit this \
     request's memory; resolved without it";

/// The fallback an `auto` request names when `proposer` fit its memory only at a shallower depth
/// than the recommended one.
pub fn auto_depth_not_admitted(proposer: ProposerKind, recommended: u32, admitted: u32) -> String {
    format!(
        "speculative: {} at depth {recommended} did not fit this request's memory; drafting at \
         depth {admitted}",
        proposer.label()
    )
}

/// Whether a request's memory refusal `error` withdraws the MTP head its `route` priced.
pub fn withdraws_mtp(route: ProposerKind, error: &crate::Error) -> bool {
    route == ProposerKind::Mtp && matches!(error, crate::Error::RequestResourceExhausted(_))
}

/// One eligible proposer candidate in an [`AutoSpeculativePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AutoCandidate {
    /// The proposer (`none` for plain decode).
    pub proposer: ProposerKind,
    /// Starting / recommended draft depth (`0` for plain decode).
    pub recommended_depth: u32,
    /// Maximum advertised / eligible draft depth (`0` for plain decode).
    pub max_depth: u32,
}

impl AutoCandidate {
    /// Plain token-at-a-time decode candidate.
    pub const fn plain() -> Self {
        Self {
            proposer: ProposerKind::None,
            recommended_depth: 0,
            max_depth: 0,
        }
    }
}

/// Request-scoped inputs to [`resolve_auto_candidates`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutoCandidateContext {
    /// Whether recorded evidence prefers a resident block draft ahead of MTP / draft model
    /// (SW-7200, SW-7413).
    pub auto_prefers_block_draft: bool,
    /// Whether recorded evidence prefers a resident draft model (e.g. Gemma 4 KV-shared
    /// assistant) ahead of a resident block draft when both are loaded (SW-7413 AC2). Ignored
    /// when `auto_prefers_block_draft` is also true.
    pub auto_prefers_draft_model: bool,
    /// Whether a resident block draft was withheld because request memory admission refused it.
    pub block_draft_withheld: bool,
    /// Whether a resident draft model was withheld because request memory admission refused it.
    pub draft_model_withheld: bool,
    /// Resident draft model's context window (`0` = unbounded).
    pub draft_context: usize,
    /// Request prompt token count (used to check `draft_model` context eligibility).
    pub prompt_tokens: usize,
    /// Requested maximum generated tokens (used to check `draft_model` context eligibility).
    pub max_new_tokens: u32,
}

/// Resolved candidate pool for [`Speculative::Auto`](crate::Speculative::Auto): all eligible
/// advertised proposers in preference order, terminated by plain decode (`none`), plus any
/// diagnostic reasons for excluded candidates or staying plain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoSpeculativePlan {
    /// Eligible candidates in priority order; always ends with [`AutoCandidate::plain`].
    pub candidates: Vec<AutoCandidate>,
    /// Diagnostic fallback reasons (e.g. withheld drafts, out-of-context draft model, or no
    /// advertised proposer).
    pub fallbacks: Vec<String>,
}

impl AutoSpeculativePlan {
    /// The highest-priority eligible candidate (`AutoCandidate::plain()` if none).
    pub fn primary(&self) -> AutoCandidate {
        self.candidates
            .first()
            .copied()
            .unwrap_or_else(AutoCandidate::plain)
    }

    /// Look up an eligible candidate by proposer kind.
    pub fn candidate(&self, kind: ProposerKind) -> Option<AutoCandidate> {
        self.candidates.iter().copied().find(|c| c.proposer == kind)
    }

    /// The candidate kinds in priority order.
    pub fn kinds(&self) -> Vec<ProposerKind> {
        self.candidates.iter().map(|c| c.proposer).collect()
    }

    /// Maximum depth across all non-plain candidates (`0` when only plain decode is eligible).
    pub fn max_depth(&self) -> u32 {
        self.candidates
            .iter()
            .map(|c| c.max_depth)
            .max()
            .unwrap_or(0)
    }

    /// Construct a single-proposer plan (plus plain decode) for direct engine callers that did
    /// not pre-resolve a full capability pool.
    pub fn single(proposer: ProposerKind, recommended_depth: u32, max_depth: u32) -> Self {
        if proposer == ProposerKind::None || recommended_depth == 0 {
            return Self {
                candidates: vec![AutoCandidate::plain()],
                fallbacks: Vec::new(),
            };
        }
        let max_depth = max_depth.max(recommended_depth).max(1);
        let recommended_depth = recommended_depth.clamp(1, max_depth);
        Self {
            candidates: vec![
                AutoCandidate {
                    proposer,
                    recommended_depth,
                    max_depth,
                },
                AutoCandidate::plain(),
            ],
            fallbacks: Vec::new(),
        }
    }

    /// Return a copy of this plan preserving all candidates and clamping every non-plain
    /// candidate's `max_depth` (and `recommended_depth`) to `cap.max(1)`.
    pub fn clamped_to(mut self, cap: u32) -> Self {
        for c in &mut self.candidates {
            if c.proposer != ProposerKind::None {
                let bound = cap.max(1);
                c.max_depth = c.max_depth.min(bound).max(1);
                c.recommended_depth = c.recommended_depth.clamp(1, c.max_depth);
            }
        }
        self
    }
}

/// Resolve all eligible `auto` candidates from `capabilities` and `ctx` (SW-7237 E1/AC1).
///
/// Considers:
/// * `block_draft` (when advertised and not withheld; ranked before `mtp` when
///   `ctx.auto_prefers_block_draft`, otherwise after `mtp`);
/// * `mtp` (when advertised);
/// * `draft_model` (when advertised, not withheld, and fits `ctx.draft_context` for
///   `prompt_tokens + max_new_tokens + depth + 1`);
/// * `prompt_lookup` (when advertised — zero GPU memory, always eligible alongside GPU proposers);
/// * `none` (plain decode baseline / fallback).
///
/// Never includes any unadvertised proposer.
pub fn resolve_auto_candidates(
    capabilities: &crate::TextLlmCapabilities,
    ctx: AutoCandidateContext,
) -> AutoSpeculativePlan {
    use crate::SpeculativeProposer;

    let mut candidates = Vec::new();
    let mut fallbacks = Vec::new();

    if ctx.block_draft_withheld {
        fallbacks.push(AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_string());
    }
    if ctx.draft_model_withheld {
        fallbacks.push(AUTO_DRAFT_MODEL_NOT_ADMITTED.to_string());
    }

    let push_advertised = |candidates: &mut Vec<AutoCandidate>, proposer: SpeculativeProposer| {
        if let Some(cap) = capabilities.proposer(proposer) {
            let max_depth = cap.max_depth.max(1);
            let recommended_depth = cap.recommended_depth.clamp(1, max_depth);
            candidates.push(AutoCandidate {
                proposer: proposer.into(),
                recommended_depth,
                max_depth,
            });
        }
    };

    let push_draft_model = |candidates: &mut Vec<AutoCandidate>, fallbacks: &mut Vec<String>| {
        if ctx.draft_model_withheld {
            return;
        }
        if let Some(cap) = capabilities.proposer(SpeculativeProposer::DraftModel) {
            let base = ctx
                .prompt_tokens
                .saturating_add(ctx.max_new_tokens as usize)
                .saturating_add(1);
            let max_depth = cap.max_depth.max(1);
            let rec_depth = cap.recommended_depth.clamp(1, max_depth);
            let fits = |depth: u32| {
                ctx.draft_context == 0 || base.saturating_add(depth as usize) <= ctx.draft_context
            };
            if fits(1) {
                let eligible_max = if ctx.draft_context == 0 {
                    max_depth
                } else {
                    let room = ctx.draft_context.saturating_sub(base);
                    max_depth
                        .min(u32::try_from(room).unwrap_or(u32::MAX))
                        .max(1)
                };
                candidates.push(AutoCandidate {
                    proposer: ProposerKind::DraftModel,
                    recommended_depth: rec_depth.min(eligible_max).max(1),
                    max_depth: eligible_max,
                });
            } else {
                fallbacks.push(format!(
                    "speculative: `draft_model` excluded from `auto`: prompt ({} tokens) + \
                         requested generation ({}) + verify step exceeds draft context window {}",
                    ctx.prompt_tokens, ctx.max_new_tokens, ctx.draft_context
                ));
            }
        }
    };

    let prefer_block_early = ctx.auto_prefers_block_draft && !ctx.block_draft_withheld;
    let prefer_draft_early = !prefer_block_early && ctx.auto_prefers_draft_model;
    if prefer_block_early {
        push_advertised(&mut candidates, SpeculativeProposer::BlockDraft);
    } else if prefer_draft_early {
        push_draft_model(&mut candidates, &mut fallbacks);
    }
    push_advertised(&mut candidates, SpeculativeProposer::Mtp);
    if !prefer_block_early && !ctx.block_draft_withheld {
        push_advertised(&mut candidates, SpeculativeProposer::BlockDraft);
    }
    if !prefer_draft_early {
        push_draft_model(&mut candidates, &mut fallbacks);
    }

    push_advertised(&mut candidates, SpeculativeProposer::PromptLookup);

    if candidates.is_empty() {
        fallbacks.push(format!(
            "{} ({})",
            super::AUTO_FOUND_NO_PROPOSER,
            super::NO_PROPOSER_ADVERTISED
        ));
    }

    candidates.push(AutoCandidate::plain());
    AutoSpeculativePlan {
        candidates,
        fallbacks,
    }
}

/// Measured cost components for one decode step (nanoseconds + host sync count).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StepCost {
    /// Time spent proposing drafts (nanoseconds), including any proposer catch-up replay.
    pub proposal_ns: u64,
    /// Time spent running the target verify forward (nanoseconds).
    pub verify_ns: u64,
    /// Time spent recovering cache / replaying rejected prefixes (nanoseconds).
    pub rollback_ns: u64,
    /// Time spent in host synchronization and decision readback (nanoseconds).
    pub sync_ns: u64,
    /// Portion of this step spent on one-time proposer catch-up / switching overhead
    /// (nanoseconds, already included in `proposal_ns` and `total_ns`). Tracked separately from
    /// steady-state per-step time so `Stretch::of` stall filtering never discards real switch-back
    /// catch-up work when judging an alternate-proposer probe or post-switch window.
    #[serde(default)]
    pub switch_overhead_ns: u64,
    /// End-to-end step wall time (nanoseconds), encompassing catch-up, proposal, verify, sync,
    /// rollback, and proposer commit.
    pub total_ns: u64,
    /// Device->host synchronizations executed during this step.
    pub host_syncs: u64,
}

impl StepCost {
    /// Construct a `StepCost` when only total step wall time is available.
    pub const fn from_total(total_ns: u64) -> Self {
        Self {
            proposal_ns: 0,
            verify_ns: 0,
            rollback_ns: 0,
            sync_ns: 0,
            switch_overhead_ns: 0,
            total_ns,
            host_syncs: 0,
        }
    }

    /// Effective total cost in nanoseconds: `total_ns` if populated, else the component sum.
    pub const fn effective_total_ns(self) -> u64 {
        if self.total_ns > 0 {
            self.total_ns
        } else {
            self.proposal_ns
                .saturating_add(self.verify_ns)
                .saturating_add(self.rollback_ns)
                .saturating_add(self.sync_ns)
        }
    }
}

/// Aggregate step cost breakdown across a request's measured decode steps (SW-7237 AC1/AC3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveCostSummary {
    /// Summed proposal time (nanoseconds).
    pub proposal_ns: u64,
    /// Summed target verify forward time (nanoseconds).
    pub verify_ns: u64,
    /// Summed rollback and replay recovery time (nanoseconds).
    pub rollback_ns: u64,
    /// Summed host synchronization / readback time (nanoseconds).
    pub sync_ns: u64,
    /// Summed end-to-end decode step time (nanoseconds).
    pub total_ns: u64,
    /// Summed device->host synchronizations across measured steps.
    pub host_syncs: u64,
    /// Total tokens committed across measured steps.
    pub committed_tokens: u64,
}

impl AdaptiveCostSummary {
    /// Record one step's costs and committed tokens.
    pub fn record(&mut self, cost: StepCost, committed_tokens: u64) {
        self.proposal_ns = self.proposal_ns.saturating_add(cost.proposal_ns);
        self.verify_ns = self.verify_ns.saturating_add(cost.verify_ns);
        self.rollback_ns = self.rollback_ns.saturating_add(cost.rollback_ns);
        self.sync_ns = self.sync_ns.saturating_add(cost.sync_ns);
        self.total_ns = self.total_ns.saturating_add(cost.effective_total_ns());
        self.host_syncs = self.host_syncs.saturating_add(cost.host_syncs);
        self.committed_tokens = self.committed_tokens.saturating_add(committed_tokens);
    }

    /// Summed proposal time in milliseconds.
    pub fn proposal_ms(&self) -> f64 {
        self.proposal_ns as f64 / 1e6
    }

    /// Summed verification time in milliseconds.
    pub fn verify_ms(&self) -> f64 {
        self.verify_ns as f64 / 1e6
    }

    /// Summed rollback / replay recovery time in milliseconds.
    pub fn rollback_ms(&self) -> f64 {
        self.rollback_ns as f64 / 1e6
    }

    /// Summed synchronization / readback time in milliseconds.
    pub fn sync_ms(&self) -> f64 {
        self.sync_ns as f64 / 1e6
    }

    /// Summed total step time in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1e6
    }

    /// Milliseconds per committed token, or `None` when no tokens were committed.
    pub fn ms_per_committed_token(&self) -> Option<f64> {
        (self.committed_tokens > 0 && self.total_ns > 0)
            .then(|| self.total_ms() / self.committed_tokens as f64)
    }
}

/// Kind of decision recorded in [`AdaptiveSpeculativeReport::events`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveEventKind {
    /// Initial proposer and depth selected at request start.
    Selected,
    /// `auto` stayed on plain decoding (reason names why).
    StayedPlain,
    /// Bounded probe of an alternate proposer started, or a short try of the paused one (from
    /// `none`).
    ProbeStarted,
    /// Alternate proposer probe beat incumbent (or incumbent failed); switched active proposer.
    /// From `none`: the paused proposer gains again, and drafting resumed.
    ProposerSwitched,
    /// Alternate proposer probe did not beat incumbent; reverted and ruled out alternate. To
    /// `none`: a try of the paused proposer did not gain, and the pause goes on.
    ProbeReverted,
    /// Proposal depth increased within advertised limits.
    DepthIncreased,
    /// Proposal depth decreased within advertised limits.
    DepthDecreased,
    /// Tree verification width promoted within `[8, 16]` bounds (SW-7354).
    TreeIncreased,
    /// Tree verification width downsized within `[8, 16]` bounds (SW-7354).
    TreeDecreased,
    /// Tree verification disabled mid-request back to linear verification (SW-7354).
    TreeDisabled,
    /// The proposer lost to plain decoding, or the request starts plain: drafting is paused, until a
    /// [`ProposerSwitched`](Self::ProposerSwitched) from `none` if one follows.
    FallbackToPlain,
}

impl AdaptiveEventKind {
    /// Stable lower-case label for JSON and UI rendering.
    pub fn label(self) -> &'static str {
        match self {
            AdaptiveEventKind::Selected => "selected",
            AdaptiveEventKind::StayedPlain => "stayed_plain",
            AdaptiveEventKind::ProbeStarted => "probe_started",
            AdaptiveEventKind::ProposerSwitched => "proposer_switched",
            AdaptiveEventKind::ProbeReverted => "probe_reverted",
            AdaptiveEventKind::DepthIncreased => "depth_increased",
            AdaptiveEventKind::DepthDecreased => "depth_decreased",
            AdaptiveEventKind::TreeIncreased => "tree_increased",
            AdaptiveEventKind::TreeDecreased => "tree_decreased",
            AdaptiveEventKind::TreeDisabled => "tree_disabled",
            AdaptiveEventKind::FallbackToPlain => "fallback_to_plain",
        }
    }
}

/// One measured adaptive decision during a generation request (SW-7237 AC3/E4).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveSpeculativeEvent {
    /// Generated tokens committed so far when the event occurred.
    pub token_offset: u64,
    /// Verify steps completed when the event occurred.
    pub verify_step: u64,
    /// Event kind.
    pub kind: AdaptiveEventKind,
    /// Effective proposer before this event.
    pub from_proposer: ProposerKind,
    /// Effective depth before this event (`0` for plain).
    pub from_depth: u32,
    /// Effective proposer after this event.
    pub to_proposer: ProposerKind,
    /// Effective depth after this event (`0` for plain).
    pub to_depth: u32,
    /// Human- and machine-readable reason for the decision.
    pub reason: String,
}

/// Per-request adaptive speculative telemetry carried on [`DecodeReport`](crate::DecodeReport).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveSpeculativeReport {
    /// `true` when `Speculative::Auto` drove adaptive policy; `false` for explicit `off` or
    /// explicit `{proposer, depth}`.
    pub adaptive: bool,
    /// Eligible candidate proposers considered for this request (in preference order).
    pub candidates: Vec<ProposerKind>,
    /// Effective proposer at decode start. One that
    /// [starts plain](AdaptiveSpeculativeController::starting_plain) has not run yet.
    pub initial_proposer: ProposerKind,
    /// Effective depth at decode start (`0` for plain).
    pub initial_depth: u32,
    /// Effective proposer at decode end.
    pub final_proposer: ProposerKind,
    /// Effective depth at decode end (`0` for plain).
    pub final_depth: u32,
    /// Number of mid-request depth changes.
    pub depth_changes: u32,
    /// Number of mid-request proposer switches (including every pause and every return from one).
    pub proposer_switches: u32,
    /// Ordered decision trail for every selection, probe, resize, switch, and fallback.
    pub events: Vec<AdaptiveSpeculativeEvent>,
    /// Why the request ran plain, or why it ended in a pause of its proposer. `None` where it
    /// ended drafting.
    pub plain_reason: Option<String>,
    /// Aggregate cost summary across measured steps, if timed.
    pub cost: Option<AdaptiveCostSummary>,
    /// Steps served by the zero-latency per-step prompt-lookup cascade ahead of `BlockDraft`
    /// (SW-7360).
    #[serde(default)]
    pub lookup_cascade_steps: u64,
    /// Draft tokens accepted on prompt-lookup cascade steps (SW-7360).
    #[serde(default)]
    pub lookup_cascade_accepted: u64,
}

impl AdaptiveSpeculativeReport {
    /// Report for an explicit non-adaptive request (`Speculative::Off` or explicit
    /// `Speculative::Proposer`), optionally carrying a `plain_reason` (e.g. `off` or fallback)
    /// and measured cost summary.
    pub fn explicit(
        proposer: ProposerKind,
        depth: u32,
        plain_reason: Option<String>,
        cost: Option<AdaptiveCostSummary>,
    ) -> Self {
        let effective_depth = if proposer == ProposerKind::None {
            0
        } else {
            depth
        };
        let reason = if proposer == ProposerKind::None {
            plain_reason
                .clone()
                .unwrap_or_else(|| "explicitly decoded without a proposer".into())
        } else {
            format!("explicit `{}` at depth {effective_depth}", proposer.label())
        };
        let kind = if proposer == ProposerKind::None {
            AdaptiveEventKind::StayedPlain
        } else {
            AdaptiveEventKind::Selected
        };
        Self {
            adaptive: false,
            candidates: vec![proposer],
            initial_proposer: proposer,
            initial_depth: effective_depth,
            final_proposer: proposer,
            final_depth: effective_depth,
            depth_changes: 0,
            proposer_switches: 0,
            events: vec![AdaptiveSpeculativeEvent {
                token_offset: 0,
                verify_step: 0,
                kind,
                from_proposer: proposer,
                from_depth: effective_depth,
                to_proposer: proposer,
                to_depth: effective_depth,
                reason,
            }],
            plain_reason: (proposer == ProposerKind::None)
                .then_some(plain_reason.unwrap_or_else(|| "speculative: off".into())),
            cost,
            lookup_cascade_steps: 0,
            lookup_cascade_accepted: 0,
        }
    }

    /// Report for an `Auto` request that stayed on plain decoding before the decode loop began.
    pub fn auto_stayed_plain(reason: impl Into<String>, candidates: Vec<ProposerKind>) -> Self {
        let reason = reason.into();
        let candidates = if candidates.is_empty() {
            vec![ProposerKind::None]
        } else {
            candidates
        };
        Self {
            adaptive: true,
            candidates,
            initial_proposer: ProposerKind::None,
            initial_depth: 0,
            final_proposer: ProposerKind::None,
            final_depth: 0,
            depth_changes: 0,
            proposer_switches: 0,
            events: vec![AdaptiveSpeculativeEvent {
                token_offset: 0,
                verify_step: 0,
                kind: AdaptiveEventKind::StayedPlain,
                from_proposer: ProposerKind::None,
                from_depth: 0,
                to_proposer: ProposerKind::None,
                to_depth: 0,
                reason: reason.clone(),
            }],
            plain_reason: Some(reason),
            cost: None,
            lookup_cascade_steps: 0,
            lookup_cascade_accepted: 0,
        }
    }

    /// Serialize this report to its canonical JSON wire representation, shared by the OpenAI
    /// server `x_decode` extension and benchmark `BenchRow` telemetry.
    pub fn to_wire_json(&self) -> serde_json::Value {
        serde_json::json!({
            "adaptive": self.adaptive,
            "candidates": self.candidates.iter().map(|c| c.label()).collect::<Vec<_>>(),
            "initial_proposer": self.initial_proposer.label(),
            "initial_depth": self.initial_depth,
            "final_proposer": self.final_proposer.label(),
            "final_depth": self.final_depth,
            "depth_changes": self.depth_changes,
            "proposer_switches": self.proposer_switches,
            "lookup_cascade_steps": self.lookup_cascade_steps,
            "lookup_cascade_accepted": self.lookup_cascade_accepted,
            "plain_reason": self.plain_reason,
            "events": self.events.iter().map(|e| serde_json::json!({
                "token_offset": e.token_offset,
                "verify_step": e.verify_step,
                "kind": e.kind.label(),
                "from_proposer": e.from_proposer.label(),
                "from_depth": e.from_depth,
                "to_proposer": e.to_proposer.label(),
                "to_depth": e.to_depth,
                "reason": e.reason,
            })).collect::<Vec<_>>(),
            "cost": self.cost.map(|c| serde_json::json!({
                "proposal_ms": c.proposal_ms(),
                "verify_ms": c.verify_ms(),
                "rollback_ms": c.rollback_ms(),
                "sync_ms": c.sync_ms(),
                "total_ms": c.total_ms(),
                "host_syncs": c.host_syncs,
                "committed_tokens": c.committed_tokens,
                "ms_per_committed_token": c.ms_per_committed_token(),
            })),
        })
    }
}

/// Inputs fed to [`AdaptiveSpeculativeController::observe_step`] after each decode step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveStepInput {
    /// Drafts accepted on this step.
    pub accepted: usize,
    /// Drafts verified on this step (`0` for plain probe or empty proposal).
    pub drafts: usize,
    /// Tokens committed on this step (`1 + accepted` normally).
    pub committed: usize,
    /// Total tokens generated so far (including this step's committed tokens).
    pub generated_tokens: u64,
    /// Measured cost breakdown for this step.
    pub cost: StepCost,
    /// Zero-cost CPU hint: match length `prompt_lookup` would propose at current history end.
    pub lookup_peek_len: usize,
}

/// What the engine should run on the upcoming decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveStepPlan {
    /// Proposer to run (`none` during initial plain probe or after fallback to plain).
    pub proposer: ProposerKind,
    /// Draft depth (`0` during initial plain probe or plain decode).
    pub depth: u32,
    /// Adaptive tree candidate budget for this step (`0` = linear verification; `1..=16` = tree;
    /// `0` when probing plain, demoted, or running a non-tree-building proposer).
    pub tree_rows: u32,
    /// `true` while collecting initial plain-step baseline timings.
    pub probing_plain: bool,
    /// `true` where the request decodes plain from start to end.
    pub demoted_to_plain: bool,
    /// `true` while drafting is paused: a plain step, after which the engine calls
    /// [`observe_plain`](AdaptiveSpeculativeController::observe_plain). The proposer's state is
    /// still needed ([`may_run`](AdaptiveSpeculativeController::may_run)).
    pub paused: bool,
}

/// Action returned by [`AdaptiveSpeculativeController::observe_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveAction {
    /// Keep current proposer, depth, and tree width.
    Continue,
    /// Resize proposal depth within advertised limits.
    ResizeDepth { from: u32, to: u32 },
    /// Resize tree verification candidate budget across `[0, 8, 16]` bounds (SW-7354).
    ResizeTree { from: u32, to: u32 },
    /// Switch active proposer (starting a bounded probe, committing an alternate, or reverting).
    SwitchProposer {
        from: ProposerKind,
        to: ProposerKind,
        depth: u32,
    },
    /// Pause drafting: the next steps decode plain (on MLX through the pipelined loop where it
    /// applies) until [`AdaptiveStepPlan::paused`] ends.
    DemoteToPlain,
}

#[derive(Clone, Debug)]
struct ProbeState {
    incumbent_proposer: ProposerKind,
    incumbent_depth: u32,
    incumbent_ns_per_token: Option<f64>,
    incumbent_tokens_per_verify: f64,
    probe_proposer: ProposerKind,
    probe_depth: u32,
    steps: u32,
    accepted: u64,
    committed: u64,
    timed: Vec<TimedStep>,
    /// One-time catch-up / switching overhead incurred during this probe (nanoseconds).
    switch_overhead_ns: u64,
}

/// A shallower depth whose step cost is being measured (SW-7386).
#[derive(Clone, Debug)]
struct DepthTrial {
    /// The depth it would replace, and what that depth's steps did.
    from: u32,
    from_steps: Vec<TimedStep>,
    /// Whether `from` had passed a window.
    from_gained: bool,
    /// The window `from` lost, or `None` where it still gains and the trial only looks for more.
    loss: Option<MonitorDecision>,
    steps: u32,
}

/// Drafting stopped because it lost (SW-7386): the request decodes plain, and drafts again where
/// the text has become predictable. Prompt lookup shows that without drafting — what it would have
/// proposed is compared with the tokens that arrive. A proposer that runs a model has to try.
#[derive(Clone, Debug)]
struct Pause {
    /// Generated tokens when it began: `0` where the request starts with one
    /// ([`starting_plain`](AdaptiveSpeculativeController::starting_plain)).
    at: u64,
    /// The model's proposer to try again, where the request has one.
    retry: Option<ProposerKind>,
    /// Plain tokens before the next try.
    wait: u32,
    attempt: Option<Attempt>,
    /// Tries since the pause began that did not gain.
    failed: u32,
    /// What lookup would propose, and the history length it stands at.
    guess: Option<(usize, Vec<i32>)>,
    /// What the newest steps lookup did not make would have committed.
    guessed: Vec<TimedStep>,
}

/// A short try of a paused proposer, one step at a time.
#[derive(Clone, Debug, Default)]
struct Attempt {
    steps: Vec<TimedStep>,
    accepted: u64,
    /// What the steps cost, the proposer's catch-up included.
    ns: u64,
}

/// Backend-neutral adaptive speculative controller shared by MLX and Candle (SW-7237).
#[derive(Clone, Debug)]
pub struct AdaptiveSpeculativeController {
    adaptive: bool,
    plain: PlainDecode,
    timed: bool,
    /// All eligible candidates reported on `AdaptiveSpeculativeReport::candidates`.
    candidates: Vec<AutoCandidate>,
    /// Subset of `candidates` that the engine can actually execute mid-request (e.g. primary +
    /// optional `PromptLookup` + `None`).
    switchable: Vec<ProposerKind>,
    /// Proposers that lost a probe or failed a window, which no probe or switch enters again. The
    /// one a pause ends with still drafts.
    ruled_out: Vec<ProposerKind>,
    /// Per-proposer dynamic max depth cap (reduced if growing past a depth regressed cost).
    depth_caps: Vec<(ProposerKind, u32)>,

    initial_proposer: ProposerKind,
    initial_depth: u32,
    active_proposer: ProposerKind,
    active_depth: u32,
    /// Admitted tree verification candidate ceiling (`0` = linear only; max [`super::tree::MAX_TREE_ROWS`]).
    provisioned_tree_rows: u32,
    /// Dynamic upper bound on tree candidate budget (reduced on regression to avoid oscillation).
    tree_cap: u32,
    initial_tree_rows: u32,
    active_tree_rows: u32,
    tree_resizes: u32,
    prev_tree_baseline: Option<(u32, f64)>,
    pending_tree_rows: Option<usize>,
    pending_untimed: bool,
    pending_lookup_cascade: bool,
    lookup_cascade_steps: u64,
    lookup_cascade_accepted: u64,
    /// Shared exponential miss-backoff state (`2 -> 4 -> 8`) for the prompt-lookup cascade (`SW-7360`).
    cascade_backoff: super::prompt_lookup::LookupCascadeBackoff,

    probe_steps: u32,
    plain_ns: Vec<u64>,
    shapes: Vec<(ProposerKind, usize, u32)>,

    total_verifies: u64,
    windows: u32,
    window_verifies: u32,
    window_proposed: u64,
    window_accepted: u64,
    window_committed: u64,
    window_tree_steps: u32,
    window_tree_proposed: u64,
    window_tree_accepted: u64,
    window_verify_ns: u64,
    window_total_step_ns: u64,
    window_timed: Vec<TimedStep>,
    window_switch_overhead_ns: u64,

    clear_verifies: u32,
    clear_accepted: u64,
    clear_timed: Vec<TimedStep>,
    measured_window_seen: bool,

    incumbent_ns_per_token: Option<f64>,
    incumbent_tokens_per_verify: f64,
    incumbent_accept_ratio: Option<f64>,
    prev_depth_baseline: Option<(ProposerKind, u32, f64)>,

    /// What the newest steps at the active depth committed and cost ([`DEPTH_STEPS`] at most; on a timed run only steps whose shape is warm).
    depth_steps: Vec<TimedStep>,
    /// The newest warm timings of a step, by proposer, tree budget and drafts on its path.
    step_ns: Vec<(ProposerKind, u32, u32, Vec<u64>)>,
    depth_trial: Option<DepthTrial>,
    /// Whether the active depth has passed a window.
    depth_gained: bool,
    /// The depth that gained and that the active one replaced: tried again before drafting stops.
    reduced_from: Option<u32>,
    /// Losing windows in a row that were clear losses, each on its own.
    clear_streak: u32,
    /// Drafting stopped because it lost, until the text looks predictable again.
    pause: Option<Pause>,
    /// Depth changes and proposer switches when drafting last resumed: the caps count from there.
    resumed_with: (u32, u32),
    /// Imagined steps that decide whether lookup drafts again ([`LOOKUP_WATCH_STEPS`] at first).
    lookup_watch: usize,
    /// What lookup committed and cost, in plain steps, since it resumed.
    resumed_lookup: Option<(u64, f64)>,

    active_probe: Option<ProbeState>,
    lookup_match_streak: u32,
    last_lookup_peek_len: usize,
    lookup_dry_streak: u32,

    cooldown_remaining: u32,
    depth_changes: u32,
    proposer_switches: u32,
    demoted: bool,
    last_monitor: Option<MonitorDecision>,
    events: Vec<AdaptiveSpeculativeEvent>,
    plain_reason: Option<String>,
    cost: AdaptiveCostSummary,
    has_timed_cost: bool,
}

impl AdaptiveSpeculativeController {
    /// Build a controller for a request running `mode`.
    ///
    /// * `Speculative::Off` / `Speculative::Proposer`: authoritative non-adaptive mode (never
    ///   resizes, switches, or demotes; records `adaptive = false` and aggregate costs).
    /// * `Speculative::Auto`: adaptive mode over `plan`, allowing mid-request switching across
    ///   `switchable` (which must be a subset of `plan.candidates`). Every candidate's `max_depth`
    ///   is clamped to `provisioned_max_depth` so depth growth never exceeds allocated cache
    ///   overshoot or rollback ring capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn for_request(
        mode: crate::Speculative,
        plan: AutoSpeculativePlan,
        switchable: Vec<ProposerKind>,
        plain: PlainDecode,
        timed: bool,
        provisioned_max_depth: u32,
        explicit_proposer: ProposerKind,
        explicit_depth: u32,
        explicit_plain_reason: Option<String>,
    ) -> Self {
        if mode != crate::Speculative::Auto {
            let depth = if explicit_proposer == ProposerKind::None {
                0
            } else {
                explicit_depth
            };
            let plain_reason = if explicit_proposer == ProposerKind::None {
                Some(explicit_plain_reason.unwrap_or_else(|| "speculative: off".into()))
            } else {
                None
            };
            let init_event = AdaptiveSpeculativeEvent {
                token_offset: 0,
                verify_step: 0,
                kind: if explicit_proposer == ProposerKind::None {
                    AdaptiveEventKind::StayedPlain
                } else {
                    AdaptiveEventKind::Selected
                },
                from_proposer: explicit_proposer,
                from_depth: depth,
                to_proposer: explicit_proposer,
                to_depth: depth,
                reason: plain_reason.clone().unwrap_or_else(|| {
                    format!("explicit `{}` at depth {depth}", explicit_proposer.label())
                }),
            };
            return Self {
                adaptive: false,
                plain,
                timed,
                candidates: vec![AutoCandidate {
                    proposer: explicit_proposer,
                    recommended_depth: depth,
                    max_depth: depth,
                }],
                switchable: vec![explicit_proposer],
                ruled_out: Vec::new(),
                depth_caps: vec![(explicit_proposer, depth)],
                initial_proposer: explicit_proposer,
                initial_depth: depth,
                active_proposer: explicit_proposer,
                active_depth: depth,
                provisioned_tree_rows: 0,
                tree_cap: 0,
                initial_tree_rows: 0,
                active_tree_rows: 0,
                tree_resizes: 0,
                prev_tree_baseline: None,
                pending_tree_rows: None,
                pending_untimed: false,
                pending_lookup_cascade: false,
                lookup_cascade_steps: 0,
                lookup_cascade_accepted: 0,
                cascade_backoff: super::prompt_lookup::LookupCascadeBackoff::default(),
                probe_steps: 0,
                plain_ns: Vec::new(),
                shapes: Vec::new(),
                total_verifies: 0,
                windows: 0,
                window_verifies: 0,
                window_proposed: 0,
                window_accepted: 0,
                window_committed: 0,
                window_tree_steps: 0,
                window_tree_proposed: 0,
                window_tree_accepted: 0,
                window_verify_ns: 0,
                window_total_step_ns: 0,
                window_timed: Vec::new(),
                window_switch_overhead_ns: 0,
                clear_verifies: 0,
                clear_accepted: 0,
                clear_timed: Vec::new(),
                measured_window_seen: false,
                incumbent_ns_per_token: None,
                incumbent_tokens_per_verify: 1.0,
                incumbent_accept_ratio: None,
                prev_depth_baseline: None,
                depth_steps: Vec::new(),
                step_ns: Vec::new(),
                depth_trial: None,
                depth_gained: false,
                reduced_from: None,
                clear_streak: 0,
                pause: None,
                resumed_with: (0, 0),
                lookup_watch: LOOKUP_WATCH_STEPS,
                resumed_lookup: None,
                active_probe: None,
                lookup_match_streak: 0,
                last_lookup_peek_len: 0,
                lookup_dry_streak: 0,
                cooldown_remaining: 0,
                depth_changes: 0,
                proposer_switches: 0,
                demoted: explicit_proposer == ProposerKind::None,
                last_monitor: None,
                events: vec![init_event],
                plain_reason,
                cost: AdaptiveCostSummary::default(),
                has_timed_cost: false,
            };
        }

        let plan = if provisioned_max_depth > 0 {
            plan.clamped_to(provisioned_max_depth)
        } else {
            plan
        };
        let primary = plan.primary();
        let depth_caps: Vec<(ProposerKind, u32)> = plan
            .candidates
            .iter()
            .map(|c| (c.proposer, c.max_depth))
            .collect();
        let switchable: Vec<ProposerKind> = switchable
            .into_iter()
            .filter(|k| *k == ProposerKind::None || plan.candidate(*k).is_some())
            .collect();

        if primary.proposer == ProposerKind::None || primary.recommended_depth == 0 {
            let reason = plan
                .fallbacks
                .first()
                .cloned()
                .unwrap_or_else(|| "speculative: auto found no eligible proposer".into());
            let event = AdaptiveSpeculativeEvent {
                token_offset: 0,
                verify_step: 0,
                kind: AdaptiveEventKind::StayedPlain,
                from_proposer: ProposerKind::None,
                from_depth: 0,
                to_proposer: ProposerKind::None,
                to_depth: 0,
                reason: reason.clone(),
            };
            return Self {
                adaptive: true,
                plain,
                timed,
                candidates: plan.candidates,
                switchable: vec![ProposerKind::None],
                ruled_out: Vec::new(),
                depth_caps,
                initial_proposer: ProposerKind::None,
                initial_depth: 0,
                active_proposer: ProposerKind::None,
                active_depth: 0,
                provisioned_tree_rows: 0,
                tree_cap: 0,
                initial_tree_rows: 0,
                active_tree_rows: 0,
                tree_resizes: 0,
                prev_tree_baseline: None,
                pending_tree_rows: None,
                pending_untimed: false,
                pending_lookup_cascade: false,
                lookup_cascade_steps: 0,
                lookup_cascade_accepted: 0,
                cascade_backoff: super::prompt_lookup::LookupCascadeBackoff::default(),
                probe_steps: 0,
                plain_ns: Vec::new(),
                shapes: Vec::new(),
                total_verifies: 0,
                windows: 0,
                window_verifies: 0,
                window_proposed: 0,
                window_accepted: 0,
                window_committed: 0,
                window_tree_steps: 0,
                window_tree_proposed: 0,
                window_tree_accepted: 0,
                window_verify_ns: 0,
                window_total_step_ns: 0,
                window_timed: Vec::new(),
                window_switch_overhead_ns: 0,
                clear_verifies: 0,
                clear_accepted: 0,
                clear_timed: Vec::new(),
                measured_window_seen: false,
                incumbent_ns_per_token: None,
                incumbent_tokens_per_verify: 1.0,
                incumbent_accept_ratio: None,
                prev_depth_baseline: None,
                depth_steps: Vec::new(),
                step_ns: Vec::new(),
                depth_trial: None,
                depth_gained: false,
                reduced_from: None,
                clear_streak: 0,
                pause: None,
                resumed_with: (0, 0),
                lookup_watch: LOOKUP_WATCH_STEPS,
                resumed_lookup: None,
                active_probe: None,
                lookup_match_streak: 0,
                last_lookup_peek_len: 0,
                lookup_dry_streak: 0,
                cooldown_remaining: 0,
                depth_changes: 0,
                proposer_switches: 0,
                demoted: true,
                last_monitor: None,
                events: vec![event],
                plain_reason: Some(reason),
                cost: AdaptiveCostSummary::default(),
                has_timed_cost: false,
            };
        }

        let pool_labels: Vec<&'static str> =
            plan.candidates.iter().map(|c| c.proposer.label()).collect();
        let select_reason = format!(
            "auto selected `{}` at depth {} (max {}); candidates: [{}]",
            primary.proposer.label(),
            primary.recommended_depth,
            primary.max_depth,
            pool_labels.join(", ")
        );
        let init_event = AdaptiveSpeculativeEvent {
            token_offset: 0,
            verify_step: 0,
            kind: AdaptiveEventKind::Selected,
            from_proposer: primary.proposer,
            from_depth: primary.recommended_depth,
            to_proposer: primary.proposer,
            to_depth: primary.recommended_depth,
            reason: select_reason,
        };

        Self {
            adaptive: true,
            plain,
            timed,
            candidates: plan.candidates,
            switchable,
            ruled_out: Vec::new(),
            depth_caps,
            initial_proposer: primary.proposer,
            initial_depth: primary.recommended_depth,
            active_proposer: primary.proposer,
            active_depth: primary.recommended_depth,
            provisioned_tree_rows: 0,
            tree_cap: 0,
            initial_tree_rows: 0,
            active_tree_rows: 0,
            tree_resizes: 0,
            prev_tree_baseline: None,
            pending_tree_rows: None,
            pending_untimed: false,
            pending_lookup_cascade: false,
            lookup_cascade_steps: 0,
            lookup_cascade_accepted: 0,
            cascade_backoff: super::prompt_lookup::LookupCascadeBackoff::default(),
            probe_steps: 0,
            plain_ns: Vec::new(),
            shapes: Vec::new(),
            total_verifies: 0,
            windows: 0,
            window_verifies: 0,
            window_proposed: 0,
            window_accepted: 0,
            window_committed: 0,
            window_tree_steps: 0,
            window_tree_proposed: 0,
            window_tree_accepted: 0,
            window_verify_ns: 0,
            window_total_step_ns: 0,
            window_timed: Vec::new(),
            window_switch_overhead_ns: 0,
            clear_verifies: 0,
            clear_accepted: 0,
            clear_timed: Vec::new(),
            measured_window_seen: false,
            incumbent_ns_per_token: None,
            incumbent_tokens_per_verify: 1.0,
            incumbent_accept_ratio: None,
            prev_depth_baseline: None,
            depth_steps: Vec::new(),
            step_ns: Vec::new(),
            depth_trial: None,
            depth_gained: false,
            reduced_from: None,
            clear_streak: 0,
            pause: None,
            resumed_with: (0, 0),
            lookup_watch: LOOKUP_WATCH_STEPS,
            resumed_lookup: None,
            active_probe: None,
            lookup_match_streak: 0,
            last_lookup_peek_len: 0,
            lookup_dry_streak: 0,
            cooldown_remaining: 0,
            depth_changes: 0,
            proposer_switches: 0,
            demoted: false,
            last_monitor: None,
            events: vec![init_event],
            plain_reason: None,
            cost: AdaptiveCostSummary::default(),
            has_timed_cost: false,
        }
    }

    /// Configure the provisioned tree verification candidate budget (`0` = linear only; max
    /// [`super::tree::MAX_TREE_ROWS`]), starting at the configured budget snapped cleanly to bucket
    /// bounds (`[8, 16]`) when adaptive tree sizing is active (`Speculative::Auto`).
    pub fn with_tree_rows(self, provisioned_tree_rows: u32) -> Self {
        let clamped = provisioned_tree_rows.min(super::tree::MAX_TREE_ROWS);
        let initial = if !self.adaptive {
            clamped
        } else if clamped >= 16 {
            16
        } else if clamped >= 8 {
            8
        } else {
            clamped
        };
        self.with_tree_budget(clamped, initial)
    }

    /// Configure provisioned tree budget (`provisioned_tree_rows`) and an explicit starting candidate
    /// width (`initial_tree_rows`, clamped to `<= provisioned_tree_rows`). When adaptive mode is active,
    /// the controller resizes dynamically between `0` (linear), `8`, and `16` up to `provisioned_tree_rows`.
    pub fn with_tree_budget(mut self, provisioned_tree_rows: u32, initial_tree_rows: u32) -> Self {
        let bound = provisioned_tree_rows.min(super::tree::MAX_TREE_ROWS);
        let start = if bound == 0 {
            0
        } else if self.adaptive {
            initial_tree_rows.clamp(1, bound)
        } else {
            bound
        };
        let effective = if self.demoted || !self.active_proposer.builds_trees() {
            0
        } else {
            start
        };
        self.provisioned_tree_rows = bound;
        self.tree_cap = bound;
        self.initial_tree_rows = effective;
        self.active_tree_rows = effective;
        self
    }

    /// Start as in a pause: the request decodes plain, and drafts once `tokens` tokens have passed
    /// where a short try of its proposer gains, or before where prompt lookup would have gained. This
    /// is for a backend whose first steps of each width cost many plain ones, which a short reply
    /// does not win back. `0` changes nothing. A tree budget is set before this.
    pub fn starting_plain(mut self, tokens: u32) -> Self {
        if tokens > 0 && self.adaptive && !self.is_plain() {
            let reason = format!("decoding the first {tokens} tokens plain");
            self.begin_pause(0, tokens, reason);
        }
        self
    }

    /// Notify the controller how many physical tree rows (`1 + candidates`, or `0` for linear) the
    /// upcoming [`observe_step`](Self::observe_step) verified.
    pub fn note_step_tree_rows(&mut self, verified_rows: usize) {
        self.pending_tree_rows = Some(verified_rows);
    }

    /// Say that the upcoming [`observe_step`](Self::observe_step) did one-time work, so its time is
    /// not what a step of its shape costs: a CUDA-graph runner records a shape's graph when it
    /// decides to, not at the shape's first steps only
    /// ([`SHAPE_WARMUP_STEPS`]).
    pub fn note_step_untimed(&mut self) {
        self.pending_untimed = true;
    }

    /// Notify the controller that the upcoming [`observe_step`](Self::observe_step) was served by
    /// the zero-latency per-step prompt-lookup cascade ahead of `BlockDraft` (SW-7360).
    pub fn note_step_lookup_cascade(&mut self) {
        self.pending_lookup_cascade = true;
    }

    /// Whether the zero-latency per-step prompt-lookup cascade ahead of `BlockDraft` is
    /// configured for the active proposer (ignoring temporary miss-backoff cooldown): `Auto` mode,
    /// `BlockDraft` active (not demoted, not paused, not mid-probe), and `PromptLookup` is an
    /// eligible candidate (SW-7360).
    ///
    /// Used to suppress redundant `PromptLookup` switch probes and CPU `ngram_peek_match_len`
    /// scans even while the cascade is temporarily backed off on [`cascade_cooldown`](Self::cascade_cooldown).
    pub fn lookup_cascade_configured(&self) -> bool {
        self.adaptive
            && !self.demoted
            && self.pause.is_none()
            && self.active_probe.is_none()
            && self.active_proposer == ProposerKind::BlockDraft
            && self
                .candidates
                .iter()
                .any(|c| c.proposer == ProposerKind::PromptLookup)
    }

    /// Whether the zero-latency per-step prompt-lookup cascade ahead of `BlockDraft` is active
    /// for the next step (SW-7360): [`lookup_cascade_configured`](Self::lookup_cascade_configured)
    /// and not in miss-backoff cooldown (`cascade_cooldown == 0`).
    ///
    /// Intentionally allowed during [`probing_plain`](Self::probing_plain) so verbatim prompt-copy
    /// spans fire immediately on step 0 without paying the initial plain-decode baseline probe.
    pub fn lookup_cascade_enabled(&self) -> bool {
        self.lookup_cascade_configured() && self.cascade_backoff.is_ready()
    }

    /// Draft depth to use for the zero-latency per-step prompt-lookup cascade on the next step,
    /// or `0` when the cascade is inactive (SW-7360).
    ///
    /// Returns `active_depth` even while [`probing_plain`](Self::probing_plain) is true
    /// (`AdaptiveStepPlan::depth == 0`) so engines can fire the cascade on step 0 without waiting
    /// for plain-probe calibration to complete.
    pub fn lookup_cascade_depth(&self) -> usize {
        if self.lookup_cascade_enabled() {
            self.active_depth as usize
        } else {
            0
        }
    }

    /// Remaining miss-backoff cooldown steps before the prompt-lookup cascade may fire again.
    pub fn cascade_cooldown(&self) -> u8 {
        self.cascade_backoff.cooldown()
    }

    /// Consecutive low-acceptance (`drafts >= 2 && accepted < 2`) prompt-lookup cascade steps.
    pub fn cascade_miss_streak(&self) -> u8 {
        self.cascade_backoff.miss_streak()
    }

    /// Steps served by the prompt-lookup cascade so far.
    pub fn lookup_cascade_steps(&self) -> u64 {
        self.lookup_cascade_steps
    }

    /// Draft tokens accepted on prompt-lookup cascade steps so far.
    pub fn lookup_cascade_accepted(&self) -> u64 {
        self.lookup_cascade_accepted
    }

    /// Provisioned tree candidate bound (`0` when tree verification is disabled).
    pub fn provisioned_tree_rows(&self) -> u32 {
        self.provisioned_tree_rows
    }

    /// Initial active tree candidate budget selected at decode start (`0` = linear).
    pub fn initial_tree_rows(&self) -> u32 {
        self.initial_tree_rows
    }

    /// Current active tree candidate budget (`0` = linear).
    pub fn active_tree_rows(&self) -> u32 {
        self.active_tree_rows
    }

    /// Number of mid-request tree-width adaptations (`[8, 16, 0]`).
    pub fn tree_resizes(&self) -> u32 {
        self.tree_resizes
    }

    /// Whether this controller is running under adaptive `Auto` mode.
    pub fn is_adaptive(&self) -> bool {
        self.adaptive
    }

    /// Whether the next step is part of the initial plain-step baseline probe.
    pub fn probing_plain(&self) -> bool {
        self.adaptive
            && self.timed
            && !self.demoted
            && self.active_proposer != ProposerKind::None
            && self.plain_ns.len() < PLAIN_PROBE_STEPS as usize
            && self.probe_steps < PLAIN_PROBE_MAX_STEPS
    }

    /// Whether the controller can still switch to `kind` later in this request.
    pub fn can_switch_to(&self, kind: ProposerKind) -> bool {
        self.may_run(kind) && self.pause.is_none() && !self.ruled_out.contains(&kind)
    }

    /// Whether the request may still draft with `kind`, now or after a pause: the engine keeps
    /// such a proposer's state current while another one runs, or none.
    pub fn may_run(&self, kind: ProposerKind) -> bool {
        self.adaptive
            && !self.demoted
            && kind != ProposerKind::None
            && self.switchable.contains(&kind)
    }

    /// Plan for the next decode step.
    pub fn next_step(&self) -> AdaptiveStepPlan {
        if self.demoted || self.active_proposer == ProposerKind::None {
            return AdaptiveStepPlan {
                proposer: ProposerKind::None,
                depth: 0,
                tree_rows: 0,
                probing_plain: false,
                demoted_to_plain: self.demoted,
                paused: self.pause.is_some(),
            };
        }
        if self.probing_plain() {
            return AdaptiveStepPlan {
                proposer: ProposerKind::None,
                depth: 0,
                tree_rows: 0,
                probing_plain: true,
                demoted_to_plain: false,
                paused: false,
            };
        }
        let tree_rows = if self.active_proposer.builds_trees() {
            self.active_tree_rows.min(self.provisioned_tree_rows)
        } else {
            0
        };
        AdaptiveStepPlan {
            proposer: self.active_proposer,
            depth: self.active_depth,
            tree_rows,
            probing_plain: false,
            demoted_to_plain: false,
            paused: false,
        }
    }

    /// Last monitor window decision (populates `DecodeReport::speculative_monitor` for full
    /// backwards compatibility with `AcceptanceMonitor`).
    pub fn last_monitor_decision(&self) -> Option<MonitorDecision> {
        self.last_monitor
    }

    /// Whether the request decodes plain from start to end.
    pub fn is_demoted(&self) -> bool {
        self.demoted
    }

    /// Whether the request decodes plain now: from its start, or since drafting was paused.
    fn is_plain(&self) -> bool {
        self.demoted || self.pause.is_some()
    }

    /// The generated tokens at which a losing proposer was paused. `None` where no running proposer
    /// was paused, as in a request that [started plain](Self::starting_plain), or it resumed
    /// ([`DecodeReport::speculative_demoted_at`](crate::DecodeReport::speculative_demoted_at)).
    pub fn paused_at(&self) -> Option<u64> {
        self.pause
            .as_ref()
            .map(|pause| pause.at)
            .filter(|&at| at > 0)
    }

    /// Build the final [`AdaptiveSpeculativeReport`] for [`DecodeReport`](crate::DecodeReport).
    pub fn report(&self) -> AdaptiveSpeculativeReport {
        AdaptiveSpeculativeReport {
            adaptive: self.adaptive,
            candidates: self.candidates.iter().map(|c| c.proposer).collect(),
            initial_proposer: self.initial_proposer,
            initial_depth: self.initial_depth,
            final_proposer: if self.is_plain() {
                ProposerKind::None
            } else {
                self.active_proposer
            },
            final_depth: if self.is_plain() {
                0
            } else {
                self.active_depth
            },
            depth_changes: self.depth_changes,
            proposer_switches: self.proposer_switches,
            events: self.events.clone(),
            plain_reason: self.plain_reason.clone(),
            cost: self.has_timed_cost.then_some(self.cost),
            lookup_cascade_steps: self.lookup_cascade_steps,
            lookup_cascade_accepted: self.lookup_cascade_accepted,
        }
    }

    /// Record measured decode work without changing an adaptive decision. Pipelined plain
    /// decoding observes its token history separately through [`Self::observe_plain`].
    pub fn record_step_cost(&mut self, cost: StepCost, committed: u64) {
        let total_ns = cost.effective_total_ns();
        if total_ns > 0 || cost.host_syncs > 0 {
            self.cost.record(cost, committed);
            if total_ns > 0 {
                self.has_timed_cost = true;
            }
        }
    }

    /// Observe one completed engine step and decide whether to continue, resize depth, switch
    /// proposer, or fall back to plain decode.
    pub fn observe_step(&mut self, input: AdaptiveStepInput) -> AdaptiveAction {
        let total_ns = input.cost.effective_total_ns();
        self.record_step_cost(input.cost, input.committed as u64);
        let pending_tree = self.pending_tree_rows.take();
        let untimed = std::mem::take(&mut self.pending_untimed);
        let lookup_cascade = std::mem::take(&mut self.pending_lookup_cascade);
        if lookup_cascade {
            self.lookup_cascade_steps = self.lookup_cascade_steps.saturating_add(1);
            self.lookup_cascade_accepted = self
                .lookup_cascade_accepted
                .saturating_add(input.accepted as u64);
            self.cascade_backoff
                .record_cascade_outcome(input.drafts, input.accepted);
            self.total_verifies += 1;
            // Cascade steps have 0 ms draft forward cost and variable verify width; keep them out
            // of BlockDraft's shape warmup table, step_ns cost curve, depth_steps histogram,
            // plain-probe baseline (`plain_ns`/`probe_steps`), and rolling demotion window so
            // they neither bias depth adaptation nor trigger false demotion.
            return AdaptiveAction::Continue;
        }
        if !self.adaptive || self.demoted {
            return AdaptiveAction::Continue;
        }

        self.cascade_backoff.tick_non_cascade_step();
        let probing_plain = self.probing_plain();
        let width = 1 + input.drafts;
        let shape_proposer = if probing_plain {
            ProposerKind::None
        } else {
            self.active_proposer
        };
        let seen = self.bump_shape(shape_proposer, width);
        let switch_overhead_ns = if self.timed {
            input.cost.switch_overhead_ns.min(total_ns)
        } else {
            0
        };
        let step_work_ns = total_ns.saturating_sub(switch_overhead_ns);
        let warm = seen >= SHAPE_WARMUP_STEPS && !untimed;
        let elapsed_ns = (self.timed && step_work_ns > 0 && warm).then_some(step_work_ns);
        if input.drafts == 0 {
            self.note_plain_ns(elapsed_ns);
        }
        if probing_plain {
            self.probe_steps += 1;
            return AdaptiveAction::Continue;
        }
        if self.pause.as_ref().is_some_and(|p| p.attempt.is_none()) {
            return AdaptiveAction::Continue;
        }

        self.total_verifies += 1;
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);

        // Track CPU prompt-lookup match streaks for repeated-context <-> open-ended switching.
        self.last_lookup_peek_len = input.lookup_peek_len;
        let lookup_min_peek = self.lookup_probe_min_peek();
        if input.lookup_peek_len >= lookup_min_peek {
            self.lookup_match_streak = self.lookup_match_streak.saturating_add(1);
        } else {
            self.lookup_match_streak = 0;
        }
        if self.active_proposer == ProposerKind::PromptLookup && input.accepted == 0 {
            self.lookup_dry_streak = self.lookup_dry_streak.saturating_add(1);
        } else {
            self.lookup_dry_streak = 0;
        }

        let timed_step = elapsed_ns.map(|ns| TimedStep {
            tokens: input.committed.max(1) as u64,
            width: width as u64,
            ns,
        });

        if let Some(ts) = timed_step {
            self.note_step_ns(input.drafts, ts.ns);
        }

        if self.pause.is_some() {
            return self.observe_attempt(input);
        }

        if self.active_proposer == ProposerKind::PromptLookup {
            let cost = self
                .step_cost(input.drafts as u32)
                .map_or(1.0, |(cost, _)| cost);
            if let Some((tokens, spent)) = self.resumed_lookup.as_mut() {
                *tokens += input.committed.max(1) as u64;
                *spent += cost;
            }
        }

        // 1. If a bounded alternate-proposer probe is in flight, drive it to completion.
        if self.active_probe.is_some() {
            return self.step_active_probe(input, timed_step, switch_overhead_ns);
        }

        // 2. Accumulate rolling window and clear-loss counters for the incumbent.
        let is_tree_step = match pending_tree {
            Some(rows) => rows > 1,
            None => {
                self.active_proposer.builds_trees()
                    && self.active_tree_rows > 0
                    && input.drafts > self.active_depth as usize
            }
        };
        self.window_verifies += 1;
        self.window_proposed += input.drafts as u64;
        self.window_accepted += input.accepted as u64;
        self.window_committed += input.committed.max(1) as u64;
        if is_tree_step {
            self.window_tree_steps += 1;
            self.window_tree_proposed += input.drafts as u64;
            self.window_tree_accepted += input.accepted as u64;
        }
        self.window_verify_ns = self.window_verify_ns.saturating_add(input.cost.verify_ns);
        self.window_total_step_ns = self.window_total_step_ns.saturating_add(step_work_ns);
        if self.proposer_switches > 0 {
            self.window_switch_overhead_ns = self
                .window_switch_overhead_ns
                .saturating_add(switch_overhead_ns);
        }
        self.clear_verifies += 1;
        self.clear_accepted += input.accepted as u64;
        if let Some(ts) = timed_step {
            self.window_timed.push(ts);
            if !self.measured_window_seen {
                if self.clear_timed.len() == CLEAR_LOSS_MAX_TIMED_STEPS {
                    self.clear_timed.remove(0);
                }
                self.clear_timed.push(ts);
            }
        }
        let depth_step = if self.timed {
            timed_step
        } else {
            Some(TimedStep {
                tokens: input.committed.max(1) as u64,
                width: width as u64,
                ns: 0,
            })
        };
        if let Some(step) = depth_step {
            if self.depth_steps.len() == DEPTH_STEPS {
                self.depth_steps.remove(0);
            }
            self.depth_steps.push(step);
        }
        if let Some(trial) = self.depth_trial.take() {
            return self.step_depth_trial(trial, input.generated_tokens);
        }

        // 3. Check clear-loss fast demotion / fallback before waiting for full window.
        if let Some(clear_decision) = self.clear_loss() {
            return self.handle_losing_decision(clear_decision, input.generated_tokens, true);
        }

        // 4. Mid-request bounded probe trigger (only when cooldown expired and switch budget allows).
        if self.cooldown_remaining == 0 && self.switches_left() > 0 {
            if let Some(action) = self.maybe_start_probe(input.generated_tokens) {
                return action;
            }
        }

        // 5. Rolling window evaluation every ACCEPTANCE_PROBE_VERIFIES steps.
        if self.window_verifies < ACCEPTANCE_PROBE_VERIFIES {
            return AdaptiveAction::Continue;
        }

        let decision = self.evaluate_window();
        if decision.basis == DemotionBasis::Measured {
            self.measured_window_seen = true;
            self.clear_timed.clear();
        }
        let window_proposed = self.window_proposed;
        let window_accepted = self.window_accepted;
        let window_committed = self.window_committed;
        let window_verifies = self.window_verifies;
        let window_tree_steps = self.window_tree_steps;
        let window_tree_proposed = self.window_tree_proposed;
        let window_tree_accepted = self.window_tree_accepted;
        let window_verify_ns = self.window_verify_ns;
        let window_total_step_ns = self.window_total_step_ns;
        let window_ns_per_tok = (decision.timed_steps >= MIN_TIMED_WINDOW_STEPS
            && decision.timed_tokens > 0
            && decision.timed_ns > 0)
            .then(|| decision.timed_ns as f64 / decision.timed_tokens as f64);

        if let Some(ns_per_tok) = window_ns_per_tok {
            self.incumbent_ns_per_token = Some(ns_per_tok);
        }
        self.incumbent_tokens_per_verify =
            window_committed as f64 / f64::from(window_verifies.max(1));
        if window_proposed > 0 {
            let effective_proposed = if window_tree_steps > 0 && self.active_tree_rows > 0 {
                (u64::from(window_verifies.max(1)) * u64::from(self.active_depth.max(1)))
                    .min(window_proposed)
            } else {
                window_proposed
            };
            self.incumbent_accept_ratio =
                Some((window_accepted as f64 / effective_proposed.max(1) as f64).min(1.0));
        }

        self.reset_window();

        if decision.demoted {
            return self.handle_losing_window(
                decision,
                window_accepted,
                window_verifies,
                window_tree_steps,
                input.generated_tokens,
            );
        }

        self.last_monitor = Some(decision);
        self.depth_gained |= decision.gain().is_none_or(|gain| gain >= 1.0);

        // Passing window: adapt tree verification width (`[16, 8, 0]`) before depth resizing so
        // branching verification overhead is shed dynamically when efficiency drops or promoted when
        // branches saturate.
        if self.cooldown_remaining == 0 && self.tree_resizes < ADAPTIVE_MAX_TREE_RESIZES {
            if let Some(action) = self.maybe_adapt_tree_rows(
                decision,
                window_tree_steps,
                window_tree_proposed,
                window_tree_accepted,
                window_verify_ns,
                window_total_step_ns,
                window_ns_per_tok,
                input.generated_tokens,
            ) {
                return action;
            }
        }

        // Check whether proposal depth should adapt (grow, shrink, or revert regressed growth).
        if self.cooldown_remaining == 0 && self.depth_changes_left() > 0 {
            if let Some(action) = self.maybe_adapt_depth(
                decision,
                window_proposed,
                window_accepted,
                window_verifies,
                window_tree_steps,
                window_ns_per_tok,
                input.generated_tokens,
            ) {
                return action;
            }
        }

        AdaptiveAction::Continue
    }

    fn bump_shape(&mut self, proposer: ProposerKind, width: usize) -> u32 {
        match self
            .shapes
            .iter_mut()
            .find(|(p, w, _)| *p == proposer && *w == width)
        {
            Some((_, _, n)) => {
                *n += 1;
                *n - 1
            }
            None => {
                self.shapes.push((proposer, width, 1));
                0
            }
        }
    }

    /// Keep a warm plain step's time among the newest [`PLAIN_STEPS`].
    fn note_plain_ns(&mut self, ns: Option<u64>) {
        let Some(ns) = ns else { return };
        if self.plain_ns.len() == PLAIN_STEPS {
            self.plain_ns.remove(0);
        }
        self.plain_ns.push(ns);
    }

    fn plain_step_ns(&self) -> Option<u64> {
        (self.plain_ns.len() >= PLAIN_PROBE_STEPS as usize).then(|| {
            let mut sorted = self.plain_ns.clone();
            sorted.sort_unstable();
            sorted[sorted.len() / 2]
        })
    }

    fn max_depth_for(&self, proposer: ProposerKind) -> u32 {
        self.depth_caps
            .iter()
            .find(|(p, _)| *p == proposer)
            .map_or(0, |(_, cap)| *cap)
    }

    fn cap_depth_for(&mut self, proposer: ProposerKind, cap: u32) {
        if let Some((_, existing)) = self.depth_caps.iter_mut().find(|(p, _)| *p == proposer) {
            *existing = (*existing).min(cap.max(1));
        }
    }

    fn candidate_recommended_depth(&self, proposer: ProposerKind) -> u32 {
        let cap = self.max_depth_for(proposer).max(1);
        self.candidates
            .iter()
            .find(|c| c.proposer == proposer)
            .map_or(1, |c| c.recommended_depth)
            .clamp(1, cap)
    }

    /// The tree budget a step of the active proposer runs with (`0` = linear).
    fn step_tree_rows(&self) -> u32 {
        if self.active_proposer.builds_trees() {
            self.active_tree_rows
        } else {
            0
        }
    }

    fn note_step_ns(&mut self, drafts: usize, ns: u64) {
        let key = (
            self.active_proposer,
            self.step_tree_rows(),
            (drafts as u32).min(self.active_depth),
        );
        let at = match self
            .step_ns
            .iter()
            .position(|(p, rows, d, _)| (*p, *rows, *d) == key)
        {
            Some(at) => at,
            None => {
                self.step_ns.push((key.0, key.1, key.2, Vec::new()));
                self.step_ns.len() - 1
            }
        };
        let timings = &mut self.step_ns[at].3;
        if timings.len() == MIN_TIMED_WINDOW_STEPS as usize {
            timings.remove(0);
        }
        timings.push(ns);
    }

    /// The measured cost of a step with `drafts` drafts, in plain steps: the median of its newest
    /// warm timings, once there are [`PLAIN_PROBE_STEPS`].
    fn measured_step_cost(&self, drafts: u32) -> Option<f64> {
        self.measured_cost_of(self.active_proposer, self.step_tree_rows(), drafts)
    }

    fn measured_cost_of(&self, proposer: ProposerKind, rows: u32, drafts: u32) -> Option<f64> {
        let plain = self.plain_step_ns().filter(|&ns| ns > 0)? as f64;
        let timings = &self
            .step_ns
            .iter()
            .find(|(p, r, d, _)| (*p, *r, *d) == (proposer, rows, drafts))?
            .3;
        (timings.len() >= PLAIN_PROBE_STEPS as usize).then(|| {
            let mut sorted = timings.clone();
            sorted.sort_unstable();
            sorted[sorted.len() / 2] as f64 / plain
        })
    }

    /// What a step with `drafts` drafts costs, in plain steps, and whether that is measured. A
    /// timed request reads a draft count it has not measured off the line between the nearest ones
    /// it has, plain decoding among them. An untimed one has only the recorded break-even
    /// ([`demotion_threshold`]): a step that breaks even at `t` accepted drafts costs `1 + t`.
    fn step_cost(&self, drafts: u32) -> Option<(f64, bool)> {
        if drafts == 0 {
            return Some((1.0, true));
        }
        if !self.timed {
            return demotion_threshold(self.active_proposer, drafts, self.plain)
                .map(|t| (1.0 + t, true));
        }
        if let Some(cost) = self.measured_step_cost(drafts) {
            return Some((cost, true));
        }
        let measured = |d: u32| Some((d, self.measured_step_cost(d)?));
        let (below, low) = (1..drafts).rev().find_map(measured).unwrap_or((0, 1.0));
        let (above, high) = (drafts + 1..=self.active_depth.max(drafts)).find_map(measured)?;
        let along = f64::from(drafts - below) / f64::from(above - below);
        Some((low + (high - low) * along, false))
    }

    /// How much faster than plain decoding `steps` would have been at `depth`, no deeper than they
    /// ran at, and whether every cost in that is measured. A proposer's first drafts do not depend
    /// on how many follow, so a step accepted at `depth` what it accepted of its first `depth`
    /// drafts: only its cost is in question, and one set of steps compares every depth.
    fn speed_at(&self, steps: &[TimedStep], depth: u32) -> Option<(f64, bool)> {
        let costs: Vec<_> = (0..=depth).map(|drafts| self.step_cost(drafts)).collect();
        let (mut tokens, mut cost, mut measured) = (0, 0.0, true);
        for step in steps {
            let drafts = (step.width - 1).min(u64::from(depth));
            let (step_cost, known) = costs[drafts as usize]?;
            tokens += step.tokens.min(1 + u64::from(depth));
            cost += step_cost;
            measured &= known;
        }
        (cost > 0.0).then(|| (tokens as f64 / cost, measured))
    }

    /// Whether `steps` at `depth` would beat the plain decoding this request falls back to:
    /// MLX's pipelined loop is faster than the plain steps this request timed, so there the
    /// recorded break-even must hold too.
    fn beats_plain(&self, steps: &[TimedStep], depth: u32, speed: f64) -> bool {
        let accepted: u64 = steps
            .iter()
            .map(|s| s.tokens.min(1 + u64::from(depth)) - 1)
            .sum();
        speed > 1.0
            && (self.plain != PlainDecode::MlxPipelined
                || demotion_threshold(self.active_proposer, depth, self.plain)
                    .is_none_or(|t| accepted as f64 >= t * steps.len() as f64))
    }

    /// Depth changes this request may still make beyond the one back to a depth that gained.
    fn depth_changes_left(&self) -> u32 {
        let spent =
            self.depth_changes - self.resumed_with.0 + u32::from(self.reduced_from.is_some());
        ADAPTIVE_MAX_DEPTH_CHANGES.saturating_sub(spent)
    }

    /// Proposer switches this request may still make since drafting last resumed.
    fn switches_left(&self) -> u32 {
        ADAPTIVE_MAX_SWITCHES.saturating_sub(self.proposer_switches - self.resumed_with.1)
    }

    /// Forget what the active depth's steps showed: the depth, the tree or the proposer changed.
    fn reset_depth_steps(&mut self) {
        self.depth_steps.clear();
        self.depth_gained = false;
        self.clear_streak = 0;
    }

    /// Run at `to` from the next step on, and record why.
    fn move_depth(&mut self, to: u32, reason: String, generated_tokens: u64) -> AdaptiveAction {
        let from = self.active_depth;
        self.active_depth = to;
        self.depth_changes += 1;
        self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
        self.prev_depth_baseline = None;
        self.incumbent_accept_ratio = None;
        self.reset_window();
        self.reset_clear_loss();
        self.reset_depth_steps();
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: generated_tokens,
            verify_step: self.total_verifies,
            kind: if to > from {
                AdaptiveEventKind::DepthIncreased
            } else {
                AdaptiveEventKind::DepthDecreased
            },
            from_proposer: self.active_proposer,
            from_depth: from,
            to_proposer: self.active_proposer,
            to_depth: to,
            reason,
        });
        AdaptiveAction::ResizeDepth { from, to }
    }

    /// Move to a shallower depth where the active depth's own steps say it is faster: than a depth
    /// that still gains by [`ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN`], or, after a `loss`, than that
    /// depth and plain decoding both. A depth whose cost is not measured yet is tried first
    /// ([`DepthTrial`]).
    fn try_shallower(
        &mut self,
        loss: Option<MonitorDecision>,
        generated_tokens: u64,
    ) -> Option<AdaptiveAction> {
        let from = self.active_depth;
        if self.cooldown_remaining > 0 || self.depth_steps.len() < MIN_TIMED_WINDOW_STEPS as usize {
            return None;
        }
        let (here, _) = self.speed_at(&self.depth_steps, from)?;
        let (to, speed, measured) = (1..from)
            .filter_map(|d| {
                let (speed, measured) = self.speed_at(&self.depth_steps, d)?;
                Some((d, speed, measured))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        // A move and the way back from it both count.
        if self.depth_changes_left() < 2
            || !self.shallower_wins(&self.depth_steps, here, to, speed, loss.is_some())
        {
            return None;
        }
        let trial = DepthTrial {
            from,
            from_steps: self.depth_steps.clone(),
            from_gained: self.depth_gained,
            loss,
            steps: 0,
        };
        let reason = format!(
            "depth {from} ran at {here:.2}x plain and {} at {speed:.2}x by the same steps ({}); \
             shrunk depth {from} -> {to}",
            to,
            if measured { "measured" } else { "trying it" },
        );
        let action = self.move_depth(to, reason, generated_tokens);
        if measured {
            self.keep_shallower(&trial);
        } else {
            self.depth_trial = Some(trial);
        }
        Some(action)
    }

    fn shallower_wins(
        &self,
        steps: &[TimedStep],
        here: f64,
        to: u32,
        speed: f64,
        losing: bool,
    ) -> bool {
        if losing {
            speed > here && self.beats_plain(steps, to, speed)
        } else {
            speed * (1.0 - ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN) > here
        }
    }

    /// The active depth replaces `trial.from`: for good where that never gained.
    fn keep_shallower(&mut self, trial: &DepthTrial) {
        if trial.from_gained {
            self.reduced_from = Some(trial.from);
        } else {
            self.cap_depth_for(self.active_proposer, self.active_depth);
        }
    }

    /// Judge a shallower depth once its cost is measured, or after a window that could not.
    fn step_depth_trial(&mut self, mut trial: DepthTrial, generated_tokens: u64) -> AdaptiveAction {
        let depth = self.active_depth;
        trial.steps += 1;
        let tried = self.speed_at(&trial.from_steps, depth);
        let measured = tried.is_some_and(|(_, measured)| measured);
        if !measured && trial.steps < ACCEPTANCE_PROBE_VERIFIES {
            self.depth_trial = Some(trial);
            return AdaptiveAction::Continue;
        }
        let here = self.speed_at(&trial.from_steps, trial.from);
        if let (Some((speed, true)), Some((here, _))) = (tried, here) {
            if self.shallower_wins(&trial.from_steps, here, depth, speed, trial.loss.is_some()) {
                self.keep_shallower(&trial);
                return AdaptiveAction::Continue;
            }
        }
        if let Some(loss) = trial.loss {
            self.active_depth = trial.from;
            return self.handle_losing_decision(loss, generated_tokens, false);
        }
        let reason = match (tried, here) {
            (Some((speed, true)), Some((here, _))) => format!(
                "depth {depth} measured {speed:.2}x plain against {here:.2}x at depth {}; went back",
                trial.from
            ),
            _ => format!(
                "depth {depth} ran too few full-width steps to measure; went back to depth {}",
                trial.from
            ),
        };
        let action = self.move_depth(trial.from, reason, generated_tokens);
        self.depth_steps = trial.from_steps;
        self.depth_gained = trial.from_gained;
        action
    }

    fn reset_window(&mut self) {
        self.window_verifies = 0;
        self.window_proposed = 0;
        self.window_accepted = 0;
        self.window_committed = 0;
        self.window_tree_steps = 0;
        self.window_tree_proposed = 0;
        self.window_tree_accepted = 0;
        self.window_verify_ns = 0;
        self.window_total_step_ns = 0;
        self.window_timed.clear();
        self.window_switch_overhead_ns = 0;
    }

    fn effective_tree_rows_for(&self, proposer: ProposerKind) -> u32 {
        let snap = |cap: u32| -> u32 {
            if !self.adaptive {
                cap
            } else if cap >= 16 {
                16
            } else if cap >= 8 {
                8
            } else {
                cap
            }
        };
        if proposer.builds_trees() {
            snap(self.tree_cap.min(self.provisioned_tree_rows))
        } else {
            0
        }
    }

    fn reset_clear_loss(&mut self) {
        self.clear_verifies = 0;
        self.clear_accepted = 0;
        self.clear_timed.clear();
        self.measured_window_seen = false;
    }

    fn clear_loss(&mut self) -> Option<MonitorDecision> {
        if self.measured_window_seen || self.clear_timed.len() < CLEAR_LOSS_MIN_TIMED_STEPS as usize
        {
            return None;
        }
        let plain_step_ns = self.plain_step_ns()?;
        let stretch = Stretch::of(&self.clear_timed);
        if stretch.steps < CLEAR_LOSS_MIN_TIMED_STEPS {
            return None;
        }
        let decision = MonitorDecision {
            window: self.windows + 1,
            verifies: self.clear_verifies,
            accepted: self.clear_accepted,
            timed_steps: stretch.steps,
            timed_tokens: stretch.tokens,
            timed_ns: stretch.ns,
            plain_step_ns: Some(plain_step_ns),
            basis: DemotionBasis::Measured,
            demoted: true,
        };
        let gain = decision.gain()?;
        let optimistic = gain * stretch.optimistic_tokens_factor();
        if optimistic.is_nan() || optimistic >= CLEAR_LOSS_GAIN {
            return None;
        }
        self.windows += 1;
        Some(decision)
    }

    /// Whether steps that gain `gain` over plain decoding (measured, where there are enough) and
    /// accept `accepted` drafts each lose to it, and on what that rests.
    fn verdict(&self, gain: Option<f64>, accepted: f64) -> (bool, DemotionBasis) {
        let measured_loss = gain.map(|gain| gain < 1.0 - MEASURED_GAIN_MARGIN);
        let static_loss = demotion_threshold(self.active_proposer, self.active_depth, self.plain)
            .is_some_and(|t| accepted < t);
        match (self.plain, measured_loss) {
            (PlainDecode::MlxPipelined, Some(true)) => (true, DemotionBasis::Measured),
            (PlainDecode::MlxPipelined, measured) if static_loss || measured.is_none() => {
                (static_loss, DemotionBasis::Static)
            }
            (_, Some(loss)) => (loss, DemotionBasis::Measured),
            (_, None) => (static_loss, DemotionBasis::Static),
        }
    }

    fn evaluate_window(&mut self) -> MonitorDecision {
        self.windows += 1;
        let plain_step_ns = self.plain_step_ns();
        let stretch = Stretch::of(&self.window_timed);
        let window_timed_ns = if stretch.steps >= MIN_TIMED_WINDOW_STEPS
            && stretch.tokens > 0
            && self.window_committed > 0
            && self.window_switch_overhead_ns > 0
        {
            let overhead = ((self.window_switch_overhead_ns as f64)
                * (stretch.tokens as f64 / self.window_committed as f64))
                .round() as u64;
            stretch.ns.saturating_add(overhead)
        } else {
            stretch.ns
        };
        let mut decision = MonitorDecision {
            window: self.windows,
            verifies: self.window_verifies,
            accepted: self.window_accepted,
            timed_steps: stretch.steps,
            timed_tokens: stretch.tokens,
            timed_ns: window_timed_ns,
            plain_step_ns,
            basis: DemotionBasis::Static,
            demoted: false,
        };
        let gain = decision
            .gain()
            .filter(|_| stretch.steps >= MIN_TIMED_WINDOW_STEPS);
        (decision.demoted, decision.basis) = self.verdict(gain, decision.mean_accepted_length());
        // Acceptance is lumpy: a window of a proposer that gains can lose. One that the steps
        // before it make unremarkable is judged together with them; one that they do not is a
        // change, and judged alone, and so is the second clear loss in a row.
        let newest = if self.timed {
            self.window_timed.len()
        } else {
            self.window_verifies as usize
        };
        let before = self.depth_steps.len().saturating_sub(newest);
        if !decision.demoted {
            self.clear_streak = 0;
        }
        if decision.demoted && before > 1 {
            let (earlier, newest) = self.depth_steps.split_at(before);
            let changed = Stretch::of(newest).commits_fewer_than(&Stretch::of(earlier));
            let all = Stretch::of(&self.depth_steps);
            let all_gain = plain_step_ns
                .filter(|_| all.ns > 0)
                .map(|plain| (plain * all.tokens) as f64 / all.ns as f64);
            let clear =
                gain.is_some_and(|g| g * stretch.optimistic_tokens_factor() < CLEAR_LOSS_GAIN);
            self.clear_streak = if clear { self.clear_streak + 1 } else { 0 };
            decision.demoted = changed
                || self.clear_streak >= 2
                || self.verdict(all_gain, all.mean_tokens() - 1.0).0;
        }
        decision
    }

    fn step_active_probe(
        &mut self,
        input: AdaptiveStepInput,
        timed_step: Option<TimedStep>,
        switch_overhead_ns: u64,
    ) -> AdaptiveAction {
        let mut probe = self.active_probe.take().expect("checked is_some");
        probe.steps += 1;
        probe.accepted += input.accepted as u64;
        probe.committed += input.committed.max(1) as u64;
        probe.switch_overhead_ns = probe.switch_overhead_ns.saturating_add(switch_overhead_ns);
        if let Some(ts) = timed_step {
            probe.timed.push(ts);
        }

        // Fast abort if alternate proposer accepts nothing over its first 3 probe steps.
        let early_fail = probe.steps >= 3 && probe.accepted == 0;
        if !early_fail && probe.steps < ADAPTIVE_PROBE_STEPS {
            self.active_probe = Some(probe);
            return AdaptiveAction::Continue;
        }

        let stretch = Stretch::of(&probe.timed);
        let steady_ns_per_tok = (stretch.steps >= ADAPTIVE_PROBE_MIN_TIMED_STEPS
            && stretch.tokens > 0
            && stretch.ns > 0)
            .then(|| stretch.ns as f64 / stretch.tokens as f64);
        // Amortize any one-time switch-back catch-up across the probe's committed tokens outside
        // `Stretch::of` so host-stall filtering never drops legitimate switching overhead.
        let probe_ns_per_tok = steady_ns_per_tok.map(|steady| {
            steady + (probe.switch_overhead_ns as f64 / probe.committed.max(1) as f64)
        });
        let probe_tok_per_verify = probe.committed as f64 / f64::from(probe.steps.max(1));

        let plain_ok = match (probe_ns_per_tok, self.plain_step_ns()) {
            (Some(p_ns), Some(plain)) if plain > 0 => {
                p_ns <= (plain as f64) * (1.0 + MEASURED_GAIN_MARGIN)
            }
            _ => true,
        };

        let (wins, reason) = if early_fail {
            (
                false,
                format!(
                    "probe `{}` aborted after {} steps with 0 accepted drafts; reverted to `{}`",
                    probe.probe_proposer.label(),
                    probe.steps,
                    probe.incumbent_proposer.label()
                ),
            )
        } else if let (Some(p_ns), Some(inc_ns)) = (probe_ns_per_tok, probe.incumbent_ns_per_token)
        {
            let target_ns = inc_ns * (1.0 - ADAPTIVE_SWITCH_IMPROVEMENT_MARGIN);
            let beats = p_ns < target_ns && plain_ok;
            let overhead_note = if probe.switch_overhead_ns > 0 {
                format!(
                    " (incl. {:.2} ms catch-up)",
                    probe.switch_overhead_ns as f64 / 1e6
                )
            } else {
                String::new()
            };
            (
                beats,
                format!(
                    "probe `{}` {:.2} ms/tok{overhead_note} vs incumbent `{}` {:.2} ms/tok ({})",
                    probe.probe_proposer.label(),
                    p_ns / 1e6,
                    probe.incumbent_proposer.label(),
                    inc_ns / 1e6,
                    if beats { "switched" } else { "reverted" }
                ),
            )
        } else {
            let beats = probe.accepted > 0
                && probe_tok_per_verify
                    > probe.incumbent_tokens_per_verify * ADAPTIVE_UNTIMED_SWITCH_GAIN;
            (
                beats,
                format!(
                    "probe `{}` {:.2} tok/verify vs incumbent `{}` {:.2} tok/verify ({})",
                    probe.probe_proposer.label(),
                    probe_tok_per_verify,
                    probe.incumbent_proposer.label(),
                    probe.incumbent_tokens_per_verify,
                    if beats { "switched" } else { "reverted" }
                ),
            )
        };

        self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
        self.incumbent_accept_ratio = None;
        self.reset_window();
        self.reset_clear_loss();

        if wins {
            self.active_proposer = probe.probe_proposer;
            self.active_depth = probe.probe_depth;
            self.active_tree_rows = self.effective_tree_rows_for(probe.probe_proposer);
            self.proposer_switches += 1;
            if let Some(s_ns) = steady_ns_per_tok.or(probe_ns_per_tok) {
                self.incumbent_ns_per_token = Some(s_ns);
            }
            self.incumbent_tokens_per_verify = probe_tok_per_verify;
            self.prev_depth_baseline = None;
            self.reset_depth_steps();
            self.reduced_from = None;
            self.prev_tree_baseline = None;
            self.events.push(AdaptiveSpeculativeEvent {
                token_offset: input.generated_tokens,
                verify_step: self.total_verifies,
                kind: AdaptiveEventKind::ProposerSwitched,
                from_proposer: probe.incumbent_proposer,
                from_depth: probe.incumbent_depth,
                to_proposer: probe.probe_proposer,
                to_depth: probe.probe_depth,
                reason,
            });
            AdaptiveAction::Continue
        } else {
            if !self.ruled_out.contains(&probe.probe_proposer) {
                self.ruled_out.push(probe.probe_proposer);
            }
            self.active_proposer = probe.incumbent_proposer;
            self.active_depth = probe.incumbent_depth;
            self.active_tree_rows = self.effective_tree_rows_for(probe.incumbent_proposer);
            self.events.push(AdaptiveSpeculativeEvent {
                token_offset: input.generated_tokens,
                verify_step: self.total_verifies,
                kind: AdaptiveEventKind::ProbeReverted,
                from_proposer: probe.probe_proposer,
                from_depth: probe.probe_depth,
                to_proposer: probe.incumbent_proposer,
                to_depth: probe.incumbent_depth,
                reason,
            });
            AdaptiveAction::SwitchProposer {
                from: probe.probe_proposer,
                to: probe.incumbent_proposer,
                depth: probe.incumbent_depth,
            }
        }
    }

    /// Minimum `prompt_lookup` peek match length required to count toward a bounded probe streak.
    ///
    /// When the incumbent is a GPU proposer (`mtp`, `block_draft`, `draft_model`), require the
    /// peeked match to meaningfully challenge the incumbent's current depth (at least 3 tokens,
    /// and at least `active_depth`, capped at `prompt_lookup`'s own probe depth so deep lagging
    /// GPU proposers can still be challenged within the engine's peek horizon).
    fn lookup_probe_min_peek(&self) -> usize {
        if is_gpu_proposer(self.active_proposer) {
            let probe_depth = self.candidate_recommended_depth(ProposerKind::PromptLookup) as usize;
            (self.active_depth as usize).max(3).min(probe_depth.max(2))
        } else {
            2
        }
    }

    fn max_incumbent_accept_ratio_for_lookup(&self) -> f64 {
        match self.plain {
            PlainDecode::Candle => ADAPTIVE_LOOKUP_MAX_INCUMBENT_ACCEPT_RATIO_CANDLE,
            PlainDecode::MlxPipelined | PlainDecode::MlxUnpipelined => {
                ADAPTIVE_LOOKUP_MAX_INCUMBENT_ACCEPT_RATIO
            }
        }
    }

    /// Current incumbent acceptance ratio (`accepted / proposed`) once at least
    /// [`ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES`] verify steps have been observed for the
    /// incumbent, or `None` if insufficient samples exist yet.
    fn current_incumbent_accept_ratio(&self) -> Option<f64> {
        if self.window_verifies >= ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES
            && self.window_proposed > 0
        {
            Some(self.window_accepted as f64 / self.window_proposed as f64)
        } else if self.window_verifies > 0 && self.window_proposed > 0 {
            let prev = self.incumbent_accept_ratio?;
            let partial = self.window_accepted as f64 / self.window_proposed as f64;
            Some(prev.max(partial))
        } else {
            self.incumbent_accept_ratio
        }
    }

    fn maybe_start_probe(&mut self, generated_tokens: u64) -> Option<AdaptiveAction> {
        let have_baseline =
            self.incumbent_ns_per_token.is_some() || (!self.timed && self.total_verifies >= 4);
        let (probe_proposer, reason, is_dry_recovery) = if is_gpu_proposer(self.active_proposer)
            && !self.lookup_cascade_configured()
            && self.lookup_match_streak >= ADAPTIVE_LOOKUP_TRIGGER_MATCHES
            && self.can_switch_to(ProposerKind::PromptLookup)
            && (have_baseline || self.window_verifies >= ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES)
        {
            let max_inc_ratio = self.max_incumbent_accept_ratio_for_lookup();
            let inc_ratio = self.current_incumbent_accept_ratio()?;
            if inc_ratio >= max_inc_ratio {
                return None;
            }
            let min_peek = self.lookup_probe_min_peek();
            (
                ProposerKind::PromptLookup,
                format!(
                    "prompt_lookup matched >={min_peek} tokens for {} consecutive steps while `{}` \
                     acceptance {:.0}% < {:.0}%; starting bounded probe",
                    self.lookup_match_streak,
                    self.active_proposer.label(),
                    inc_ratio * 100.0,
                    max_inc_ratio * 100.0,
                ),
                false,
            )
        } else if self.active_proposer == ProposerKind::PromptLookup
            && self.lookup_dry_streak >= ADAPTIVE_LOOKUP_DRY_STEPS
        {
            let gpu = self.switchable.iter().copied().find(|&k| {
                k != ProposerKind::None
                    && k != ProposerKind::PromptLookup
                    && !self.ruled_out.contains(&k)
            })?;
            (
                gpu,
                format!(
                    "prompt_lookup accepted 0 drafts for {} consecutive steps; probing `{}`",
                    self.lookup_dry_streak,
                    gpu.label()
                ),
                true,
            )
        } else {
            return None;
        };

        let probe_depth = self.candidate_recommended_depth(probe_proposer);
        let inc_proposer = self.active_proposer;
        let inc_depth = self.active_depth;

        // Snapshot current incumbent cost/token. When recovering from a dry `prompt_lookup`
        // streak, compare against the dry streak's own recent cost (or plain baseline) rather
        // than a stale repeated-context rate from earlier in the request.
        let inc_ns_per_tok = if is_dry_recovery {
            let dry_tail: Vec<TimedStep> = self
                .window_timed
                .iter()
                .rev()
                .take(self.lookup_dry_streak as usize)
                .take_while(|ts| ts.tokens <= 1)
                .copied()
                .collect();
            let stretch = Stretch::of(&dry_tail);
            (stretch.steps >= 2 && stretch.tokens > 0 && stretch.ns > 0)
                .then(|| stretch.ns as f64 / stretch.tokens as f64)
                .or_else(|| self.plain_step_ns().map(|p| p as f64))
        } else {
            let recent = {
                let stretch = Stretch::of(&self.window_timed);
                (stretch.steps >= 2 && stretch.tokens > 0 && stretch.ns > 0)
                    .then(|| stretch.ns as f64 / stretch.tokens as f64)
            };
            recent.or(self.incumbent_ns_per_token)
        };
        let inc_tok_per_verify = if is_dry_recovery {
            // A dry lookup streak accepted 0 drafts -> 1 committed token per verify step.
            1.0
        } else if self.window_verifies > 0 {
            self.window_committed as f64 / f64::from(self.window_verifies)
        } else {
            self.incumbent_tokens_per_verify
        };

        self.active_probe = Some(ProbeState {
            incumbent_proposer: inc_proposer,
            incumbent_depth: inc_depth,
            incumbent_ns_per_token: inc_ns_per_tok,
            incumbent_tokens_per_verify: inc_tok_per_verify,
            probe_proposer,
            probe_depth,
            steps: 0,
            accepted: 0,
            committed: 0,
            timed: Vec::new(),
            switch_overhead_ns: 0,
        });
        self.active_proposer = probe_proposer;
        self.active_depth = probe_depth;
        self.active_tree_rows = self.effective_tree_rows_for(probe_proposer);
        self.lookup_match_streak = 0;
        self.last_lookup_peek_len = 0;
        self.lookup_dry_streak = 0;
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: generated_tokens,
            verify_step: self.total_verifies,
            kind: AdaptiveEventKind::ProbeStarted,
            from_proposer: inc_proposer,
            from_depth: inc_depth,
            to_proposer: probe_proposer,
            to_depth: probe_depth,
            reason,
        });
        Some(AdaptiveAction::SwitchProposer {
            from: inc_proposer,
            to: probe_proposer,
            depth: probe_depth,
        })
    }

    fn handle_losing_window(
        &mut self,
        decision: MonitorDecision,
        window_accepted: u64,
        window_verifies: u32,
        window_tree_steps: u32,
        generated_tokens: u64,
    ) -> AdaptiveAction {
        let severe_loss = decision.gain().is_some_and(|g| g < CLEAR_LOSS_GAIN);

        // When tree verification is active (`16` -> `8` -> `0`) and drafts are partially accepted,
        // downsize tree width or fall back to linear verification before cutting depth or
        // discarding the proposer.
        if window_accepted > 0
            && window_tree_steps > 0
            && self.active_proposer.builds_trees()
            && self.active_tree_rows > 0
            && self.tree_resizes < ADAPTIVE_MAX_TREE_RESIZES
            && self.cooldown_remaining == 0
        {
            let from = self.active_tree_rows;
            let to = if from > 8 { 8.min(self.tree_cap) } else { 0 };
            if to < from {
                self.active_tree_rows = to;
                self.reset_depth_steps();
                self.tree_cap = self.tree_cap.min(to);
                self.tree_resizes += 1;
                self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                self.prev_tree_baseline = None;
                self.incumbent_accept_ratio = None;
                self.reset_clear_loss();
                self.last_monitor = Some(MonitorDecision {
                    demoted: false,
                    ..decision
                });
                let kind = if to == 0 {
                    AdaptiveEventKind::TreeDisabled
                } else {
                    AdaptiveEventKind::TreeDecreased
                };
                let mal = window_accepted as f64 / f64::from(window_verifies.max(1));
                let reason = match decision.gain() {
                    Some(g) => format!(
                        "window {} measured gain {:.2}x < {:.2}x with mal {:.2}; {} tree_rows {} -> {}",
                        decision.window,
                        g,
                        1.0 - MEASURED_GAIN_MARGIN,
                        mal,
                        if to == 0 { "disabled" } else { "downsized" },
                        from,
                        to
                    ),
                    None => format!(
                        "window {} mal {:.2} below break-even; {} tree_rows {} -> {}",
                        decision.window,
                        mal,
                        if to == 0 { "disabled" } else { "downsized" },
                        from,
                        to
                    ),
                };
                self.events.push(AdaptiveSpeculativeEvent {
                    token_offset: generated_tokens,
                    verify_step: self.total_verifies,
                    kind,
                    from_proposer: self.active_proposer,
                    from_depth: self.active_depth,
                    to_proposer: self.active_proposer,
                    to_depth: self.active_depth,
                    reason,
                });
                return AdaptiveAction::ResizeTree { from, to };
            }
        }

        // When the loss is marginal, a shallower depth may still gain: try it before giving up on
        // the proposer.
        if !severe_loss {
            if let Some(action) = self.try_shallower(Some(decision), generated_tokens) {
                // Record the window as non-demoting so `speculative_demoted_at` and
                // `speculative_monitor.demoted` remain consistent.
                self.last_monitor = Some(MonitorDecision {
                    demoted: false,
                    ..decision
                });
                return action;
            }
        }

        self.handle_losing_decision(decision, generated_tokens, false)
    }

    fn handle_losing_decision(
        &mut self,
        decision: MonitorDecision,
        generated_tokens: u64,
        clear_loss: bool,
    ) -> AdaptiveAction {
        let losing_proposer = self.active_proposer;
        let losing_depth = self.active_depth;
        if let Some(gained) = self.reduced_from.take() {
            self.last_monitor = Some(MonitorDecision {
                demoted: false,
                ..decision
            });
            let reason = format!(
                "depth {losing_depth} lost ({}); went back to depth {gained}, which gained",
                describe_loss(&decision, clear_loss)
            );
            return self.move_depth(gained, reason, generated_tokens);
        }
        if !self.ruled_out.contains(&losing_proposer) {
            self.ruled_out.push(losing_proposer);
        }

        // Before pausing, see if an eligible non-ruled-out alternate proposer
        // makes sense (for `PromptLookup`, only when a repeated-context match is actually present).
        if self.switches_left() > 0 {
            let alternate = self.switchable.iter().copied().find(|&k| {
                if k == ProposerKind::None || k == losing_proposer || self.ruled_out.contains(&k) {
                    return false;
                }
                if k == ProposerKind::PromptLookup {
                    self.lookup_match_streak >= 1 || self.last_lookup_peek_len >= 2
                } else {
                    true
                }
            });
            if let Some(next_proposer) = alternate {
                let next_depth = self.candidate_recommended_depth(next_proposer);
                self.active_proposer = next_proposer;
                self.active_depth = next_depth;
                self.active_tree_rows = self.effective_tree_rows_for(next_proposer);
                self.proposer_switches += 1;
                self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                self.prev_depth_baseline = None;
                self.reset_depth_steps();
                self.prev_tree_baseline = None;
                self.incumbent_ns_per_token = None;
                self.incumbent_accept_ratio = None;
                self.lookup_match_streak = 0;
                self.last_lookup_peek_len = 0;
                self.reset_window();
                self.reset_clear_loss();
                self.last_monitor = Some(MonitorDecision {
                    demoted: false,
                    ..decision
                });
                let reason = format!(
                    "`{}` ruled out ({}); switched to `{}` at depth {}",
                    losing_proposer.label(),
                    describe_loss(&decision, clear_loss),
                    next_proposer.label(),
                    next_depth
                );
                self.events.push(AdaptiveSpeculativeEvent {
                    token_offset: generated_tokens,
                    verify_step: self.total_verifies,
                    kind: AdaptiveEventKind::ProposerSwitched,
                    from_proposer: losing_proposer,
                    from_depth: losing_depth,
                    to_proposer: next_proposer,
                    to_depth: next_depth,
                    reason,
                });
                return AdaptiveAction::SwitchProposer {
                    from: losing_proposer,
                    to: next_proposer,
                    depth: next_depth,
                };
            }
        }

        let reason = format!(
            "paused `{}` (depth {losing_depth}), decoding plain: {}",
            losing_proposer.label(),
            describe_loss(&decision, clear_loss)
        );
        self.pause_drafting(decision, reason, generated_tokens)
    }

    /// Stop drafting after `decision`, and decode plain until it pays again ([`Pause`]).
    fn pause_drafting(
        &mut self,
        decision: MonitorDecision,
        reason: String,
        generated_tokens: u64,
    ) -> AdaptiveAction {
        // Lookup was right too rarely to have been worth resuming: ask for more of it next time.
        if let Some((tokens, cost)) = self.resumed_lookup.take() {
            self.lookup_watch = if (tokens as f64) < cost {
                (self.lookup_watch * 2).min(LOOKUP_WATCH_MAX_STEPS)
            } else {
                LOOKUP_WATCH_STEPS
            };
        }
        self.last_monitor = Some(decision);
        self.ruled_out.clear();
        self.reduced_from = None;
        self.proposer_switches += 1;
        self.begin_pause(generated_tokens, FIRST_ATTEMPT_WAIT_TOKENS, reason);
        AdaptiveAction::DemoteToPlain
    }

    /// Decode plain from here on, and try the model's proposer after `wait` tokens.
    fn begin_pause(&mut self, generated_tokens: u64, wait: u32, reason: String) {
        let (from_proposer, from_depth) = (self.active_proposer, self.active_depth);
        self.pause = Some(Pause {
            at: generated_tokens,
            retry: self
                .switchable
                .iter()
                .copied()
                .find(|&k| is_gpu_proposer(k)),
            wait,
            attempt: None,
            failed: 0,
            guess: None,
            guessed: Vec::new(),
        });
        self.become_active(ProposerKind::None, 0);
        self.plain_reason = Some(reason.clone());
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: generated_tokens,
            verify_step: self.total_verifies,
            kind: AdaptiveEventKind::FallbackToPlain,
            from_proposer,
            from_depth,
            to_proposer: ProposerKind::None,
            to_depth: 0,
            reason,
        });
    }

    fn become_active(&mut self, proposer: ProposerKind, depth: u32) {
        self.active_proposer = proposer;
        self.active_depth = depth;
        self.active_tree_rows = self.effective_tree_rows_for(proposer);
    }

    /// A plain token of a pause ([`AdaptiveStepPlan::paused`]) is the last one of `history`, the
    /// prompt and everything generated: whether to draft again from the next step on.
    pub fn observe_plain(&mut self, history: &[i32], generated_tokens: u64) -> AdaptiveAction {
        if self.can_resume_lookup() {
            let depth = self.candidate_recommended_depth(ProposerKind::PromptLookup) as usize;
            let pause = self.pause.as_mut().expect("paused");
            let step = pause.guess.take_if(|(at, drafts)| {
                let seen = history.len() - *at;
                seen > drafts.len() || history.last() != drafts.get(seen - 1)
            });
            if pause.guess.is_none() {
                let drafts = ngram_propose(history, PROMPT_LOOKUP_MAX_NGRAM, depth);
                pause.guess = Some((history.len(), drafts));
            }
            if let Some((at, drafts)) = step {
                let action = self.observe_guess(history.len() - at, drafts.len(), generated_tokens);
                if action != AdaptiveAction::Continue {
                    return action;
                }
            }
        }
        self.observe_wait(generated_tokens)
    }

    fn can_resume_lookup(&self) -> bool {
        self.pause.as_ref().is_some_and(|p| p.attempt.is_none())
            && self.may_run(ProposerKind::PromptLookup)
    }

    /// Prompt lookup would have committed `tokens` in one step of `drafts` drafts.
    fn observe_guess(
        &mut self,
        tokens: usize,
        drafts: usize,
        generated_tokens: u64,
    ) -> AdaptiveAction {
        let proposer = ProposerKind::PromptLookup;
        let depth = self.candidate_recommended_depth(proposer);
        let pause = self.pause.as_mut().expect("paused");
        if pause.guessed.len() == self.lookup_watch {
            pause.guessed.remove(0);
        }
        pause.guessed.push(TimedStep {
            tokens: tokens as u64,
            width: 1 + drafts as u64,
            ns: 0,
        });
        if pause.guessed.len() < self.lookup_watch {
            return AdaptiveAction::Continue;
        }
        let guessed = pause.guessed.clone();
        self.become_active(proposer, depth);
        let speed = match self.speed_at(&guessed, depth) {
            Some((speed, _)) => speed,
            // Lookup has not run in this request: the recorded break-even.
            None => {
                let cost = |s: &TimedStep| {
                    1.0 + demotion_threshold(proposer, s.width as u32 - 1, self.plain)
                        .unwrap_or(PROMPT_LOOKUP_DEMOTE_BELOW * f64::from(u8::from(s.width > 1)))
                };
                guessed.iter().map(|s| s.tokens as f64).sum::<f64>()
                    / guessed.iter().map(cost).sum::<f64>()
            }
        };
        let sure = speed * Stretch::of(&guessed).tokens_factor(-LOOKUP_RESUME_Z);
        if sure < RESUME_GAIN || !self.beats_plain(&guessed, depth, speed) {
            self.become_active(ProposerKind::None, 0);
            return AdaptiveAction::Continue;
        }
        let why = format!(
            "`{}` would have run at {speed:.2}x plain over its last {} steps",
            proposer.label(),
            guessed.len()
        );
        self.resume_drafting(why, generated_tokens)
    }

    /// One more plain token of a pause: try its proposer again once enough have passed.
    fn observe_wait(&mut self, generated_tokens: u64) -> AdaptiveAction {
        let Some(pause) = self.pause.as_mut().filter(|p| p.attempt.is_none()) else {
            return AdaptiveAction::Continue;
        };
        let Some(proposer) = pause.retry else {
            return AdaptiveAction::Continue;
        };
        pause.wait = pause.wait.saturating_sub(1);
        if pause.wait > 0 {
            return AdaptiveAction::Continue;
        }
        pause.attempt = Some(Attempt::default());
        let depth = self.candidate_recommended_depth(proposer);
        self.become_active(proposer, depth);
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: generated_tokens,
            verify_step: self.total_verifies,
            kind: AdaptiveEventKind::ProbeStarted,
            from_proposer: ProposerKind::None,
            from_depth: 0,
            to_proposer: proposer,
            to_depth: depth,
            reason: format!("trying paused `{}`", proposer.label()),
        });
        AdaptiveAction::SwitchProposer {
            from: ProposerKind::None,
            to: proposer,
            depth,
        }
    }

    /// One step of a paused proposer's try: it drafts again where the steps beat plain decoding,
    /// and waits for longer the more they lost where they do not.
    fn observe_attempt(&mut self, input: AdaptiveStepInput) -> AdaptiveAction {
        let (proposer, depth) = (self.active_proposer, self.active_depth);
        let plain = self.plain_step_ns().filter(|&ns| ns > 0);
        let pause = self.pause.as_mut().expect("paused");
        let attempt = pause.attempt.as_mut().expect("trying");
        attempt.accepted += input.accepted as u64;
        attempt.ns = attempt.ns.saturating_add(input.cost.effective_total_ns());
        attempt.steps.push(TimedStep {
            tokens: input.committed.max(1) as u64,
            width: 1 + input.drafts as u64,
            ns: 0,
        });
        let steps = attempt.steps.len();
        if steps < ATTEMPT_DRY_STEPS || (attempt.accepted > 0 && steps < ATTEMPT_STEPS) {
            return AdaptiveAction::Continue;
        }
        let attempt = pause.attempt.take().expect("trying");
        let speed = self.speed_at(&attempt.steps, depth).map(|(speed, _)| speed);
        let seen = format!(
            "{} accepted in {steps} steps, {} plain",
            attempt.accepted,
            speed.map_or("unmeasured against".into(), |s| format!("{s:.2}x")),
        );
        if speed.is_some_and(|s| s >= RESUME_GAIN && self.beats_plain(&attempt.steps, depth, s)) {
            return self.resume_drafting(
                format!("tried `{}`: {seen}", proposer.label()),
                input.generated_tokens,
            );
        }
        let tokens: u64 = attempt.steps.iter().map(|s| s.tokens).sum();
        let cost = match plain {
            Some(plain) if self.timed => attempt.ns as f64 / plain as f64,
            _ => tokens as f64 / speed.unwrap_or(1.0),
        };
        self.become_active(ProposerKind::None, 0);
        let pause = self.pause.as_mut().expect("paused");
        pause.wait = attempt_wait(cost - tokens as f64);
        pause.failed += 1;
        pause.guess = None;
        let (failed, wait) = (pause.failed, pause.wait);
        let reason = format!(
            "paused `{}` did not gain in {failed} tries; the last: {seen}; the next after {wait} \
             plain tokens",
            proposer.label()
        );
        // What the request began with is no longer why it decodes plain.
        if pause.at == 0 {
            self.plain_reason = Some(reason.clone());
        }
        // The try's own start, and the outcome of the one before it in this pause: a long reply
        // has many, and one entry that counts them says as much.
        self.events.pop();
        if failed > 1 {
            self.events.pop();
        }
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: input.generated_tokens,
            verify_step: self.total_verifies,
            kind: AdaptiveEventKind::ProbeReverted,
            from_proposer: proposer,
            from_depth: depth,
            to_proposer: ProposerKind::None,
            to_depth: 0,
            reason,
        });
        AdaptiveAction::SwitchProposer {
            from: proposer,
            to: ProposerKind::None,
            depth: 0,
        }
    }

    /// End the pause: the active proposer drafts from the next step on.
    fn resume_drafting(&mut self, why: String, generated_tokens: u64) -> AdaptiveAction {
        let (to_proposer, to_depth) = (self.active_proposer, self.active_depth);
        self.pause = None;
        self.resumed_lookup = (to_proposer == ProposerKind::PromptLookup).then_some((0, 0.0));
        self.plain_reason = None;
        if let Some(monitor) = self.last_monitor.as_mut() {
            monitor.demoted = false;
        }
        self.proposer_switches += 1;
        self.resumed_with = (self.depth_changes, self.proposer_switches);
        self.cooldown_remaining = 0;
        self.prev_depth_baseline = None;
        self.prev_tree_baseline = None;
        self.incumbent_ns_per_token = None;
        self.incumbent_accept_ratio = None;
        self.lookup_match_streak = 0;
        self.last_lookup_peek_len = 0;
        self.lookup_dry_streak = 0;
        self.reset_window();
        self.reset_clear_loss();
        self.reset_depth_steps();
        self.events.push(AdaptiveSpeculativeEvent {
            token_offset: generated_tokens,
            verify_step: self.total_verifies,
            kind: AdaptiveEventKind::ProposerSwitched,
            from_proposer: ProposerKind::None,
            from_depth: 0,
            to_proposer,
            to_depth,
            reason: format!("{why}; drafting resumed"),
        });
        AdaptiveAction::SwitchProposer {
            from: ProposerKind::None,
            to: to_proposer,
            depth: to_depth,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_adapt_tree_rows(
        &mut self,
        decision: MonitorDecision,
        window_tree_steps: u32,
        window_tree_proposed: u64,
        window_tree_accepted: u64,
        window_verify_ns: u64,
        window_total_step_ns: u64,
        window_ns_per_tok: Option<f64>,
        generated_tokens: u64,
    ) -> Option<AdaptiveAction> {
        let proposer = self.active_proposer;
        if !proposer.builds_trees() || self.provisioned_tree_rows == 0 || window_tree_steps == 0 {
            return None;
        }
        let from = self.active_tree_rows;
        if from == 0 {
            return None;
        }

        // 1. Revert a prior tree-width promotion if measured ms/tok regressed (anti-oscillation).
        if let (Some((prev_tw, prev_ns)), Some(curr_ns)) =
            (self.prev_tree_baseline, window_ns_per_tok)
        {
            if prev_tw < from {
                if curr_ns > prev_ns * (1.0 + MEASURED_GAIN_MARGIN) {
                    self.active_tree_rows = prev_tw;
                    self.reset_depth_steps();
                    self.tree_cap = self.tree_cap.min(prev_tw);
                    self.tree_resizes += 1;
                    self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                    self.prev_tree_baseline = None;
                    self.incumbent_accept_ratio = None;
                    let kind = if prev_tw == 0 {
                        AdaptiveEventKind::TreeDisabled
                    } else {
                        AdaptiveEventKind::TreeDecreased
                    };
                    let reason = format!(
                        "tree_rows {from} cost {:.2} ms/tok > prior tree_rows {prev_tw} cost {:.2} ms/tok; reverted and capped tree_cap={prev_tw}",
                        curr_ns / 1e6,
                        prev_ns / 1e6
                    );
                    self.events.push(AdaptiveSpeculativeEvent {
                        token_offset: generated_tokens,
                        verify_step: self.total_verifies,
                        kind,
                        from_proposer: proposer,
                        from_depth: self.active_depth,
                        to_proposer: proposer,
                        to_depth: self.active_depth,
                        reason,
                    });
                    return Some(AdaptiveAction::ResizeTree { from, to: prev_tw });
                }
                self.prev_tree_baseline = None;
            }
        }

        let tree_branch_capacity = (f64::from(window_tree_steps)
            * f64::from(self.active_depth.max(1)))
        .min(window_tree_proposed as f64)
        .max(1.0);
        let tree_accept_ratio = (window_tree_accepted as f64 / tree_branch_capacity).min(1.0);
        let mal = window_tree_accepted as f64 / f64::from(window_tree_steps);
        let verify_share = if window_total_step_ns > 0 {
            window_verify_ns as f64 / window_total_step_ns as f64
        } else {
            0.0
        };

        // 2. Downsize `16 -> 8` or disable `<= 8 -> 0` when path-normalized tree acceptance is low
        //    or verify overhead dominates relative to accepted branch length. Routine shrinkage
        //    leaves `tree_cap` intact so high-acceptance spans can still promote back `8 -> 16`;
        //    only measured regression or losing windows permanently cap `tree_cap`.
        if from > 8
            && (tree_accept_ratio < ADAPTIVE_TREE_SHRINK_ACCEPTANCE_RATIO
                || (verify_share >= 0.70 && mal <= 2.0))
        {
            let to = 8.min(self.tree_cap);
            if to < from {
                self.active_tree_rows = to;
                self.reset_depth_steps();
                self.tree_resizes += 1;
                self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                self.prev_tree_baseline = None;
                self.incumbent_accept_ratio = None;
                let reason = format!(
                    "window {} tree path acceptance {:.0}% (mal {:.2}, verify share {:.0}%); downsized tree_rows {} -> {}",
                    decision.window,
                    tree_accept_ratio * 100.0,
                    mal,
                    verify_share * 100.0,
                    from,
                    to
                );
                self.events.push(AdaptiveSpeculativeEvent {
                    token_offset: generated_tokens,
                    verify_step: self.total_verifies,
                    kind: AdaptiveEventKind::TreeDecreased,
                    from_proposer: proposer,
                    from_depth: self.active_depth,
                    to_proposer: proposer,
                    to_depth: self.active_depth,
                    reason,
                });
                return Some(AdaptiveAction::ResizeTree { from, to });
            }
        }
        if from <= 8
            && (tree_accept_ratio < ADAPTIVE_TREE_DISABLE_ACCEPTANCE_RATIO
                || (verify_share >= 0.75 && mal <= 1.1))
        {
            self.active_tree_rows = 0;
            self.reset_depth_steps();
            self.tree_cap = 0;
            self.tree_resizes += 1;
            self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
            self.prev_tree_baseline = None;
            self.incumbent_accept_ratio = None;
            let reason = format!(
                "window {} tree path acceptance {:.0}% (mal {:.2}, verify share {:.0}%); disabled tree_rows {} -> 0 (linear)",
                decision.window,
                tree_accept_ratio * 100.0,
                mal,
                verify_share * 100.0,
                from
            );
            self.events.push(AdaptiveSpeculativeEvent {
                token_offset: generated_tokens,
                verify_step: self.total_verifies,
                kind: AdaptiveEventKind::TreeDisabled,
                from_proposer: proposer,
                from_depth: self.active_depth,
                to_proposer: proposer,
                to_depth: self.active_depth,
                reason,
            });
            return Some(AdaptiveAction::ResizeTree { from, to: 0 });
        }

        // 3. Promote `8 -> 16` (up to `tree_cap`) when tree acceptance and measured gain justify a
        //    wider tree bucket.
        let gain_allows_grow = match decision.gain() {
            Some(g) => g >= 1.0 + MEASURED_GAIN_MARGIN,
            None => true,
        };
        let target = if from < 8 { 8 } else { 16 }.min(self.tree_cap);
        if target > from
            && tree_accept_ratio >= ADAPTIVE_TREE_GROW_ACCEPTANCE_RATIO
            && gain_allows_grow
        {
            if let Some(curr_ns) = window_ns_per_tok {
                self.prev_tree_baseline = Some((from, curr_ns));
            }
            self.active_tree_rows = target;
            self.reset_depth_steps();
            self.tree_resizes += 1;
            self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
            self.incumbent_accept_ratio = None;
            let reason = format!(
                "window {} tree acceptance {:.0}% (mal {:.2}) >= {:.0}%; grew tree_rows {} -> {} (cap {})",
                decision.window,
                tree_accept_ratio * 100.0,
                mal,
                ADAPTIVE_TREE_GROW_ACCEPTANCE_RATIO * 100.0,
                from,
                target,
                self.tree_cap
            );
            self.events.push(AdaptiveSpeculativeEvent {
                token_offset: generated_tokens,
                verify_step: self.total_verifies,
                kind: AdaptiveEventKind::TreeIncreased,
                from_proposer: proposer,
                from_depth: self.active_depth,
                to_proposer: proposer,
                to_depth: self.active_depth,
                reason,
            });
            return Some(AdaptiveAction::ResizeTree { from, to: target });
        }

        None
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_adapt_depth(
        &mut self,
        decision: MonitorDecision,
        window_proposed: u64,
        window_accepted: u64,
        window_verifies: u32,
        window_tree_steps: u32,
        window_ns_per_tok: Option<f64>,
        generated_tokens: u64,
    ) -> Option<AdaptiveAction> {
        let proposer = self.active_proposer;
        let depth = self.active_depth;
        let max_depth = self.max_depth_for(proposer);

        // 1. If we previously grew depth and this measured window has worse ms/token than the
        //    previous depth, revert and cap max_depth so we never oscillate back up.
        if let (Some((prev_p, prev_d, prev_ns)), Some(curr_ns)) =
            (self.prev_depth_baseline, window_ns_per_tok)
        {
            if prev_p == proposer && prev_d < depth {
                if curr_ns > prev_ns * (1.0 + MEASURED_GAIN_MARGIN) {
                    self.active_depth = prev_d;
                    self.cap_depth_for(proposer, prev_d);
                    self.depth_changes += 1;
                    self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                    self.prev_depth_baseline = None;
                    self.incumbent_accept_ratio = None;
                    self.reset_depth_steps();
                    let reason = format!(
                        "depth {depth} cost {:.2} ms/tok > prior depth {prev_d} cost {:.2} ms/tok; \
                         reverted and capped max_depth={prev_d}",
                        curr_ns / 1e6,
                        prev_ns / 1e6
                    );
                    self.events.push(AdaptiveSpeculativeEvent {
                        token_offset: generated_tokens,
                        verify_step: self.total_verifies,
                        kind: AdaptiveEventKind::DepthDecreased,
                        from_proposer: proposer,
                        from_depth: depth,
                        to_proposer: proposer,
                        to_depth: prev_d,
                        reason,
                    });
                    return Some(AdaptiveAction::ResizeDepth {
                        from: depth,
                        to: prev_d,
                    });
                }
                // Growth held or improved cost/token: clear baseline so further growth is allowed.
                self.prev_depth_baseline = None;
            }
        }

        if window_proposed == 0 {
            return None;
        }
        let depth_capacity = (u64::from(window_verifies.max(1)) * u64::from(depth.max(1))) as f64;
        let acceptance_ratio = if window_tree_steps > 0 && self.active_tree_rows > 0 {
            // Tree steps propose up to `tree_rows` candidates across all branches, while each
            // accepted path has length at most `depth`; compare accepted tokens against branch
            // capacity so healthy trees are not falsely read as low linear acceptance.
            (window_accepted as f64 / depth_capacity).min(1.0)
        } else {
            window_accepted as f64 / window_proposed as f64
        };
        let depth_fill_ratio = if window_tree_steps > 0 && self.active_tree_rows > 0 {
            (window_proposed as f64 / depth_capacity).min(1.0)
        } else {
            window_proposed as f64 / depth_capacity
        };
        let depth_saturation = window_accepted as f64 / depth_capacity;
        let mal = window_accepted as f64 / f64::from(window_verifies.max(1));

        // 2. Grow depth only when the current depth window is genuinely saturated (both fill ratio
        //    and accepted/capacity meet threshold — equivalent to `acceptance_ratio >= 0.75` for
        //    fixed-width proposers, while preventing variable-width `prompt_lookup` from growing
        //    depth when matches only partially fill the current depth) and (if timed) gain exceeds
        //    break-even + margin.
        let gain_allows_grow = match decision.gain() {
            Some(g) => g >= 1.0 + MEASURED_GAIN_MARGIN,
            None => true,
        };
        if depth < max_depth
            && acceptance_ratio >= ADAPTIVE_GROW_ACCEPTANCE_RATIO
            && depth_fill_ratio >= ADAPTIVE_GROW_FILL_RATIO
            && depth_saturation >= ADAPTIVE_GROW_ACCEPTANCE_RATIO
            && gain_allows_grow
        {
            let step =
                if self.plain == PlainDecode::Candle && proposer == ProposerKind::PromptLookup {
                    // Variable-width `prompt_lookup` on Candle pays CUDA graph warm-up/capture for
                    // each new verify shape; grow conservatively by +1 per saturated window.
                    1
                } else {
                    (depth / 2).clamp(1, 2)
                };
            let next_depth = (depth + step).min(max_depth);
            if next_depth > depth {
                if let Some(curr_ns) = window_ns_per_tok {
                    self.prev_depth_baseline = Some((proposer, depth, curr_ns));
                }
                self.active_depth = next_depth;
                self.reset_depth_steps();
                self.depth_changes += 1;
                self.cooldown_remaining = ADAPTIVE_COOLDOWN_VERIFIES;
                self.incumbent_accept_ratio = None;
                let reason = format!(
                    "window {} acceptance {:.0}% (fill {:.0}%, saturation {:.0}%, mal {:.2}/{}) >= {:.0}%; grew depth {} -> {} (cap {})",
                    decision.window,
                    acceptance_ratio * 100.0,
                    depth_fill_ratio * 100.0,
                    depth_saturation * 100.0,
                    mal,
                    depth,
                    ADAPTIVE_GROW_ACCEPTANCE_RATIO * 100.0,
                    depth,
                    next_depth,
                    max_depth
                );
                self.events.push(AdaptiveSpeculativeEvent {
                    token_offset: generated_tokens,
                    verify_step: self.total_verifies,
                    kind: AdaptiveEventKind::DepthIncreased,
                    from_proposer: proposer,
                    from_depth: depth,
                    to_proposer: proposer,
                    to_depth: next_depth,
                    reason,
                });
                return Some(AdaptiveAction::ResizeDepth {
                    from: depth,
                    to: next_depth,
                });
            }
        }

        // 3. Shrink depth when most drafts are wasted and the steps it ran say a shallower one is
        //    faster.
        if window_accepted > 0 && acceptance_ratio < ADAPTIVE_SHRINK_ACCEPTANCE_RATIO {
            return self.try_shallower(None, generated_tokens);
        }

        None
    }
}

/// Plain tokens before the next try, after one that lost `lost` plain steps.
fn attempt_wait(lost: f64) -> u32 {
    let (least, most) = ATTEMPT_WAIT_TOKENS;
    (lost / ATTEMPT_LOSS_SHARE).clamp(least, most) as u32
}

fn is_gpu_proposer(kind: ProposerKind) -> bool {
    matches!(
        kind,
        ProposerKind::Mtp | ProposerKind::BlockDraft | ProposerKind::DraftModel
    )
}

fn describe_loss(decision: &MonitorDecision, clear_loss: bool) -> String {
    let tag = if clear_loss {
        "clear loss"
    } else {
        "window loss"
    };
    match decision.gain() {
        Some(gain) => format!(
            "{tag} on window {} (basis={}, gain={gain:.2}x, mal={:.2})",
            decision.window,
            decision.basis.label(),
            decision.mean_accepted_length()
        ),
        None => format!(
            "{tag} on window {} (basis={}, mal={:.2})",
            decision.window,
            decision.basis.label(),
            decision.mean_accepted_length()
        ),
    }
}

#[cfg(test)]
mod simulation_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MtpCapabilities, ProposerCapabilities, Speculative, SpeculativeProposer,
        TextLlmCapabilities,
    };

    fn caps_all() -> TextLlmCapabilities {
        TextLlmCapabilities {
            mtp: Some(MtpCapabilities {
                max_draft_tokens: 5,
                recommended_draft_tokens: 3,
            }),
            speculative: vec![
                ProposerCapabilities {
                    proposer: SpeculativeProposer::BlockDraft,
                    max_depth: 8,
                    recommended_depth: 4,
                },
                ProposerCapabilities {
                    proposer: SpeculativeProposer::DraftModel,
                    max_depth: 6,
                    recommended_depth: 4,
                },
                ProposerCapabilities {
                    proposer: SpeculativeProposer::PromptLookup,
                    max_depth: 7,
                    recommended_depth: 4,
                },
            ],
            ..Default::default()
        }
    }

    fn step_cost(prop: u64, ver: u64, rb: u64, sync: u64, host_syncs: u64) -> StepCost {
        StepCost {
            proposal_ns: prop,
            verify_ns: ver,
            rollback_ns: rb,
            sync_ns: sync,
            switch_overhead_ns: 0,
            total_ns: prop + ver + rb + sync,
            host_syncs,
        }
    }

    fn run_plain_probe(ctrl: &mut AdaptiveSpeculativeController, plain_ns: u64, tokens: &mut u64) {
        while ctrl.probing_plain() {
            let plan = ctrl.next_step();
            assert!(plan.probing_plain);
            assert_eq!(plan.proposer, ProposerKind::None);
            assert_eq!(plan.depth, 0);
            *tokens += 1;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 0,
                committed: 1,
                generated_tokens: *tokens,
                cost: step_cost(0, plain_ns * 9 / 10, 0, plain_ns / 10, 1),
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
    }

    #[test]
    fn resolve_auto_candidates_evaluates_all_five_paths_and_respects_context_and_preference() {
        let caps = caps_all();

        // Preferred BlockDraft: BlockDraft > Mtp > DraftModel > PromptLookup > None
        let preferred = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: true,
                draft_context: 1024,
                prompt_tokens: 100,
                max_new_tokens: 128,
                ..Default::default()
            },
        );
        assert_eq!(
            preferred.kinds(),
            vec![
                ProposerKind::BlockDraft,
                ProposerKind::Mtp,
                ProposerKind::DraftModel,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ]
        );
        assert!(preferred.fallbacks.is_empty());

        // Non-preferred BlockDraft: Mtp > BlockDraft > DraftModel > PromptLookup > None
        let unpreferred = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: false,
                draft_context: 1024,
                prompt_tokens: 100,
                max_new_tokens: 128,
                ..Default::default()
            },
        );
        assert_eq!(
            unpreferred.kinds(),
            vec![
                ProposerKind::Mtp,
                ProposerKind::BlockDraft,
                ProposerKind::DraftModel,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ]
        );

        // Out-of-context DraftModel is excluded with diagnostic fallback.
        let tight = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: false,
                draft_context: 120,
                prompt_tokens: 100,
                max_new_tokens: 32,
                ..Default::default()
            },
        );
        assert!(!tight.kinds().contains(&ProposerKind::DraftModel));
        assert!(
            tight
                .fallbacks
                .iter()
                .any(|f| f.contains("draft_model") && f.contains("context window 120")),
            "{:?}",
            tight.fallbacks
        );

        // Tight-but-fitting DraftModel clamps its max_depth to remaining room.
        let room_3 = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: false,
                draft_context: 134, // 100 + 30 + 1 + 3 = 134
                prompt_tokens: 100,
                max_new_tokens: 30,
                ..Default::default()
            },
        );
        let dm = room_3.candidate(ProposerKind::DraftModel).unwrap();
        assert_eq!(dm.max_depth, 3);
        assert_eq!(dm.recommended_depth, 3);

        // Withheld BlockDraft and DraftModel leave Mtp, PromptLookup, None + fallbacks.
        let withheld = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: true,
                block_draft_withheld: true,
                draft_model_withheld: true,
                ..Default::default()
            },
        );
        assert_eq!(
            withheld.kinds(),
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ]
        );
        assert_eq!(withheld.fallbacks.len(), 2);

        // No advertised proposers stays plain with reason.
        let empty = resolve_auto_candidates(&TextLlmCapabilities::default(), Default::default());
        assert_eq!(empty.kinds(), vec![ProposerKind::None]);
        assert_eq!(empty.fallbacks.len(), 1);
    }

    #[test]
    fn depth_grows_on_high_acceptance_and_reverts_with_cap_if_cost_regresses() {
        let plan = AutoSpeculativePlan::single(ProposerKind::Mtp, 3, 6);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![ProposerKind::Mtp, ProposerKind::None],
            PlainDecode::Candle,
            true,
            6,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut tokens = 1u64;
        // Plain baseline: 10ms per token.
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        // Window 1 at depth 3: 3/3 accepted every step, total cost 14ms -> 3.5ms/tok (gain 2.86x).
        let mut grew = false;
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            let p = ctrl.next_step();
            assert_eq!((p.proposer, p.depth), (ProposerKind::Mtp, 3));
            tokens += 4;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 3,
                drafts: 3,
                committed: 4,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 8_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 0,
            });
            if let AdaptiveAction::ResizeDepth { from, to } = action {
                assert_eq!((from, to), (3, 4));
                grew = true;
            }
        }
        assert!(grew, "expected depth growth 3 -> 4");

        // Window 2 at depth 4: expensive (28ms per step, 4 tokens -> 7ms/tok, still beats plain
        // 10ms/tok so passing, but worse than depth 3's 3.5ms/tok!). Should revert to 3 and cap.
        let mut reverted = false;
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            let p = ctrl.next_step();
            assert_eq!(p.depth, 4);
            tokens += 4;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 3,
                drafts: 4,
                committed: 4,
                generated_tokens: tokens,
                cost: step_cost(10_000_000, 15_000_000, 1_000_000, 2_000_000, 1),
                lookup_peek_len: 0,
            });
            if let AdaptiveAction::ResizeDepth { from, to } = action {
                assert_eq!((from, to), (4, 3));
                reverted = true;
            }
        }
        assert!(reverted, "expected revert 4 -> 3 after higher ms/tok");

        // Window 3 at depth 3: even with 100% acceptance, depth must NOT oscillate back to 4!
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            let p = ctrl.next_step();
            assert_eq!(p.depth, 3);
            tokens += 4;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 3,
                drafts: 3,
                committed: 4,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 8_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 0,
            });
            assert_eq!(
                action,
                AdaptiveAction::Continue,
                "must not oscillate back up"
            );
        }

        let report = ctrl.report();
        assert!(report.adaptive);
        assert_eq!(report.initial_depth, 3);
        assert_eq!(report.final_depth, 3);
        assert_eq!(report.depth_changes, 2);
        let cost = report.cost.expect("timed cost summary");
        assert!(
            cost.proposal_ns > 0 && cost.verify_ns > 0 && cost.rollback_ns > 0 && cost.sync_ns > 0
        );
        assert!(cost.ms_per_committed_token().unwrap() > 0.0);
    }

    #[test]
    fn mid_request_probe_switches_to_prompt_lookup_and_back_to_gpu_without_oscillation() {
        let caps = caps_all();
        let plan = resolve_auto_candidates(
            &caps,
            AutoCandidateContext {
                auto_prefers_block_draft: false,
                ..Default::default()
            },
        );
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            7,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        // Establish lagging MTP baseline (avg 1.5/3 = 50% acceptance, ~6ms/tok: 15ms for 2.5
        // tokens), then trigger repeated context.
        let mut probe_started = false;
        for step in 0..ACCEPTANCE_PROBE_VERIFIES + 4 {
            let p = ctrl.next_step();
            if p.proposer == ProposerKind::PromptLookup {
                probe_started = true;
                break;
            }
            let accepted = if step % 2 == 0 { 1 } else { 2 };
            let committed = 1 + accepted;
            tokens += committed as u64;
            let peek = if step >= ACCEPTANCE_PROBE_VERIFIES {
                4
            } else {
                0
            };
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted,
                drafts: 3,
                committed,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 9_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: peek,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    to: ProposerKind::PromptLookup,
                    ..
                }
            ) {
                probe_started = true;
                break;
            }
        }
        assert!(probe_started, "expected bounded probe of prompt_lookup");

        // During bounded probe, PromptLookup accepts 4 drafts at 12ms total (2.4ms/tok << 6ms/tok).
        for _ in 0..ADAPTIVE_PROBE_STEPS {
            let p = ctrl.next_step();
            assert_eq!(p.proposer, ProposerKind::PromptLookup);
            tokens += 5;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 4,
                drafts: 4,
                committed: 5,
                generated_tokens: tokens,
                cost: step_cost(10_000, 10_500_000, 200_000, 1_290_000, 1),
                lookup_peek_len: 4,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
        assert_eq!(ctrl.next_step().proposer, ProposerKind::PromptLookup);
        assert_eq!(ctrl.report().proposer_switches, 1);

        // Now cooldown passes, then repeated context ends -> PromptLookup dries up -> probes back to MTP!
        for _ in 0..ADAPTIVE_COOLDOWN_VERIFIES {
            tokens += 5;
            let _ = ctrl.observe_step(AdaptiveStepInput {
                accepted: 4,
                drafts: 4,
                committed: 5,
                generated_tokens: tokens,
                cost: step_cost(10_000, 10_500_000, 200_000, 1_290_000, 1),
                lookup_peek_len: 4,
            });
        }
        let mut back_to_mtp_probe = false;
        for _ in 0..ADAPTIVE_LOOKUP_DRY_STEPS {
            tokens += 1;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 0,
                committed: 1,
                generated_tokens: tokens,
                cost: step_cost(10_000, 9_000_000, 0, 990_000, 1),
                lookup_peek_len: 0,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    from: ProposerKind::PromptLookup,
                    to: ProposerKind::Mtp,
                    ..
                }
            ) {
                back_to_mtp_probe = true;
            }
        }
        assert!(
            back_to_mtp_probe,
            "expected probe back to MTP when lookup dried up"
        );
        assert_eq!(ctrl.next_step().proposer, ProposerKind::Mtp);

        // MTP probe succeeds (2 accepted, 18ms -> 6ms/tok vs dry lookup's 10ms/tok? Actually
        // incumbent_ns_per_token was last measured window; verify clean probe completion).
        for _ in 0..ADAPTIVE_PROBE_STEPS {
            tokens += 3;
            let _ = ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: tokens,
                cost: step_cost(500_000, 4_000_000, 200_000, 300_000, 1),
                lookup_peek_len: 0,
            });
        }
        assert_eq!(ctrl.next_step().proposer, ProposerKind::Mtp);
        let report = ctrl.report();
        assert_eq!(report.initial_proposer, ProposerKind::Mtp);
        assert_eq!(report.final_proposer, ProposerKind::Mtp);
        assert!(report.proposer_switches <= ADAPTIVE_MAX_SWITCHES);
        assert!(report
            .events
            .iter()
            .any(|e| e.kind == AdaptiveEventKind::ProposerSwitched
                && e.to_proposer == ProposerKind::PromptLookup));
    }

    #[test]
    fn failed_probe_rules_out_alternate_and_prevents_oscillation() {
        let caps = caps_all();
        let plan = resolve_auto_candidates(&caps, Default::default());
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            7,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        // 4 steps with a lagging MTP incumbent (1/3 = 33% < 55%) and lookup_peek_len >= 3
        // trigger a bounded probe of PromptLookup.
        let mut started = false;
        for _ in 0..6 {
            tokens += 2;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 1,
                drafts: 3,
                committed: 2,
                generated_tokens: tokens,
                cost: step_cost(3_000_000, 8_000_000, 500_000, 500_000, 1),
                lookup_peek_len: 3,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    to: ProposerKind::PromptLookup,
                    ..
                }
            ) {
                started = true;
                break;
            }
        }
        assert!(started);

        // Probe accepts 0 drafts for 3 steps -> fast abort, revert to MTP, rule out PromptLookup!
        let mut reverted = false;
        for _ in 0..3 {
            tokens += 1;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 3,
                committed: 1,
                generated_tokens: tokens,
                cost: step_cost(10_000, 12_000_000, 200_000, 500_000, 1),
                lookup_peek_len: 3,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    from: ProposerKind::PromptLookup,
                    to: ProposerKind::Mtp,
                    ..
                }
            ) {
                reverted = true;
            }
        }
        assert!(reverted);
        assert!(!ctrl.can_switch_to(ProposerKind::PromptLookup));

        // Even with endless lookup_peek_len >= 2 after cooldown, PromptLookup is NEVER probed again!
        for _ in 0..32 {
            tokens += 3;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: tokens,
                cost: step_cost(3_000_000, 8_000_000, 500_000, 500_000, 1),
                lookup_peek_len: 4,
            });
            assert!(!matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    to: ProposerKind::PromptLookup,
                    ..
                }
            ));
        }
        let report = ctrl.report();
        assert_eq!(report.proposer_switches, 0);
        assert!(report
            .events
            .iter()
            .any(|e| e.kind == AdaptiveEventKind::ProbeReverted));
    }

    #[test]
    fn explicit_modes_remain_strictly_authoritative_and_never_adapt() {
        let off = AdaptiveSpeculativeController::for_request(
            Speculative::Off,
            AutoSpeculativePlan::default(),
            vec![ProposerKind::None],
            PlainDecode::MlxPipelined,
            true,
            0,
            ProposerKind::None,
            0,
            None,
        );
        assert!(!off.is_adaptive());
        assert_eq!(off.next_step().proposer, ProposerKind::None);
        assert_eq!(off.next_step().depth, 0);
        assert_eq!(
            off.report().plain_reason.as_deref(),
            Some("speculative: off")
        );

        let mut explicit = AdaptiveSpeculativeController::for_request(
            Speculative::proposer(SpeculativeProposer::PromptLookup, 4),
            AutoSpeculativePlan::single(ProposerKind::PromptLookup, 4, 7),
            vec![ProposerKind::PromptLookup],
            PlainDecode::MlxPipelined,
            true,
            7,
            ProposerKind::PromptLookup,
            4,
            None,
        );
        assert!(!explicit.is_adaptive());
        assert!(!explicit.probing_plain());
        for i in 1..=40u64 {
            let p = explicit.next_step();
            assert_eq!((p.proposer, p.depth), (ProposerKind::PromptLookup, 4));
            let action = explicit.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 4,
                committed: 1,
                generated_tokens: i,
                cost: step_cost(10_000, 50_000_000, 1_000_000, 1_000_000, 1),
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
        let report = explicit.report();
        assert!(!report.adaptive);
        assert_eq!(report.initial_proposer, ProposerKind::PromptLookup);
        assert_eq!(report.final_proposer, ProposerKind::PromptLookup);
        assert_eq!(report.initial_depth, 4);
        assert_eq!(report.final_depth, 4);
        assert_eq!(report.depth_changes, 0);
        assert_eq!(report.proposer_switches, 0);
        assert_eq!(explicit.last_monitor_decision(), None);
    }

    #[test]
    fn mlx_pipelined_guard_demotes_on_static_loss_even_when_unpipelined_probe_looks_fast() {
        let plan = AutoSpeculativePlan::single(ProposerKind::PromptLookup, 4, 7);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![ProposerKind::PromptLookup, ProposerKind::None],
            PlainDecode::MlxPipelined,
            true,
            7,
            ProposerKind::PromptLookup,
            4,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        // 0 accepted drafts, same 10ms cost as unpipelined plain probe -> measured gain = 1.0
        // (passes measured check), but MLX pipelined static floor (0.4) MUST demote!
        let mut demoted = false;
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            tokens += 1;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 4,
                committed: 1,
                generated_tokens: tokens,
                cost: step_cost(10_000, 9_500_000, 200_000, 290_000, 1),
                lookup_peek_len: 0,
            });
            if action == AdaptiveAction::DemoteToPlain {
                demoted = true;
            }
        }
        assert!(demoted, "MlxPipelined must demote on static loss");
        assert!(ctrl.paused_at().is_some());
        assert_eq!(
            ctrl.last_monitor_decision().map(|d| (d.demoted, d.basis)),
            Some((true, DemotionBasis::Static))
        );
    }

    #[test]
    fn adaptive_report_roundtrips_json_cleanly() {
        let mut summary = AdaptiveCostSummary::default();
        summary.record(step_cost(1_000_000, 5_000_000, 250_000, 750_000, 2), 4);
        let report = AdaptiveSpeculativeReport {
            adaptive: true,
            candidates: vec![
                ProposerKind::BlockDraft,
                ProposerKind::Mtp,
                ProposerKind::DraftModel,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            initial_proposer: ProposerKind::BlockDraft,
            initial_depth: 4,
            final_proposer: ProposerKind::PromptLookup,
            final_depth: 6,
            depth_changes: 1,
            proposer_switches: 1,
            events: vec![AdaptiveSpeculativeEvent {
                token_offset: 32,
                verify_step: 10,
                kind: AdaptiveEventKind::ProposerSwitched,
                from_proposer: ProposerKind::BlockDraft,
                from_depth: 4,
                to_proposer: ProposerKind::PromptLookup,
                to_depth: 4,
                reason: "lookup faster".into(),
            }],
            plain_reason: None,
            cost: Some(summary),
            lookup_cascade_steps: 4,
            lookup_cascade_accepted: 18,
        };
        let json = serde_json::to_string(&report).expect("serialize");
        let parsed: AdaptiveSpeculativeReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, report);
    }

    #[test]
    fn marginal_loss_shrinks_depth_before_demoting_and_auto_stayed_plain_records_reason() {
        // Marginal loss with partial acceptance (1/4 accepted at 2.1x plain cost -> gain 0.95 ->
        // wait: 2 tokens / 22ms vs 10ms plain -> gain 0.909, between CLEAR_LOSS_GAIN=0.8 and 0.95):
        // shrinks depth first instead of immediately demoting.
        let plan = AutoSpeculativePlan::single(ProposerKind::Mtp, 4, 4);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![ProposerKind::Mtp, ProposerKind::None],
            PlainDecode::Candle,
            true,
            4,
            ProposerKind::Mtp,
            4,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        let mut shrunk = None;
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            tokens += 2;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 1,
                drafts: 4,
                committed: 2,
                generated_tokens: tokens,
                cost: step_cost(6_000_000, 14_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 0,
            });
            if let AdaptiveAction::ResizeDepth { from, to } = action {
                shrunk = Some((from, to));
            }
        }
        assert_eq!(shrunk, Some((4, 1)));
        assert!(ctrl.paused_at().is_none());
        assert_eq!(ctrl.last_monitor_decision().map(|d| d.demoted), Some(false));

        // Auto with no eligible proposers stays plain with StayedPlain event + plain_reason.
        let empty = resolve_auto_candidates(&TextLlmCapabilities::default(), Default::default());
        let plain_ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            empty,
            vec![ProposerKind::None],
            PlainDecode::MlxPipelined,
            true,
            0,
            ProposerKind::None,
            0,
            None,
        );
        let report = plain_ctrl.report();
        assert!(report.adaptive);
        assert_eq!(report.initial_proposer, ProposerKind::None);
        assert_eq!(report.final_proposer, ProposerKind::None);
        assert!(report.plain_reason.is_some());
        assert_eq!(report.events.len(), 1);
        assert_eq!(report.events[0].kind, AdaptiveEventKind::StayedPlain);
    }

    /// One MTP request of plain steps at 10 ms, drafting at most three, and its step at each depth.
    struct Depths {
        ctrl: AdaptiveSpeculativeController,
        tokens: u64,
        steps: usize,
    }

    impl Depths {
        fn new() -> Self {
            Self::on(PlainDecode::Candle)
        }

        fn on(plain: PlainDecode) -> Self {
            Self::with(plain, &[ProposerKind::Mtp])
        }

        /// `proposers` at three drafts, the first one active.
        fn with(plain: PlainDecode, proposers: &[ProposerKind]) -> Self {
            let mut run = Self::starting(plain, proposers, 0);
            run_plain_probe(&mut run.ctrl, 10_000_000, &mut run.tokens);
            run
        }

        /// The same at the first token, the first `wait` of them plain.
        fn starting(plain: PlainDecode, proposers: &[ProposerKind], wait: u32) -> Self {
            let candidate = |&proposer| AutoCandidate {
                proposer,
                recommended_depth: 3,
                max_depth: 3,
            };
            let ctrl = AdaptiveSpeculativeController::for_request(
                Speculative::Auto,
                AutoSpeculativePlan {
                    candidates: proposers
                        .iter()
                        .map(candidate)
                        .chain([AutoCandidate::plain()])
                        .collect(),
                    fallbacks: Vec::new(),
                },
                [proposers, &[ProposerKind::None]].concat(),
                plain,
                true,
                3,
                proposers[0],
                3,
                None,
            );
            Self {
                ctrl: ctrl.starting_plain(wait),
                tokens: 1,
                steps: 0,
            }
        }

        /// A step that would accept the next of `accepts` of three drafts, and costs `ms` by depth.
        fn step(&mut self, accepts: &[u32], ms: [u64; 4]) -> AdaptiveAction {
            let depth = self.ctrl.next_step().depth;
            let accepted = accepts[self.steps % accepts.len()].min(depth) as usize;
            self.steps += 1;
            self.tokens += accepted as u64 + 1;
            self.ctrl.observe_step(AdaptiveStepInput {
                accepted,
                drafts: depth as usize,
                committed: accepted + 1,
                generated_tokens: self.tokens,
                cost: StepCost::from_total(ms[depth as usize] * 1_000_000),
                lookup_peek_len: 0,
            })
        }

        /// One plain token of a pause, or one step of a try.
        fn advance(&mut self, accepts: u32, ms: [u64; 4]) -> AdaptiveAction {
            let paused = self.ctrl.next_step().paused;
            let action = self.step(&[accepts], ms);
            match paused {
                true => self.ctrl.observe_wait(self.tokens),
                false => action,
            }
        }

        /// Such steps until the controller changes something, or 200 of them.
        fn until_change(&mut self, accepts: &[u32], ms: [u64; 4]) -> (u32, AdaptiveAction) {
            for n in 1..200 {
                let action = self.step(accepts, ms);
                if action != AdaptiveAction::Continue {
                    return (n, action);
                }
            }
            (200, self.step(accepts, ms))
        }
    }

    fn resize(from: u32, to: u32) -> AdaptiveAction {
        AdaptiveAction::ResizeDepth { from, to }
    }

    /// A depth that gains 1.17x at a third of its drafts is kept where the shallower one it tries
    /// costs as much, or too little less to be sure of, and not tried again (SW-7386).
    #[test]
    fn a_shallower_depth_that_measures_no_faster_is_left_again() {
        for costs in [[10, 17, 17, 17], [10, 16, 16, 17]] {
            let mut run = Depths::new();
            assert_eq!(run.until_change(&[0, 2], costs).1, resize(3, 2));
            assert_eq!(
                run.until_change(&[0, 2], costs),
                (ADAPTIVE_PROBE_STEPS, resize(2, 3))
            );
            assert_eq!(
                run.until_change(&[0, 2], costs),
                (200, AdaptiveAction::Continue)
            );
            assert_eq!(run.ctrl.report().depth_changes, 2);
        }
    }

    /// MLX's pipelined loop is faster than the plain steps a request times: a shallower depth that
    /// beats those, and not the recorded break-even, is not tried there.
    #[test]
    fn a_shallower_depth_must_beat_the_pipelined_loop_too() {
        let (one_in_six, costs) = ([0, 0, 0, 0, 0, 1], [10, 11, 12, 13]);
        for (plain, action) in [
            (PlainDecode::MlxUnpipelined, resize(3, 1)),
            (PlainDecode::MlxPipelined, AdaptiveAction::DemoteToPlain),
        ] {
            let mut run = Depths::on(plain);
            assert_eq!(run.until_change(&one_in_six, costs).1, action, "{plain:?}");
        }
    }

    /// A paused head is tried again after a while: one that is right never again costs a few steps
    /// and one entry in the report, however often, and one that is right again drafts on.
    #[test]
    fn a_paused_head_is_tried_again_until_it_gains() {
        let mut run = Depths::new();
        let costs = [10, 13, 15, 17];
        assert_eq!(
            run.until_change(&[0], costs).1,
            AdaptiveAction::DemoteToPlain
        );
        let paused_at = run.ctrl.paused_at();
        assert_eq!(paused_at, Some(run.tokens));
        let (mut waits, mut tries) = (Vec::new(), 0);
        while tries < 4 {
            let mut wait = 0;
            while run.advance(0, costs) == AdaptiveAction::Continue {
                wait += 1;
                assert!(wait < 1000, "no try");
            }
            waits.push(wait + 1);
            assert!(!run.ctrl.next_step().paused);
            assert_eq!(run.ctrl.paused_at(), paused_at, "a try does not end it");
            assert_eq!(run.advance(0, costs), AdaptiveAction::Continue);
            assert!(matches!(
                run.advance(0, costs),
                AdaptiveAction::SwitchProposer {
                    to: ProposerKind::None,
                    ..
                }
            ));
            tries += 1;
        }
        // Two steps of 17 ms for two tokens of 10: 1.4 plain steps, 3 % of which is 46 tokens.
        assert_eq!(waits, [FIRST_ATTEMPT_WAIT_TOKENS, 46, 46, 46]);
        let report = run.ctrl.report();
        assert_eq!(report.final_proposer, ProposerKind::None);
        assert!(report.plain_reason.unwrap().starts_with("paused `mtp`"));
        let kinds: Vec<_> = report.events.iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds[kinds.len() - 2..],
            [
                AdaptiveEventKind::FallbackToPlain,
                AdaptiveEventKind::ProbeReverted
            ]
        );
        assert!(report.events.last().unwrap().reason.contains("4 tries"));

        for _ in 0..46 + ATTEMPT_STEPS {
            assert_eq!(run.ctrl.paused_at(), paused_at);
            run.advance(3, costs);
        }
        let report = run.ctrl.report();
        assert_eq!(report.final_proposer, ProposerKind::Mtp);
        assert_eq!((report.final_depth, report.plain_reason), (3, None));
        let resumed = report.events.last().unwrap();
        assert_eq!(resumed.kind, AdaptiveEventKind::ProposerSwitched);
        assert_eq!(resumed.from_proposer, ProposerKind::None);
        assert!(resumed.reason.ends_with("drafting resumed"));
        assert!(!run.ctrl.last_monitor_decision().unwrap().demoted);
        assert_eq!(
            run.until_change(&[3], costs),
            (200, AdaptiveAction::Continue)
        );
    }

    /// A shape's graph may be recorded long after its first steps: the engine says which steps did
    /// that, and a window is judged by the others.
    #[test]
    fn a_step_that_did_one_time_work_is_not_timed() {
        // 1.75 tokens in 14 ms beat plain steps of 10 ms. Three steps of 50 ms in a window of sixteen
        // are too many and too short to be taken for stalls.
        let (accepts, usual, recording) = ([3, 0, 0, 0], [10, 11, 13, 14], [50; 4]);
        for (marked, steps, ms, gains) in [(true, 13, 13 * 14, true), (false, 16, 332, false)] {
            let mut run = Depths::new();
            for step in 0..48 {
                let late = (32..35).contains(&step);
                if late && marked {
                    run.ctrl.note_step_untimed();
                }
                run.step(&accepts, if late { recording } else { usual });
            }
            let judged = run.ctrl.last_monitor_decision().unwrap();
            assert_eq!((judged.window, judged.timed_steps), (3, steps));
            assert_eq!(judged.timed_ns, ms * 1_000_000);
            assert_eq!(judged.gain().unwrap() > 1.0, gains, "{judged:?}");
        }
    }

    /// A request that starts plain drafts after its first tokens, where a try of its head gains. It
    /// has lost nothing before, and says so.
    #[test]
    fn a_request_can_start_plain() {
        let costs = [10, 13, 15, 17];
        for (accepts, proposer) in [(3, ProposerKind::Mtp), (0, ProposerKind::None)] {
            let mut run = Depths::starting(PlainDecode::Candle, &[ProposerKind::Mtp], 100);
            for _ in 0..100 {
                assert!(run.ctrl.next_step().paused && !run.ctrl.probing_plain());
                run.advance(accepts, costs);
                assert_eq!(run.ctrl.paused_at(), None);
            }
            let plan = run.ctrl.next_step();
            assert_eq!((plan.proposer, plan.depth), (ProposerKind::Mtp, 3));
            for _ in 0..ATTEMPT_STEPS {
                run.advance(accepts, costs);
            }
            let report = run.ctrl.report();
            assert_eq!(report.initial_proposer, ProposerKind::Mtp);
            assert_eq!(report.final_proposer, proposer);
            assert_eq!(
                report.plain_reason.is_none(),
                proposer == ProposerKind::Mtp,
                "{report:?}"
            );
            assert_eq!(report.events[1].kind, AdaptiveEventKind::FallbackToPlain);
            assert_eq!(report.events[1].token_offset, 0);
            // A try that fails is why it stays plain; its head never ran, so it was not paused.
            if let Some(why) = report.plain_reason {
                assert_eq!(why, report.events.last().unwrap().reason);
                assert!(why.contains("did not gain in 1 tries"), "{why}");
            }
            assert_eq!(run.ctrl.paused_at(), None);
        }

        // Lookup starts where it would have gained, long before the head is tried.
        let (mtp, lookup) = (ProposerKind::Mtp, ProposerKind::PromptLookup);
        let mut run = Depths::starting(PlainDecode::Candle, &[mtp, lookup], 100);
        let mut history = vec![0];
        while run.ctrl.next_step().paused {
            run.step(&[0], costs);
            history.push(run.tokens as i32 % 8);
            run.ctrl.observe_plain(&history, run.tokens);
        }
        assert_eq!(run.ctrl.next_step().proposer, lookup);
        assert!(run.tokens < 50, "{}", run.tokens);

        // A proposer the request named itself is not held back.
        let named = AdaptiveSpeculativeController::for_request(
            Speculative::Proposer {
                proposer: SpeculativeProposer::Mtp,
                depth: 3,
            },
            AutoSpeculativePlan::single(mtp, 3, 3),
            vec![mtp],
            PlainDecode::Candle,
            true,
            3,
            mtp,
            3,
            None,
        );
        assert_eq!(named.starting_plain(100).next_step().proposer, mtp);
    }

    /// Paused prompt lookup drafts again where what it would have proposed comes true, without
    /// drafting to find out, and not before.
    #[test]
    fn paused_lookup_drafts_again_where_the_text_repeats() {
        for timed in [true, false] {
            let mut ctrl = AdaptiveSpeculativeController::for_request(
                Speculative::Auto,
                AutoSpeculativePlan {
                    candidates: vec![
                        AutoCandidate {
                            proposer: ProposerKind::PromptLookup,
                            recommended_depth: 4,
                            max_depth: 4,
                        },
                        AutoCandidate::plain(),
                    ],
                    fallbacks: Vec::new(),
                },
                vec![ProposerKind::PromptLookup, ProposerKind::None],
                PlainDecode::Candle,
                timed,
                4,
                ProposerKind::PromptLookup,
                4,
                None,
            );
            let mut history = vec![0, 1];
            let mut tokens = 1;
            while ctrl.paused_at().is_none() {
                let depth = ctrl.next_step().depth;
                tokens += 1;
                ctrl.observe_step(AdaptiveStepInput {
                    committed: 1,
                    drafts: depth as usize,
                    generated_tokens: tokens,
                    cost: StepCost::from_total(10_000_000 + 1_000_000 * u64::from(depth)),
                    ..Default::default()
                });
            }
            // Text without a repeat, then the same eight tokens over and over.
            let new = 100..300;
            let repeated = (0..).map(|i| 1000 + i % 8);
            for (at, token) in new.clone().chain(repeated).enumerate() {
                tokens += 1;
                history.push(token);
                match ctrl.observe_plain(&history, tokens) {
                    AdaptiveAction::Continue => assert!(at < new.len() + 60, "{:?}", ctrl.report()),
                    action => {
                        let to = ProposerKind::PromptLookup;
                        assert_eq!(
                            action,
                            AdaptiveAction::SwitchProposer {
                                from: ProposerKind::None,
                                to,
                                depth: 4
                            }
                        );
                        // The eight tokens once, then two whole steps of five.
                        assert!(at >= new.len() + 8 + 2 * 5, "{at}");
                        break;
                    }
                }
            }
            let plan = ctrl.next_step();
            assert_eq!(
                (plan.proposer, plan.paused),
                (ProposerKind::PromptLookup, false)
            );
            assert_eq!(ctrl.paused_at(), None);
        }
    }

    /// A request with a head and prompt lookup, whose head lost: lookup is judged on the plain
    /// tokens alone, and once it drafts again the request may change as much as at its start.
    #[test]
    fn a_pause_ends_with_every_choice_open_again() {
        let (mtp, lookup) = (ProposerKind::Mtp, ProposerKind::PromptLookup);
        let costs = [10, 13, 14, 17];
        let mut run = Depths::with(PlainDecode::Candle, &[mtp, lookup]);
        assert_eq!(run.until_change(&[0, 2], costs).1, resize(3, 2));
        while run.until_change(&[0], costs).1 != AdaptiveAction::DemoteToPlain {}
        assert!(run.ctrl.depth_changes_left() < ADAPTIVE_MAX_DEPTH_CHANGES);

        // New text until a try has failed and a plain token followed it, then eight tokens over and
        // over until lookup drafts.
        let (mut history, mut new) = (vec![0], 100..);
        let mut advance = |run: &mut Depths, token| {
            let paused = run.ctrl.next_step().paused;
            let action = run.step(&[0], costs);
            history.push(token);
            match paused {
                true => run.ctrl.observe_plain(&history, run.tokens),
                false => action,
            }
        };
        for _ in 0..FIRST_ATTEMPT_WAIT_TOKENS as usize + ATTEMPT_DRY_STEPS + 1 {
            advance(&mut run, new.next().unwrap());
        }
        let pause = run.ctrl.pause.as_ref().unwrap();
        assert_eq!(pause.failed, 1);
        assert!(
            pause.guessed.iter().all(|s| s.tokens <= s.width),
            "the try's tokens are no step of lookup's: {:?}",
            pause.guessed
        );
        for i in 0.. {
            assert!(i < 40, "{:?}", run.ctrl.report());
            if advance(&mut run, i % 8) != AdaptiveAction::Continue {
                break;
            }
        }
        assert_eq!(run.ctrl.next_step().proposer, lookup);
        assert!(run.ctrl.can_switch_to(mtp), "{:?}", run.ctrl.ruled_out);
        assert_eq!(
            (run.ctrl.depth_changes_left(), run.ctrl.switches_left()),
            (ADAPTIVE_MAX_DEPTH_CHANGES, ADAPTIVE_MAX_SWITCHES)
        );
    }

    /// Where the plain loop is pipelined, what a paused proposer measures is not enough: it has to
    /// reach the break-even recorded against that loop too.
    #[test]
    fn a_paused_proposer_must_beat_the_pipelined_loop_too() {
        for (plain, resumes) in [
            (PlainDecode::MlxUnpipelined, true),
            (PlainDecode::MlxPipelined, false),
        ] {
            // One draft in three is right: 2 tokens for the time of 1.3.
            let costs = [10, 11, 12, 13];
            let mut run = Depths::on(plain);
            while run.until_change(&[0], costs).1 != AdaptiveAction::DemoteToPlain {}
            for _ in 0..FIRST_ATTEMPT_WAIT_TOKENS as usize + ATTEMPT_STEPS {
                run.advance(1, costs);
            }
            assert_eq!(run.ctrl.paused_at().is_none(), resumes, "mtp, {plain:?}");

            // One imagined step of three accepts a draft, a third of a draft per step.
            let costs = [10, 10, 10, 11];
            let mut run = Depths::with(plain, &[ProposerKind::PromptLookup]);
            while run.until_change(&[0], costs).1 != AdaptiveAction::DemoteToPlain {}
            let mut history: Vec<i32> = (0..50).flat_map(|i| [1000 + i, 2000 + i, -1]).collect();
            for i in 0..50 {
                for token in [1000 + i, 2000 + i, 3000 + i, 4000 + i] {
                    if run.ctrl.paused_at().is_some() {
                        run.step(&[0], costs);
                        history.push(token);
                        run.ctrl.observe_plain(&history, run.tokens);
                    }
                }
            }
            assert_eq!(run.ctrl.paused_at().is_none(), resumes, "lookup, {plain:?}");
        }
    }

    /// Drafting does not stop at a depth it was reduced to: the depth that gained is tried again
    /// first, and only once it loses too the request runs plain.
    #[test]
    fn the_depth_that_gained_is_tried_again_before_drafting_stops() {
        let mut run = Depths::new();
        let costs = [10, 13, 14, 17];
        assert_eq!(run.until_change(&[0, 2], costs).1, resize(3, 2));
        assert_eq!(
            run.until_change(&[0, 2], costs),
            (200, AdaptiveAction::Continue)
        );
        assert_eq!(run.until_change(&[0], costs).1, resize(2, 3));
        assert!(run.ctrl.paused_at().is_none());
        assert_eq!(
            run.until_change(&[0], costs).1,
            AdaptiveAction::DemoteToPlain
        );
    }

    /// A window that loses no more than lumpy acceptance explains is weighed together with the
    /// ones before it; a head that stops accepting is not.
    #[test]
    fn one_unlucky_window_does_not_stop_a_proposer_that_gains() {
        let costs = [10, 13, 15, 17];
        let mut run = Depths::new();
        let lumpy = [3, 0, 3, 0, 0, 3, 0, 0];
        assert_eq!(
            run.until_change(&lumpy, costs),
            (200, AdaptiveAction::Continue)
        );
        while run.ctrl.window_verifies > 0 {
            run.step(&lumpy, costs);
        }
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            assert_eq!(run.step(&[0], costs), AdaptiveAction::Continue);
        }
        let window = run.ctrl.last_monitor_decision().unwrap();
        assert!(window.gain().unwrap() < CLEAR_LOSS_GAIN && !window.demoted);
        assert_eq!(
            run.until_change(&lumpy, costs),
            (200, AdaptiveAction::Continue)
        );
        while run.ctrl.window_verifies > 0 {
            run.step(&lumpy, costs);
        }
        // Two clear losses with a small one between them are not two in a row.
        let small = [3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0];
        for window in [&[0][..], &small, &[0]] {
            for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
                assert_eq!(run.step(window, costs), AdaptiveAction::Continue);
            }
            assert!(run.ctrl.last_monitor_decision().unwrap().gain().unwrap() < 1.0);
        }

        let mut run = Depths::new();
        assert_eq!(
            run.until_change(&[3, 2], costs),
            (200, AdaptiveAction::Continue)
        );
        while run.ctrl.window_verifies > 0 {
            run.step(&[3, 2], costs);
        }
        assert_eq!(
            run.until_change(&[0], costs),
            (ACCEPTANCE_PROBE_VERIFIES, AdaptiveAction::DemoteToPlain)
        );
    }

    #[test]
    fn saturated_gpu_proposer_does_not_probe_prompt_lookup_on_short_or_repeated_streaks() {
        let caps = caps_all();
        for plain in [PlainDecode::Candle, PlainDecode::MlxPipelined] {
            let plan = resolve_auto_candidates(&caps, Default::default());
            let mut ctrl = AdaptiveSpeculativeController::for_request(
                Speculative::Auto,
                plan,
                vec![
                    ProposerKind::Mtp,
                    ProposerKind::PromptLookup,
                    ProposerKind::None,
                ],
                plain,
                true,
                3,
                ProposerKind::Mtp,
                3,
                None,
            );
            let mut tokens = 1u64;
            run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

            // Saturated MTP@3 (3/3 accepted = 100%, 6.18ms/tok): neither short match=2 streaks
            // nor sustained match=4 streaks may interrupt it for a wasteful PromptLookup probe.
            for step in 0..32u32 {
                let p = ctrl.next_step();
                assert_eq!((p.proposer, p.depth), (ProposerKind::Mtp, 3));
                tokens += 4;
                let peek = if step < 16 { 2 } else { 4 };
                let action = ctrl.observe_step(AdaptiveStepInput {
                    accepted: 3,
                    drafts: 3,
                    committed: 4,
                    generated_tokens: tokens,
                    cost: step_cost(1_200_000, 22_000_000, 0, 1_520_000, 0),
                    lookup_peek_len: peek,
                });
                assert_eq!(
                    action,
                    AdaptiveAction::Continue,
                    "saturated MTP@3 on {plain:?} must not probe PromptLookup at step {step} (peek={peek})"
                );
            }
            let report = ctrl.report();
            assert_eq!(report.final_proposer, ProposerKind::Mtp);
            assert_eq!(report.proposer_switches, 0);
            assert!(
                !report
                    .events
                    .iter()
                    .any(|e| e.kind == AdaptiveEventKind::ProbeStarted),
                "unexpected ProbeStarted on saturated MTP@3 ({plain:?}): {:?}",
                report.events
            );
        }

        // On Candle (strict 0.55 ceiling), even 2/3 (67%) MTP must not trigger a variable-width
        // PromptLookup probe, whereas on MLX (0.70 ceiling) 2/3 DOES probe on match>=3 (not match=2).
        let plan = resolve_auto_candidates(&caps, Default::default());
        let mut candle_ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan.clone(),
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            4,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut candle_ctrl, 10_000_000, &mut tokens);
        for _ in 0..12 {
            tokens += 3;
            let action = candle_ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: tokens,
                cost: step_cost(2_000_000, 14_000_000, 200_000, 800_000, 1),
                lookup_peek_len: 4,
            });
            assert_eq!(
                action,
                AdaptiveAction::Continue,
                "Candle MTP@3 at 67% acceptance (>= 55%) must not probe PromptLookup"
            );
        }

        let mut mlx_ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::MlxPipelined,
            true,
            4,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut mlx_tokens = 1u64;
        run_plain_probe(&mut mlx_ctrl, 10_000_000, &mut mlx_tokens);
        // Short match=2 streak must not trigger even on MLX at 67%.
        for _ in 0..6 {
            mlx_tokens += 3;
            let action = mlx_ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: mlx_tokens,
                cost: step_cost(2_000_000, 14_000_000, 200_000, 800_000, 1),
                lookup_peek_len: 2,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
        // Challenging match=3 streak on MLX at 67% (< 70%) DOES trigger a probe.
        let mut mlx_probed = false;
        for _ in 0..ADAPTIVE_LOOKUP_TRIGGER_MATCHES {
            mlx_tokens += 3;
            let action = mlx_ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: mlx_tokens,
                cost: step_cost(2_000_000, 14_000_000, 200_000, 800_000, 1),
                lookup_peek_len: 3,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    to: ProposerKind::PromptLookup,
                    ..
                }
            ) {
                mlx_probed = true;
            }
        }
        assert!(
            mlx_probed,
            "MLX MTP@3 at 67% (< 70%) should probe on match=3 streak"
        );
    }

    #[test]
    fn lagging_gpu_proposer_probes_and_switches_to_prompt_lookup_and_back_when_dry() {
        let caps = caps_all();
        let plan = resolve_auto_candidates(&caps, Default::default());
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            Speculative::Auto,
            plan,
            vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            7,
            ProposerKind::Mtp,
            3,
            None,
        );
        let mut tokens = 1u64;
        run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

        // First 3 steps (< ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES = 4): even with low acceptance
        // and lookup_peek_len = 4, wait until at least 4 incumbent verifies are observed.
        for step in 0..(ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES - 1) {
            tokens += 2;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 1,
                drafts: 3,
                committed: 2,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 10_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 4,
            });
            assert_eq!(
                action,
                AdaptiveAction::Continue,
                "must wait for minimum incumbent verifies before probing (step {step})"
            );
        }

        // Step 4 with short peek=2 resets the streak and still does not probe.
        tokens += 2;
        assert_eq!(
            ctrl.observe_step(AdaptiveStepInput {
                accepted: 1,
                drafts: 3,
                committed: 2,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 10_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 2,
            }),
            AdaptiveAction::Continue
        );

        // Now 3 consecutive steps with peek=4 on a lagging incumbent (1/3 = 33% < 55%) start
        // a bounded PromptLookup probe.
        let mut probe_started = false;
        for _ in 0..ADAPTIVE_LOOKUP_TRIGGER_MATCHES {
            tokens += 2;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 1,
                drafts: 3,
                committed: 2,
                generated_tokens: tokens,
                cost: step_cost(4_000_000, 10_000_000, 500_000, 1_500_000, 1),
                lookup_peek_len: 4,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    from: ProposerKind::Mtp,
                    to: ProposerKind::PromptLookup,
                    ..
                }
            ) {
                probe_started = true;
            }
        }
        assert!(
            probe_started,
            "lagging MTP should trigger PromptLookup probe on peek=4 streak"
        );

        // PromptLookup wins the bounded probe (4/4 accepted at 12ms -> 2.4ms/tok vs 8ms/tok).
        for _ in 0..ADAPTIVE_PROBE_STEPS {
            tokens += 5;
            assert_eq!(
                ctrl.observe_step(AdaptiveStepInput {
                    accepted: 4,
                    drafts: 4,
                    committed: 5,
                    generated_tokens: tokens,
                    cost: step_cost(10_000, 10_500_000, 200_000, 1_290_000, 1),
                    lookup_peek_len: 4,
                }),
                AdaptiveAction::Continue
            );
        }
        assert_eq!(ctrl.next_step().proposer, ProposerKind::PromptLookup);

        // Burn cooldown, then PromptLookup goes dry -> probes and switches back to MTP.
        for _ in 0..ADAPTIVE_COOLDOWN_VERIFIES {
            tokens += 5;
            let _ = ctrl.observe_step(AdaptiveStepInput {
                accepted: 4,
                drafts: 4,
                committed: 5,
                generated_tokens: tokens,
                cost: step_cost(10_000, 10_500_000, 200_000, 1_290_000, 1),
                lookup_peek_len: 4,
            });
        }
        let mut switched_back = false;
        for _ in 0..ADAPTIVE_LOOKUP_DRY_STEPS {
            tokens += 1;
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 0,
                committed: 1,
                generated_tokens: tokens,
                cost: step_cost(10_000, 9_500_000, 0, 490_000, 1),
                lookup_peek_len: 0,
            });
            if matches!(
                action,
                AdaptiveAction::SwitchProposer {
                    from: ProposerKind::PromptLookup,
                    to: ProposerKind::Mtp,
                    ..
                }
            ) {
                switched_back = true;
            }
        }
        assert!(switched_back, "dry PromptLookup must probe back to MTP");
        for _ in 0..ADAPTIVE_PROBE_STEPS {
            tokens += 3;
            let _ = ctrl.observe_step(AdaptiveStepInput {
                accepted: 2,
                drafts: 3,
                committed: 3,
                generated_tokens: tokens,
                cost: step_cost(2_000_000, 10_000_000, 200_000, 800_000, 1),
                lookup_peek_len: 0,
            });
        }
        assert_eq!(ctrl.next_step().proposer, ProposerKind::Mtp);
        assert_eq!(ctrl.report().proposer_switches, 2);
    }

    #[test]
    fn prompt_lookup_depth_growth_requires_depth_saturation_not_just_proposed_ratio() {
        for (plain, expected_next_depth) in [
            (PlainDecode::Candle, 5u32),
            (PlainDecode::MlxPipelined, 6u32),
        ] {
            let plan = AutoSpeculativePlan::single(ProposerKind::PromptLookup, 4, 7);
            let mut ctrl = AdaptiveSpeculativeController::for_request(
                Speculative::Auto,
                plan,
                vec![ProposerKind::PromptLookup, ProposerKind::None],
                plain,
                true,
                7,
                ProposerKind::PromptLookup,
                4,
                None,
            );
            let mut tokens = 1u64;
            run_plain_probe(&mut ctrl, 10_000_000, &mut tokens);

            // Window 1: proposed = 2, accepted = 2 (100% of proposed, mean_accepted = 2.0/4 = 50%
            // depth saturation and 50% fill) -> MUST NOT grow depth!
            for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
                let p = ctrl.next_step();
                assert_eq!((p.proposer, p.depth), (ProposerKind::PromptLookup, 4));
                tokens += 3;
                let action = ctrl.observe_step(AdaptiveStepInput {
                    accepted: 2,
                    drafts: 2,
                    committed: 3,
                    generated_tokens: tokens,
                    cost: step_cost(10_000, 10_500_000, 100_000, 390_000, 1),
                    lookup_peek_len: 0,
                });
                assert_eq!(
                    action,
                    AdaptiveAction::Continue,
                    "partial-fill PromptLookup (2/4) on {plain:?} must not grow depth"
                );
            }
            assert_eq!(ctrl.next_step().depth, 4);
            assert_eq!(ctrl.report().depth_changes, 0);

            // Window 2: proposed = 3, accepted = 3 (100% of proposed, 75% saturation, but only
            // 75% fill < 80% — never even filled depth 4) -> MUST NOT grow depth!
            for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
                let p = ctrl.next_step();
                assert_eq!((p.proposer, p.depth), (ProposerKind::PromptLookup, 4));
                tokens += 4;
                let action = ctrl.observe_step(AdaptiveStepInput {
                    accepted: 3,
                    drafts: 3,
                    committed: 4,
                    generated_tokens: tokens,
                    cost: step_cost(10_000, 11_000_000, 100_000, 390_000, 1),
                    lookup_peek_len: 0,
                });
                assert_eq!(
                    action,
                    AdaptiveAction::Continue,
                    "sub-fill PromptLookup (3/4 = 75% fill < 80%) on {plain:?} must not grow depth"
                );
            }
            assert_eq!(ctrl.next_step().depth, 4);
            assert_eq!(ctrl.report().depth_changes, 0);

            // Window 3: proposed = 4, accepted = 3 (100% fill >= 80%, 75% saturation >= 75%,
            // mean_accepted = 3.0/4) -> DOES grow depth!
            let mut grew_to = None;
            for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
                let p = ctrl.next_step();
                assert_eq!((p.proposer, p.depth), (ProposerKind::PromptLookup, 4));
                tokens += 4;
                let action = ctrl.observe_step(AdaptiveStepInput {
                    accepted: 3,
                    drafts: 4,
                    committed: 4,
                    generated_tokens: tokens,
                    cost: step_cost(10_000, 11_500_000, 100_000, 390_000, 1),
                    lookup_peek_len: 0,
                });
                if let AdaptiveAction::ResizeDepth { from, to } = action {
                    assert_eq!(from, 4);
                    grew_to = Some(to);
                }
            }
            assert_eq!(
                grew_to,
                Some(expected_next_depth),
                "saturated PromptLookup (proposed=4, accepted=3) on {plain:?} must grow depth"
            );
            assert_eq!(ctrl.next_step().depth, expected_next_depth);
        }
    }

    #[test]
    fn switch_back_probe_charges_catchup_overhead_without_stall_filtering() {
        let caps = TextLlmCapabilities {
            speculative: vec![
                ProposerCapabilities {
                    proposer: SpeculativeProposer::Mtp,
                    max_depth: 5,
                    recommended_depth: 3,
                },
                ProposerCapabilities {
                    proposer: SpeculativeProposer::PromptLookup,
                    max_depth: 6,
                    recommended_depth: 4,
                },
            ],
            ..Default::default()
        };
        let plan = resolve_auto_candidates(&caps, AutoCandidateContext::default());
        let plain_ns = 10_000_000u64;

        let drive_to_switch_back_probe =
            |catchup_ns: u64| -> (AdaptiveSpeculativeController, AdaptiveAction) {
                let mut ctrl = AdaptiveSpeculativeController::for_request(
                    crate::Speculative::Auto,
                    plan.clone(),
                    vec![
                        ProposerKind::Mtp,
                        ProposerKind::PromptLookup,
                        ProposerKind::None,
                    ],
                    PlainDecode::Candle,
                    true,
                    6,
                    ProposerKind::Mtp,
                    3,
                    None,
                );
                let mut tokens = 0u64;
                run_plain_probe(&mut ctrl, plain_ns, &mut tokens);

                // Warm MTP at depth 3 and establish a lagging acceptance ratio (< 55%) with
                // consecutive prompt_lookup peek matches to trigger a switch to PromptLookup.
                for _ in 0..ADAPTIVE_LOOKUP_MIN_INCUMBENT_VERIFIES {
                    let p = ctrl.next_step();
                    assert_eq!(p.proposer, ProposerKind::Mtp);
                    tokens += 2;
                    let _ = ctrl.observe_step(AdaptiveStepInput {
                        accepted: 1,
                        drafts: p.depth as usize,
                        committed: 2,
                        generated_tokens: tokens,
                        cost: step_cost(4_000_000, 12_000_000, 0, 1_000_000, 1),
                        lookup_peek_len: 4,
                    });
                }
                assert_eq!(ctrl.next_step().proposer, ProposerKind::PromptLookup);

                // PromptLookup wins its bounded probe with high acceptance and low cost.
                for _ in 0..ADAPTIVE_PROBE_STEPS {
                    let p = ctrl.next_step();
                    assert_eq!(p.proposer, ProposerKind::PromptLookup);
                    tokens += 5;
                    let _ = ctrl.observe_step(AdaptiveStepInput {
                        accepted: 4,
                        drafts: p.depth as usize,
                        committed: 5,
                        generated_tokens: tokens,
                        cost: step_cost(0, 11_000_000, 0, 500_000, 1),
                        lookup_peek_len: 0,
                    });
                }
                assert_eq!(ctrl.next_step().proposer, ProposerKind::PromptLookup);

                // Clear cooldown while PromptLookup still matches.
                for _ in 0..ADAPTIVE_COOLDOWN_VERIFIES {
                    tokens += 5;
                    let _ = ctrl.observe_step(AdaptiveStepInput {
                        accepted: 4,
                        drafts: 4,
                        committed: 5,
                        generated_tokens: tokens,
                        cost: step_cost(0, 11_000_000, 0, 500_000, 1),
                        lookup_peek_len: 0,
                    });
                }

                // PromptLookup goes dry for ADAPTIVE_LOOKUP_DRY_STEPS -> triggers MTP switch-back probe.
                let mut probe_started = false;
                for _ in 0..ADAPTIVE_LOOKUP_DRY_STEPS {
                    tokens += 1;
                    let action = ctrl.observe_step(AdaptiveStepInput {
                        accepted: 0,
                        drafts: 0,
                        committed: 1,
                        generated_tokens: tokens,
                        cost: step_cost(0, 9_500_000, 0, 500_000, 1),
                        lookup_peek_len: 0,
                    });
                    if matches!(
                        action,
                        AdaptiveAction::SwitchProposer {
                            from: ProposerKind::PromptLookup,
                            to: ProposerKind::Mtp,
                            ..
                        }
                    ) {
                        probe_started = true;
                    }
                }
                assert!(
                    probe_started,
                    "expected dry PromptLookup to start MTP probe"
                );

                // Drive MTP switch-back probe: step 0 carries `catchup_ns` (which would exceed
                // `STALL_STEP_FACTOR * median` when large), while steady-state MTP steps are fast
                // (15ms for 4 tokens = 3.75 ms/tok vs dry incumbent 10 ms/tok).
                let mut final_action = AdaptiveAction::Continue;
                for step in 0..ADAPTIVE_PROBE_STEPS {
                    let p = ctrl.next_step();
                    assert_eq!(p.proposer, ProposerKind::Mtp);
                    let overhead = if step == 0 { catchup_ns } else { 0 };
                    let prop = 3_000_000 + overhead;
                    let ver = 11_000_000;
                    let sync = 1_000_000;
                    tokens += 4;
                    final_action = ctrl.observe_step(AdaptiveStepInput {
                        accepted: 3,
                        drafts: p.depth as usize,
                        committed: 4,
                        generated_tokens: tokens,
                        cost: StepCost {
                            proposal_ns: prop,
                            verify_ns: ver,
                            rollback_ns: 0,
                            sync_ns: sync,
                            switch_overhead_ns: overhead,
                            total_ns: prop + ver + sync,
                            host_syncs: 1,
                        },
                        lookup_peek_len: 0,
                    });
                }
                (ctrl, final_action)
            };

        // 1) Small catch-up (10 ms): steady 3.75 ms/tok + 10/28 ms/tok = 4.11 ms/tok < 9.2 ms/tok
        //    -> switch-back probe succeeds.
        let (cheap_ctrl, cheap_action) = drive_to_switch_back_probe(10_000_000);
        assert_eq!(cheap_action, AdaptiveAction::Continue);
        assert_eq!(cheap_ctrl.next_step().proposer, ProposerKind::Mtp);
        let cheap_report = cheap_ctrl.report();
        assert!(cheap_report.events.iter().any(|e| {
            e.kind == AdaptiveEventKind::ProposerSwitched && e.to_proposer == ProposerKind::Mtp
        }));

        // 2) Large catch-up (200 ms — >13x steady-state step, would be filtered as a host stall if
        //    left inside `TimedStep::ns`): 3.75 + 200/28 = 10.89 ms/tok > 9.2 ms/tok -> probe MUST
        //    revert back to PromptLookup and record the full catch-up cost in AdaptiveCostSummary.
        let (dear_ctrl, dear_action) = drive_to_switch_back_probe(200_000_000);
        assert_eq!(
            dear_action,
            AdaptiveAction::SwitchProposer {
                from: ProposerKind::Mtp,
                to: ProposerKind::PromptLookup,
                depth: 4,
            }
        );
        assert_eq!(dear_ctrl.next_step().proposer, ProposerKind::PromptLookup);
        let dear_report = dear_ctrl.report();
        assert!(
            dear_report.events.iter().any(|e| {
                e.kind == AdaptiveEventKind::ProbeReverted
                    && e.from_proposer == ProposerKind::Mtp
                    && e.to_proposer == ProposerKind::PromptLookup
                    && e.reason.contains("catch-up")
            }),
            "expected ProbeReverted citing catch-up cost: {:?}",
            dear_report.events
        );
        let cheap_cost = cheap_report.cost.expect("cheap cost summary");
        let dear_cost = dear_report.cost.expect("dear cost summary");
        assert_eq!(dear_cost.proposal_ns - cheap_cost.proposal_ns, 190_000_000);
        assert_eq!(dear_cost.total_ns - cheap_cost.total_ns, 190_000_000);
    }

    #[test]
    fn adaptive_speculative_report_to_wire_json_contract() {
        let report = AdaptiveSpeculativeReport {
            adaptive: true,
            candidates: vec![
                ProposerKind::Mtp,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            initial_proposer: ProposerKind::Mtp,
            initial_depth: 3,
            final_proposer: ProposerKind::PromptLookup,
            final_depth: 5,
            depth_changes: 1,
            proposer_switches: 1,
            events: vec![AdaptiveSpeculativeEvent {
                token_offset: 24,
                verify_step: 8,
                kind: AdaptiveEventKind::ProposerSwitched,
                from_proposer: ProposerKind::Mtp,
                from_depth: 3,
                to_proposer: ProposerKind::PromptLookup,
                to_depth: 5,
                reason: "probe beat incumbent".into(),
            }],
            plain_reason: None,
            cost: Some(AdaptiveCostSummary {
                proposal_ns: 2_500_000,
                verify_ns: 12_000_000,
                rollback_ns: 500_000,
                sync_ns: 1_000_000,
                total_ns: 16_000_000,
                host_syncs: 8,
                committed_tokens: 32,
            }),
            lookup_cascade_steps: 3,
            lookup_cascade_accepted: 11,
        };

        let wire = report.to_wire_json();
        assert_eq!(wire["adaptive"], true);
        assert_eq!(
            wire["candidates"],
            serde_json::json!(["mtp", "prompt_lookup", "none"])
        );
        assert_eq!(wire["initial_proposer"], "mtp");
        assert_eq!(wire["initial_depth"], 3);
        assert_eq!(wire["final_proposer"], "prompt_lookup");
        assert_eq!(wire["final_depth"], 5);
        assert_eq!(wire["depth_changes"], 1);
        assert_eq!(wire["proposer_switches"], 1);
        assert!(wire["plain_reason"].is_null());

        let events = wire["events"].as_array().expect("events array");
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            serde_json::json!({
                "token_offset": 24,
                "verify_step": 8,
                "kind": "proposer_switched",
                "from_proposer": "mtp",
                "from_depth": 3,
                "to_proposer": "prompt_lookup",
                "to_depth": 5,
                "reason": "probe beat incumbent",
            })
        );

        let expected_cost = serde_json::json!({
            "proposal_ms": 2.5,
            "verify_ms": 12.0,
            "rollback_ms": 0.5,
            "sync_ms": 1.0,
            "total_ms": 16.0,
            "host_syncs": 8,
            "committed_tokens": 32,
            "ms_per_committed_token": 0.5,
        });
        assert_eq!(wire["cost"], expected_cost);

        let plain = AdaptiveSpeculativeReport::auto_stayed_plain(
            "speculative: no eligible proposer advertised",
            vec![ProposerKind::None],
        );
        let plain_wire = plain.to_wire_json();
        assert_eq!(plain_wire["adaptive"], true);
        assert_eq!(plain_wire["candidates"], serde_json::json!(["none"]));
        assert_eq!(plain_wire["initial_proposer"], "none");
        assert_eq!(plain_wire["final_proposer"], "none");
        assert_eq!(
            plain_wire["plain_reason"],
            "speculative: no eligible proposer advertised"
        );
        assert!(plain_wire["cost"].is_null());
        assert_eq!(plain_wire["events"][0]["kind"], "stayed_plain");
    }

    #[test]
    fn adaptive_tree_sizes_down_16_to_8_to_linear_and_promotes_within_bounds() {
        let plan = AutoSpeculativePlan::single(ProposerKind::BlockDraft, 4, 4);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            plan.clone(),
            vec![ProposerKind::BlockDraft, ProposerKind::None],
            PlainDecode::Candle,
            true,
            4,
            ProposerKind::BlockDraft,
            4,
            None,
        )
        .with_tree_rows(16);

        assert_eq!(ctrl.provisioned_tree_rows(), 16);
        assert_eq!(ctrl.initial_tree_rows(), 16);
        assert_eq!(ctrl.active_tree_rows(), 16);

        // Warm plain baseline probe (10 ms/step).
        let mut gen = 0u64;
        while ctrl.next_step().probing_plain {
            assert_eq!(ctrl.next_step().tree_rows, 0);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 0,
                accepted: 0,
                committed: 1,
                cost: StepCost {
                    verify_ns: 10_000_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
            gen += 1;
        }

        // First window at tree_rows=16: passing measured gain (>1.05x) but verify dominates
        // with poor path acceptance (`0.5 / 4 = 12.5% < 25%`) -> shrink 16 -> 8.
        let mut shrunk = None;
        for step in 0..ACCEPTANCE_PROBE_VERIFIES {
            let step_plan = ctrl.next_step();
            assert_eq!(step_plan.tree_rows, 16);
            ctrl.note_step_tree_rows(17);
            let accepted = if step % 2 == 0 { 1 } else { 0 };
            let committed = 1 + accepted;
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 16,
                accepted,
                committed,
                cost: StepCost {
                    verify_ns: 6_500_000,
                    proposal_ns: 500_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += committed as u64;
            if !matches!(action, AdaptiveAction::Continue) {
                shrunk = Some(action);
            }
        }
        assert_eq!(shrunk, Some(AdaptiveAction::ResizeTree { from: 16, to: 8 }));
        assert_eq!(ctrl.active_tree_rows(), 8);
        assert_eq!(ctrl.next_step().tree_rows, 8);
        assert_eq!(ctrl.tree_resizes(), 1);

        // Healthy 8-row window (3/4 = 75% >= 50%) with fast cost (`6.5 ms / 4 tok = 1.625 ms/tok`):
        // cooldown (8 steps) expires before the 16-step window closes, promoting 8 -> 16 within
        // provisioned bound 16.
        let mut grown = None;
        for step in 0..ACCEPTANCE_PROBE_VERIFIES {
            assert_eq!(ctrl.next_step().tree_rows, 8);
            ctrl.note_step_tree_rows(9);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 8,
                accepted: 3,
                committed: 4,
                cost: StepCost {
                    verify_ns: 6_000_000,
                    proposal_ns: 500_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 4;
            if step < ADAPTIVE_COOLDOWN_VERIFIES {
                assert_eq!(action, AdaptiveAction::Continue);
            } else if !matches!(action, AdaptiveAction::Continue) {
                grown = Some(action);
            }
        }
        assert_eq!(grown, Some(AdaptiveAction::ResizeTree { from: 8, to: 16 }));
        assert_eq!(ctrl.active_tree_rows(), 16);

        // Collapsing acceptance drops 16 -> 8 and eventually to linear / plain demotion.
        let mut saw_zero = false;
        for _ in 0..(ACCEPTANCE_PROBE_VERIFIES * 4) {
            let tw = ctrl.next_step().tree_rows;
            if tw > 0 {
                ctrl.note_step_tree_rows(tw as usize + 1);
            } else {
                ctrl.note_step_tree_rows(0);
            }
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: tw.max(4) as usize,
                accepted: 0,
                committed: 1,
                cost: StepCost {
                    verify_ns: 8_000_000,
                    proposal_ns: 1_000_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 1;
            if matches!(
                action,
                AdaptiveAction::ResizeTree { to: 0, .. } | AdaptiveAction::DemoteToPlain
            ) {
                saw_zero = true;
                break;
            }
        }
        assert!(
            saw_zero || ctrl.active_tree_rows() <= 8,
            "tree width should shed toward linear; got active_tree_rows={}, events={:?}",
            ctrl.active_tree_rows(),
            ctrl.report().events
        );

        // Separate controller starting at tree_rows=8: collapsing acceptance (`< 12%`) disables 8 -> 0.
        let mut ctrl8 = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            AutoSpeculativePlan::single(ProposerKind::BlockDraft, 2, 4),
            vec![ProposerKind::BlockDraft, ProposerKind::None],
            PlainDecode::Candle,
            false,
            4,
            ProposerKind::BlockDraft,
            2,
            None,
        )
        .with_tree_budget(8, 8);
        assert_eq!(ctrl8.active_tree_rows(), 8);
        let mut disabled = None;
        for step in 0..ACCEPTANCE_PROBE_VERIFIES {
            ctrl8.note_step_tree_rows(9);
            // Low tree path acceptance (`0.25 / 2 = 12.5%`? wait: 1/8 = 12.5%, so 0 on 7 steps and
            // 1 on 1 step gives `1 / 16 = 6.25% < 12%`! With depth=2 and verify_share > 0.75 at mal <= 1.1:
            // let's make it timed or accept 1 token total with tiny verify cost? No — if timed, 1ms plain
            // vs 0.1ms verify passes gain!). Better: test losing window shrink & passing window <12%:
            let accepted = if step == 0 { 1 } else { 0 };
            let action = ctrl8.observe_step(AdaptiveStepInput {
                drafts: 8,
                accepted,
                committed: 1 + accepted,
                cost: StepCost::default(),
                generated_tokens: step as u64,
                lookup_peek_len: 0,
            });
            if !matches!(action, AdaptiveAction::Continue) {
                disabled = Some(action);
            }
        }
        assert_eq!(
            disabled,
            Some(AdaptiveAction::ResizeTree { from: 8, to: 0 })
        );
        assert_eq!(ctrl8.active_tree_rows(), 0);
        assert_eq!(ctrl8.next_step().tree_rows, 0);
        let events = ctrl8.report().events;
        assert!(events
            .iter()
            .any(|e| e.kind == AdaptiveEventKind::TreeDisabled));
    }

    #[test]
    fn adaptive_tree_regression_reverts_and_caps_against_oscillation() {
        let plan = AutoSpeculativePlan::single(ProposerKind::BlockDraft, 4, 4);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            plan,
            vec![ProposerKind::BlockDraft, ProposerKind::None],
            PlainDecode::Candle,
            true,
            4,
            ProposerKind::BlockDraft,
            4,
            None,
        )
        .with_tree_budget(16, 8);

        assert_eq!(ctrl.active_tree_rows(), 8);
        let mut gen = 0u64;
        while ctrl.next_step().probing_plain {
            let _ = ctrl.observe_step(AdaptiveStepInput {
                drafts: 0,
                accepted: 0,
                committed: 1,
                cost: StepCost {
                    verify_ns: 12_000_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 1;
        }

        // First timed window at tree_rows=8: 4 committed/step, 8ms total -> 2.0 ms/tok -> promotes 8 -> 16.
        let mut promoted = None;
        for _ in 0..ACCEPTANCE_PROBE_VERIFIES {
            ctrl.note_step_tree_rows(9);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 8,
                accepted: 3,
                committed: 4,
                cost: StepCost {
                    verify_ns: 7_500_000,
                    proposal_ns: 500_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 4;
            if !matches!(action, AdaptiveAction::Continue) {
                promoted = Some(action);
            }
        }
        assert_eq!(
            promoted,
            Some(AdaptiveAction::ResizeTree { from: 8, to: 16 })
        );

        // Cooldown steps + evaluation window at tree_rows=16 with worse ms/tok (`3.0 ms/tok` vs `2.0 ms/tok`),
        // still faster than plain (12 ms/tok) so monitor passes, tripping regression revert 16 -> 8!
        let mut reverted = None;
        for _ in 0..(ACCEPTANCE_PROBE_VERIFIES * 2) {
            ctrl.note_step_tree_rows(17);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 16,
                accepted: 3,
                committed: 4,
                cost: StepCost {
                    verify_ns: 11_500_000,
                    proposal_ns: 500_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 4;
            if !matches!(action, AdaptiveAction::Continue) {
                reverted = Some(action);
                break;
            }
        }
        assert_eq!(
            reverted,
            Some(AdaptiveAction::ResizeTree { from: 16, to: 8 })
        );
        assert_eq!(ctrl.active_tree_rows(), 8);

        // Even after several more high-acceptance windows, `tree_cap=8` prevents oscillating back to 16.
        for _ in 0..(ACCEPTANCE_PROBE_VERIFIES * 3) {
            ctrl.note_step_tree_rows(9);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 8,
                accepted: 3,
                committed: 4,
                cost: StepCost {
                    verify_ns: 6_000_000,
                    proposal_ns: 500_000,
                    ..StepCost::default()
                },
                generated_tokens: gen,
                lookup_peek_len: 0,
            });
            gen += 4;
            assert!(
                !matches!(action, AdaptiveAction::ResizeTree { to: 16, .. }),
                "anti-oscillation must cap tree_cap=8 after regression; got {action:?}"
            );
        }
        assert!(ctrl.tree_resizes() <= ADAPTIVE_MAX_TREE_RESIZES);
    }

    #[test]
    fn explicit_speculative_never_resizes_tree_rows() {
        let plan = AutoSpeculativePlan::single(ProposerKind::BlockDraft, 4, 4);
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Proposer {
                proposer: crate::SpeculativeProposer::BlockDraft,
                depth: 4,
            },
            plan,
            vec![ProposerKind::BlockDraft],
            PlainDecode::Candle,
            false,
            4,
            ProposerKind::BlockDraft,
            4,
            None,
        )
        .with_tree_rows(12);

        assert_eq!(ctrl.active_tree_rows(), 12);
        for step in 0..(ACCEPTANCE_PROBE_VERIFIES * 3) {
            ctrl.note_step_tree_rows(13);
            let action = ctrl.observe_step(AdaptiveStepInput {
                drafts: 12,
                accepted: 0,
                committed: 1,
                cost: StepCost::default(),
                generated_tokens: step as u64,
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
        assert_eq!(ctrl.active_tree_rows(), 12);
        assert_eq!(ctrl.tree_resizes(), 0);
    }

    #[test]
    fn lookup_cascade_gates_and_accounting_do_not_corrupt_block_draft_state() {
        let plan = AutoSpeculativePlan {
            candidates: vec![
                AutoCandidate {
                    proposer: ProposerKind::BlockDraft,
                    recommended_depth: 7,
                    max_depth: 7,
                },
                AutoCandidate {
                    proposer: ProposerKind::PromptLookup,
                    recommended_depth: 4,
                    max_depth: 8,
                },
                AutoCandidate::plain(),
            ],
            fallbacks: Vec::new(),
        };
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            plan.clone(),
            vec![
                ProposerKind::BlockDraft,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            7,
            ProposerKind::BlockDraft,
            7,
            None,
        );

        // Enabled immediately on step 0 during initial plain probe (SW-7360 fast path).
        assert!(ctrl.probing_plain());
        assert!(ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_depth(), 7);
        for step in 0..PLAIN_PROBE_MAX_STEPS {
            ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 0,
                committed: 1,
                generated_tokens: (step + 1) as u64,
                cost: StepCost::from_total(10_000_000),
                lookup_peek_len: 0,
            });
        }

        // Remains enabled once BlockDraft is active.
        assert!(!ctrl.probing_plain());
        assert!(ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_depth(), 7);

        // Interleave many cascade steps (including 0-accept and variable widths) and verify they
        // never corrupt BlockDraft's shapes, step_ns, depth_steps, or trigger false demotion.
        let mut gen = PLAIN_PROBE_MAX_STEPS as u64;
        for step in 0..32u64 {
            let drafts = if step % 2 == 0 { 7 } else { 4 };
            let accepted = if step % 3 == 0 { 0 } else { drafts };
            let committed = 1 + accepted;
            gen += committed as u64;
            ctrl.note_step_lookup_cascade();
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted,
                drafts,
                committed,
                generated_tokens: gen,
                cost: StepCost {
                    proposal_ns: 0,
                    verify_ns: 11_000_000,
                    rollback_ns: 0,
                    sync_ns: 500_000,
                    switch_overhead_ns: 0,
                    total_ns: 11_500_000,
                    host_syncs: 1,
                },
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }

        assert!(ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_steps(), 32);
        assert!(ctrl.lookup_cascade_accepted() > 0);
        assert!(
            ctrl.depth_steps.is_empty(),
            "cascade must not pollute depth_steps"
        );
        assert!(ctrl.step_ns.is_empty(), "cascade must not pollute step_ns");
        assert!(
            ctrl.shapes
                .iter()
                .all(|(p, _, _)| *p != ProposerKind::BlockDraft),
            "cascade must not bump BlockDraft shapes"
        );
        assert_eq!(
            ctrl.window_verifies, 0,
            "cascade must not pollute BlockDraft window"
        );

        let report = ctrl.report();
        assert_eq!(report.lookup_cascade_steps, 32);
        assert_eq!(
            report.lookup_cascade_accepted,
            ctrl.lookup_cascade_accepted()
        );
        let wire = report.to_wire_json();
        assert_eq!(wire["lookup_cascade_steps"], 32);
        assert_eq!(
            wire["lookup_cascade_accepted"],
            report.lookup_cascade_accepted
        );
        assert!(
            report.cost.is_some(),
            "aggregate cost summary still recorded"
        );

        // Disabled for explicit BlockDraft mode and when PromptLookup is absent from candidates.
        let explicit = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Proposer {
                proposer: crate::SpeculativeProposer::BlockDraft,
                depth: 7,
            },
            plan,
            vec![ProposerKind::BlockDraft],
            PlainDecode::Candle,
            false,
            7,
            ProposerKind::BlockDraft,
            7,
            None,
        );
        assert!(!explicit.lookup_cascade_enabled());

        let no_lookup = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            AutoSpeculativePlan::single(ProposerKind::BlockDraft, 7, 7),
            vec![ProposerKind::BlockDraft, ProposerKind::None],
            PlainDecode::Candle,
            false,
            7,
            ProposerKind::BlockDraft,
            7,
            None,
        );
        assert!(!no_lookup.lookup_cascade_enabled());
        assert_eq!(no_lookup.lookup_cascade_depth(), 0);
    }

    #[test]
    fn lookup_cascade_fires_during_probing_plain_and_applies_miss_backoff() {
        let plan = AutoSpeculativePlan {
            candidates: vec![
                AutoCandidate {
                    proposer: ProposerKind::BlockDraft,
                    recommended_depth: 7,
                    max_depth: 7,
                },
                AutoCandidate {
                    proposer: ProposerKind::PromptLookup,
                    recommended_depth: 4,
                    max_depth: 8,
                },
                AutoCandidate::plain(),
            ],
            fallbacks: Vec::new(),
        };
        let mut ctrl = AdaptiveSpeculativeController::for_request(
            crate::Speculative::Auto,
            plan,
            vec![
                ProposerKind::BlockDraft,
                ProposerKind::PromptLookup,
                ProposerKind::None,
            ],
            PlainDecode::Candle,
            true,
            7,
            ProposerKind::BlockDraft,
            7,
            None,
        );

        // Step 0: probing_plain() is true (next_step().depth == 0), yet cascade is enabled at active_depth.
        assert!(ctrl.probing_plain());
        assert_eq!(ctrl.next_step().depth, 0);
        assert!(ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_depth(), 7);

        // Run 4 cascade steps during probing_plain(): they record cascade stats without polluting
        // plain_ns or probe_steps.
        let mut gen = 0u64;
        for _ in 0..4 {
            gen += 6;
            ctrl.note_step_lookup_cascade();
            let action = ctrl.observe_step(AdaptiveStepInput {
                accepted: 5,
                drafts: 7,
                committed: 6,
                generated_tokens: gen,
                cost: StepCost::from_total(12_000_000),
                lookup_peek_len: 0,
            });
            assert_eq!(action, AdaptiveAction::Continue);
        }
        assert!(
            ctrl.probing_plain(),
            "cascade steps must not consume probing_plain"
        );
        assert!(
            ctrl.plain_ns.is_empty(),
            "cascade steps must not pollute plain_ns"
        );
        assert_eq!(
            ctrl.probe_steps, 0,
            "cascade steps must not increment probe_steps"
        );
        assert_eq!(ctrl.lookup_cascade_steps(), 4);
        assert_eq!(ctrl.lookup_cascade_accepted(), 20);
        assert_eq!(ctrl.cascade_cooldown(), 0);
        assert_eq!(ctrl.cascade_miss_streak(), 0);

        // Non-matching plain steps still calibrate plain_ns and finish probing_plain cleanly.
        for _ in 0..PLAIN_PROBE_MAX_STEPS {
            gen += 1;
            ctrl.observe_step(AdaptiveStepInput {
                accepted: 0,
                drafts: 0,
                committed: 1,
                generated_tokens: gen,
                cost: StepCost::from_total(10_000_000),
                lookup_peek_len: 0,
            });
        }
        assert!(!ctrl.probing_plain());
        assert_eq!(ctrl.plain_ns.len(), PLAIN_PROBE_STEPS as usize);
        assert_eq!(ctrl.plain_step_ns(), Some(10_000_000));

        // Helper for a non-cascade BlockDraft step.
        let non_cascade_step = |ctrl: &mut AdaptiveSpeculativeController, gen: &mut u64| {
            *gen += 4;
            ctrl.observe_step(AdaptiveStepInput {
                accepted: 3,
                drafts: 7,
                committed: 4,
                generated_tokens: *gen,
                cost: StepCost::from_total(15_000_000),
                lookup_peek_len: 0,
            });
        };

        // Miss #1 (drafts=4, accepted=1 < 2): cooldown -> 2, streak -> 1.
        gen += 2;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 1,
            drafts: 4,
            committed: 2,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 1);
        assert_eq!(ctrl.cascade_cooldown(), 2);
        assert!(!ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_depth(), 0);
        assert!(
            ctrl.lookup_cascade_configured(),
            "cooldown must not disable lookup_cascade_configured (no spurious PromptLookup switch probe)"
        );

        // 2 non-cascade steps decrement cooldown 2 -> 1 -> 0.
        non_cascade_step(&mut ctrl, &mut gen);
        assert_eq!(ctrl.cascade_cooldown(), 1);
        assert!(!ctrl.lookup_cascade_enabled());
        non_cascade_step(&mut ctrl, &mut gen);
        assert_eq!(ctrl.cascade_cooldown(), 0);
        assert!(ctrl.lookup_cascade_enabled());
        assert_eq!(ctrl.lookup_cascade_depth(), 7);

        // Miss #2 (drafts=4, accepted=0 < 2): cooldown -> 4, streak -> 2.
        gen += 1;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 0,
            drafts: 4,
            committed: 1,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 2);
        assert_eq!(ctrl.cascade_cooldown(), 4);
        for expected in (0..4).rev() {
            non_cascade_step(&mut ctrl, &mut gen);
            assert_eq!(ctrl.cascade_cooldown(), expected);
        }
        assert!(ctrl.lookup_cascade_enabled());

        // Miss #3: cooldown -> 8, streak -> 3.
        gen += 2;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 1,
            drafts: 5,
            committed: 2,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 3);
        assert_eq!(ctrl.cascade_cooldown(), 8);
        for _ in 0..8 {
            non_cascade_step(&mut ctrl, &mut gen);
        }
        assert_eq!(ctrl.cascade_cooldown(), 0);

        // Miss #4: cooldown remains capped at 8.
        gen += 1;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 0,
            drafts: 2,
            committed: 1,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 4);
        assert_eq!(ctrl.cascade_cooldown(), 8);
        for _ in 0..8 {
            non_cascade_step(&mut ctrl, &mut gen);
        }
        assert!(ctrl.lookup_cascade_enabled());

        // Hit (accepted >= 2): resets streak and cooldown to 0.
        gen += 3;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 2,
            drafts: 4,
            committed: 3,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 0);
        assert_eq!(ctrl.cascade_cooldown(), 0);
        assert!(ctrl.lookup_cascade_enabled());

        // Next miss starts fresh at cooldown = 2 (not 8).
        gen += 2;
        ctrl.note_step_lookup_cascade();
        ctrl.observe_step(AdaptiveStepInput {
            accepted: 1,
            drafts: 4,
            committed: 2,
            generated_tokens: gen,
            cost: StepCost::from_total(11_000_000),
            lookup_peek_len: 0,
        });
        assert_eq!(ctrl.cascade_miss_streak(), 1);
        assert_eq!(ctrl.cascade_cooldown(), 2);
    }
}
