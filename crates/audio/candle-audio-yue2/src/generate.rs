//! Autoregressive score (ABC) and semantic-token generation over the YuE2 MoT backbone
//! (sc-22991).
//!
//! Ported from the pinned upstream `src/yue2/sampling.py::generate_tokens` and the `plan` /
//! `generate_semantic` stages of `src/yue2/pipeline.py`. The model and sampler consume **token
//! ids**; the request, its prefixes and the exact symbolic plan come from [`crate::protocol`] and
//! [`crate::plan`].
//!
//! # One decode ([`decode_tokens`])
//!
//! * The prefix plus the output budget must fit the released
//!   [`CONTEXT`](crate::protocol::CONTEXT)
//!   ([`check_generation_budget`]); a longer request is an error, never an implicit truncation,
//!   window or re-prefill. The KV cache is sized to exactly `prefix + max_tokens` positions and
//!   positions are the cache slots `0, 1, 2, …`.
//! * With guidance (`scale != 1`) the negative prefix gets its own cache; every decode step runs
//!   both branches in a single batched `[2, 1, hidden]` AR forward reusing both existing caches
//!   and samples from `uncond + scale · (cond − uncond)` in the model dtype.
//! * A step shapes the row with [`distribution`], draws (or takes the argmax), reports
//!   the token (end id included) to the observer, and stops on the phase's end id. Otherwise the
//!   token is fed back — except after the last budgeted step, which runs no forward.
//! * `truncated` is true exactly when the budget ran out before the end id.
//! * Cancellation is checked before the prefill, between prefill chunks
//!   ([`PREFILL_CHUNK`](crate::model::PREFILL_CHUNK) positions), between the two branches'
//!   prefills and before every decode step, so at most one chunk or one step (both branches) of
//!   work runs after the flag trips. A cancelled decode returns [`gen_core::Error::Canceled`] and
//!   no partial output.
//!
//! # The stages
//!
//! The request is planned with [`SymbolicPlan::prepare`]. A [`PlanStep::GenerateAbc`] is sampled
//! by [`plan_score`] — the planner prefix with the ABC phase's controls
//! ([`GenerationConfig::abc`]) — into a [`SymbolicPlan`] carrying the exact sampled ids; a
//! [`PlanStep::Ready`] plan (`cot = off`, or an external score) needs no sampling.
//! [`generate_semantic`] then takes the plan and its [`SymbolicPlan::semantic_conditioning`] and
//! samples the codec tokens with the semantic controls ([`GenerationConfig::semantic`]). It
//! refuses conditioning that is not the plan's: the positive prefix must be the plan's prefix and
//! frame **exactly** the plan's ABC ids (`ABC_START abc… ABC_END MUSIC_START`); under guidance
//! the negative must frame the very same ids (upstream's `same_instruction_and_exact_abc`) or —
//! for `cot = off`, which has no score — only `MUSIC_START` (`instruction_only`); and between the
//! leading `EOD` and that framing both prefixes hold ordinary text ids only (`< EOD`), as
//! upstream's `[EOD] + tokenizer.encode(text)` does. Both stages restart their random stream from
//! the request seed ([`stage_rng`]), as upstream does.
//!
//! [`PlanStep::GenerateAbc`]: crate::plan::PlanStep::GenerateAbc
//! [`PlanStep::Ready`]: crate::plan::PlanStep::Ready

use std::cell::Cell;
use std::time::Instant;

use candle_audio::candle_core::{DType, Device, Tensor};
use candle_audio::cuda_graph::{CudaGraphPolicy, CudaGraphSkipReason};
use candle_audio::gen_core;
use candle_llm::decode::{
    cuda_graphs_scope, graph_tally, GraphRunner, StepModel, StepOutput, StepRequest,
};
use candle_llm::primitives::{
    storage_address, CacheMemory, DecodeCache, DevicePositions, DeviceRope, KvCache, KvCacheKind,
    StaticKvCache,
};
use serde_json::{Map, Value};

use crate::model::{backend, Yue2Lm};
use crate::plan::{AbcPlanning, SemanticConditioning, SymbolicPlan};
use crate::protocol::{
    check_generation_budget, CotMode, GenerationConfig, ProtocolError, Sampling, ABC_END,
    ABC_START, CODEC_OFFSET, EOD, MUSIC_START,
};
use crate::sampling::{cfg_mix, distribution, next_token, Arith, Phase, SplitMix64, TokenRng};
use crate::tokenizer::Yue2TextTokenizer;

fn protocol_error(e: ProtocolError) -> gen_core::Error {
    gen_core::Error::Msg(format!("YuE2: {e}"))
}

/// Classifier-free guidance for one decode.
#[derive(Clone, Copy, Debug)]
pub struct Guidance<'a> {
    /// The negative (unconditional) branch's prefix.
    pub negative: &'a [u32],
    /// The guidance scale; exactly `1` is no guidance (the negative branch is not run).
    pub scale: f64,
}

/// One autoregressive decode — upstream `generate_tokens`' arguments.
#[derive(Clone, Copy, Debug)]
pub struct DecodeRequest<'a> {
    /// Which phase (mask, stop id).
    pub phase: Phase,
    /// The positive prefix.
    pub prefix: &'a [u32],
    /// This phase's sampling controls.
    pub sampling: &'a Sampling,
    /// Optional classifier-free guidance.
    pub guidance: Option<Guidance<'a>>,
    /// The historical `cot = off` sampler arithmetic (model-dtype scores, top-p keeps three).
    pub legacy_off: bool,
}

/// Observes a decode as it runs. Every method has a no-op default.
pub trait DecodeObserver {
    /// Universal logical prefix-encoding boundaries; no synchronization is implied.
    fn on_prompt_progress(&mut self, _event: gen_core::Progress) {}
    /// The logits row step `step` samples from — the CFG-mixed row under guidance, the
    /// conditional row otherwise — before any mask or penalty.
    fn on_logits(&mut self, step: usize, logits: &[f32]) {
        let _ = (step, logits);
    }

    /// An output token, reported once each, the end id included.
    fn on_token(&mut self, phase: Phase, token: u32) {
        let _ = (phase, token);
    }
}

/// The no-op observer.
impl DecodeObserver for () {}

/// Cancellation and observation for a decode.
pub struct Hooks<'a> {
    /// Polled at every bounded boundary (see the module docs); `true` cancels.
    pub cancelled: &'a dyn Fn() -> bool,
    /// Receives each step's logits and tokens.
    pub observer: &'a mut dyn DecodeObserver,
}

/// CUDA-graph AR decode execution telemetry for one [`decode_tokens`] run (`OPT-19`, `SW-7446`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeCudaGraphReport {
    /// `true` when the E11 droppable rung engaged `candle-llm`'s `GraphRunner`.
    pub engaged: bool,
    /// Workspace VRAM bytes reserved/priced for graphs (`0` whenever skipped).
    pub workspace_bytes: u64,
    /// Verified CUDA graphs captured during this decode (`0` when skipped or off-CUDA).
    pub captured_graphs: usize,
    /// Decode steps served by a captured CUDA-graph replay.
    pub replayed_steps: u64,
    /// Decode steps executed eagerly through the runner (warm-up, self-checks, or fallback).
    pub eager_steps: u64,
    /// Runner fallback reason if capture/replay fell back to eager.
    pub fallback_reason: Option<&'static str>,
    /// E11 planner skip reason when CUDA graphs were not engaged.
    pub skip_reason: Option<CudaGraphSkipReason>,
}

/// What a decode produced — upstream's `(history, timing, truncated)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    /// The generated tokens, the end id excluded.
    pub tokens: Vec<u32>,
    /// The phase's end id was sampled.
    pub ended: bool,
    /// The budget ran out before the end id (`!ended`).
    pub truncated: bool,
    /// Outputs including the end id.
    pub output_tokens: usize,
    /// Positive prefix length.
    pub prefix_tokens: usize,
    /// `2` under guidance, else `1`.
    pub cfg_branches: usize,
    /// Wall time of the prefill(s), seconds.
    pub prefill_seconds: f64,
    /// Wall time of the whole decode, seconds.
    pub seconds: f64,
    /// CUDA-graph AR decode report (`OPT-19`).
    pub cuda_graph: DecodeCudaGraphReport,
}

/// The random stream a stage draws from: SplitMix64 seeded with the request seed, restarted for
/// each stage (upstream reseeds its generator per stage). Not PyTorch's stream (epic E9).
pub fn stage_rng(seed: u64) -> SplitMix64 {
    SplitMix64::new(seed)
}

fn arith_of(dtype: DType) -> gen_core::Result<Arith> {
    match dtype {
        DType::F32 => Ok(Arith::F32),
        DType::BF16 => Ok(Arith::Bf16),
        other => Err(gen_core::Error::Unsupported(format!(
            "YuE2 runs in F32 or BF16, not {other:?}"
        ))),
    }
}

fn check_cancel(cancelled: &dyn Fn() -> bool) -> gen_core::Result<()> {
    if cancelled() {
        Err(gen_core::Error::Canceled)
    } else {
        Ok(())
    }
}

fn host_row(logits: &candle_audio::candle_core::Tensor) -> gen_core::Result<Vec<f32>> {
    let row = logits
        .to_dtype(DType::F32)
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(backend("logits"))?;
    check_finite_row(&row)?;
    Ok(row)
}

fn check_finite_row(row: &[f32]) -> gen_core::Result<()> {
    if let Some(i) = row.iter().position(|x| !x.is_finite()) {
        return Err(gen_core::Error::Msg(format!(
            "YuE2 produced a non-finite logit ({}) at id {i}",
            row[i]
        )));
    }
    Ok(())
}

/// Transfer `[2, vocab]` batched CFG logits to the host in a single sync and split into
/// `(conditional, unconditional)`, checking finiteness of every entry.
fn host_rows(logits: &candle_audio::candle_core::Tensor) -> gen_core::Result<(Vec<f32>, Vec<f32>)> {
    let (batch, vocab) = logits.dims2().map_err(backend("logits"))?;
    if batch != 2 {
        return Err(gen_core::Error::Msg(format!(
            "YuE2 expected [2, vocab] CFG logits, got [{batch}, {vocab}]"
        )));
    }
    let mut conditional = logits
        .to_dtype(DType::F32)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(backend("logits"))?;
    let unconditional = conditional.split_off(vocab);
    check_finite_row(&conditional)?;
    check_finite_row(&unconditional)?;
    Ok((conditional, unconditional))
}

fn fold_identity(id: usize, pairs: impl IntoIterator<Item = (usize, usize)>) -> usize {
    pairs
        .into_iter()
        .fold(id, |acc, (a, b)| acc.rotate_left(7) ^ a ^ b.rotate_left(13))
}

fn cache_addresses(cache: &StaticKvCache) -> Vec<(usize, usize)> {
    (0..cache.num_layers())
        .filter_map(|layer| cache.storage_addresses(layer).ok())
        .collect()
}

/// Single-branch (`B=1`) [`DecodeCache`] adapter wrapping an existing [`StaticKvCache`] plus
/// device-staged positions for `candle-llm`'s [`GraphRunner`].
pub(crate) struct Yue2B1GraphCache {
    pub(crate) cache: StaticKvCache,
    pub(crate) positions: DevicePositions,
}

impl Yue2B1GraphCache {
    pub(crate) fn new(cache: StaticKvCache, device: &Device) -> candle_llm::error::Result<Self> {
        Ok(Self {
            cache,
            positions: DevicePositions::new(device)?,
        })
    }
}

impl DecodeCache for Yue2B1GraphCache {
    fn len(&self) -> i32 {
        self.cache.offset()
    }

    fn rollback_to(&mut self, n: i32) -> candle_llm::error::Result<()> {
        let len = self.cache.offset();
        if n < 0 || n > len {
            return Err(candle_llm::error::Error::Msg(format!(
                "Yue2B1GraphCache: cannot roll back to {n} from {len}"
            )));
        }
        self.cache.truncate(n)
    }

    fn reset(&mut self) {
        self.cache.reset();
    }

    fn memory(&self) -> CacheMemory {
        CacheMemory {
            live_bytes: self.cache.bytes().saturating_add(DevicePositions::BYTES),
            checkpoint_bytes: 0,
        }
    }

    fn kv_kind(&self) -> KvCacheKind {
        KvCacheKind::Static
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        Ok(())
    }

    fn stage_positions(&mut self) -> candle_llm::error::Result<()> {
        self.positions.stage(self.cache.offset(), 0, None)
    }

    fn replay_advance(&mut self, n: usize) -> candle_llm::error::Result<()> {
        self.cache.advance(n)
    }

    fn graph_identity(&self) -> usize {
        let id = fold_identity(self as *const Self as usize, cache_addresses(&self.cache));
        if let Ok(pos) = self.positions.addresses() {
            fold_identity(id, [pos])
        } else {
            id
        }
    }
}

/// [`StepModel`] adapter driving `Yue2Lm::decode_device_step` (`B=1`) through
/// `candle-llm`'s [`GraphRunner`].
pub(crate) struct Yue2B1GraphModel<'a> {
    lm: &'a Yue2Lm,
    device_rope: DeviceRope,
}

impl<'a> Yue2B1GraphModel<'a> {
    pub(crate) fn new(lm: &'a Yue2Lm) -> candle_llm::error::Result<Self> {
        Ok(Self {
            lm,
            device_rope: lm.device_rope()?,
        })
    }
}

impl StepModel for Yue2B1GraphModel<'_> {
    type Cache = Yue2B1GraphCache;

    fn new_cache(&self) -> Yue2B1GraphCache {
        let cache = StaticKvCache::new(
            self.lm.config().num_hidden_layers,
            1,
            self.lm.config().num_key_value_heads,
            self.lm.config().head_dim,
            1,
            self.lm.dtype(),
            self.lm.device(),
        )
        .expect("minimum static cache");
        Yue2B1GraphCache::new(cache, self.lm.device()).expect("device positions")
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        match self.lm.cuda_graph_blocker() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn device(&self) -> &Device {
        self.lm.device()
    }

    fn vocab_size(&self) -> usize {
        self.lm.config().vocab_size
    }

    fn forward_step(
        &self,
        cache: &mut Yue2B1GraphCache,
        request: StepRequest<'_>,
    ) -> candle_llm::error::Result<StepOutput> {
        if request.len()? != 1 {
            return Err(candle_llm::error::Error::Msg(format!(
                "Yue2B1GraphModel expects 1 token per step, got {}",
                request.len()?
            )));
        }
        cache.stage_positions()?;
        let ids = request.tokens.ids(self.lm.device())?;
        let logits = self.lm.decode_device_step(
            &ids,
            &mut cache.cache,
            &cache.positions,
            &self.device_rope,
        )?;
        Ok(StepOutput {
            logits,
            hidden: None,
        })
    }
}

/// Batched `B=2` CFG [`DecodeCache`] adapter reusing the two existing single-sequence
/// [`StaticKvCache`]s (`SW-7445`) plus fixed-address device-staged positions for both branches.
pub(crate) struct Yue2CfgGraphCache {
    pub(crate) positive: StaticKvCache,
    pub(crate) negative: StaticKvCache,
    pub(crate) pos_positions: DevicePositions,
    pub(crate) neg_positions: DevicePositions,
    pub(crate) cfg_rope_pos: Tensor,
    staged_cfg_rope: Cell<Option<(i32, i32)>>,
}

impl Yue2CfgGraphCache {
    pub(crate) fn new(
        positive: StaticKvCache,
        negative: StaticKvCache,
        device: &Device,
    ) -> candle_llm::error::Result<Self> {
        Ok(Self {
            positive,
            negative,
            pos_positions: DevicePositions::new(device)?,
            neg_positions: DevicePositions::new(device)?,
            cfg_rope_pos: Tensor::zeros(2, DType::F32, device)?,
            staged_cfg_rope: Cell::new(None),
        })
    }
}

impl DecodeCache for Yue2CfgGraphCache {
    fn len(&self) -> i32 {
        self.positive.offset()
    }

    fn rollback_to(&mut self, n: i32) -> candle_llm::error::Result<()> {
        let pos_len = self.positive.offset();
        if n < 0 || n > pos_len {
            return Err(candle_llm::error::Error::Msg(format!(
                "Yue2CfgGraphCache: cannot roll back positive branch to {n} from {pos_len}"
            )));
        }
        let delta = pos_len - n;
        let neg_len = self.negative.offset();
        let neg_target = neg_len - delta;
        if neg_target < 0 {
            return Err(candle_llm::error::Error::Msg(format!(
                "Yue2CfgGraphCache: cannot roll back negative branch by {delta} from {neg_len}"
            )));
        }
        self.positive.truncate(n)?;
        self.negative.truncate(neg_target)?;
        Ok(())
    }

    fn reset(&mut self) {
        self.positive.reset();
        self.negative.reset();
        self.staged_cfg_rope.set(None);
    }

    fn memory(&self) -> CacheMemory {
        CacheMemory {
            live_bytes: self
                .positive
                .bytes()
                .saturating_add(self.negative.bytes())
                .saturating_add(DevicePositions::BYTES.saturating_mul(2))
                .saturating_add(8),
            checkpoint_bytes: 0,
        }
    }

    fn kv_kind(&self) -> KvCacheKind {
        KvCacheKind::Static
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        Ok(())
    }

    fn stage_positions(&mut self) -> candle_llm::error::Result<()> {
        if candle_llm::decode::graph::capturing() {
            return Ok(());
        }
        let pos_len = self.positive.offset();
        let neg_len = self.negative.offset();
        self.pos_positions.stage(pos_len, 0, None)?;
        self.neg_positions.stage(neg_len, 0, None)?;
        if self.staged_cfg_rope.get() != Some((pos_len, neg_len)) {
            self.staged_cfg_rope.set(None);
            let pair = Tensor::from_vec(
                vec![pos_len as f32, neg_len as f32],
                2,
                self.cfg_rope_pos.device(),
            )?;
            self.cfg_rope_pos.slice_set(&pair, 0, 0)?;
            self.staged_cfg_rope.set(Some((pos_len, neg_len)));
        }
        Ok(())
    }

    fn replay_advance(&mut self, n: usize) -> candle_llm::error::Result<()> {
        if self.positive.offset() as usize + n > self.positive.capacity() {
            return Err(candle_llm::error::Error::KvCapacityExceeded {
                requested: self.positive.offset() as usize + n,
                capacity: self.positive.capacity(),
            });
        }
        if self.negative.offset() as usize + n > self.negative.capacity() {
            return Err(candle_llm::error::Error::KvCapacityExceeded {
                requested: self.negative.offset() as usize + n,
                capacity: self.negative.capacity(),
            });
        }
        self.positive.advance(n)?;
        self.negative.advance(n)?;
        Ok(())
    }

    fn graph_identity(&self) -> usize {
        let mut id = fold_identity(
            self as *const Self as usize,
            cache_addresses(&self.positive),
        );
        id = fold_identity(id, cache_addresses(&self.negative));
        if let Ok(pos) = self.pos_positions.addresses() {
            id = fold_identity(id, [pos]);
        }
        if let Ok(neg) = self.neg_positions.addresses() {
            id = fold_identity(id, [neg]);
        }
        if let Ok(rope_addr) = storage_address(&self.cfg_rope_pos) {
            id = fold_identity(id, [(rope_addr, rope_addr)]);
        }
        id
    }
}

/// [`StepModel`] adapter driving batched `B=2` CFG `Yue2Lm::decode_cfg_device_step` through
/// `candle-llm`'s [`GraphRunner`].
pub(crate) struct Yue2CfgGraphModel<'a> {
    lm: &'a Yue2Lm,
    device_rope: DeviceRope,
}

impl<'a> Yue2CfgGraphModel<'a> {
    pub(crate) fn new(lm: &'a Yue2Lm) -> candle_llm::error::Result<Self> {
        Ok(Self {
            lm,
            device_rope: lm.device_rope()?,
        })
    }
}

impl StepModel for Yue2CfgGraphModel<'_> {
    type Cache = Yue2CfgGraphCache;

    fn new_cache(&self) -> Yue2CfgGraphCache {
        let mk = || {
            StaticKvCache::new(
                self.lm.config().num_hidden_layers,
                1,
                self.lm.config().num_key_value_heads,
                self.lm.config().head_dim,
                1,
                self.lm.dtype(),
                self.lm.device(),
            )
            .expect("minimum static cache")
        };
        Yue2CfgGraphCache::new(mk(), mk(), self.lm.device()).expect("cfg device positions")
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        match self.lm.cuda_graph_blocker() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    fn device(&self) -> &Device {
        self.lm.device()
    }

    fn vocab_size(&self) -> usize {
        self.lm.config().vocab_size
    }

    fn forward_step(
        &self,
        cache: &mut Yue2CfgGraphCache,
        request: StepRequest<'_>,
    ) -> candle_llm::error::Result<StepOutput> {
        if request.len()? != 1 {
            return Err(candle_llm::error::Error::Msg(format!(
                "Yue2CfgGraphModel expects 1 token per step, got {}",
                request.len()?
            )));
        }
        cache.stage_positions()?;
        let ids = request.tokens.ids(self.lm.device())?;
        let logits = self.lm.decode_cfg_device_step(
            &ids,
            &mut cache.positive,
            &mut cache.negative,
            &cache.pos_positions,
            &cache.neg_positions,
            &cache.cfg_rope_pos,
            &self.device_rope,
        )?;
        Ok(StepOutput {
            logits,
            hidden: None,
        })
    }
}

/// Run one autoregressive decode (see the module docs). `rng` supplies one uniform per stochastic
/// step; a greedy (`temperature == 0`) decode never draws.
pub fn decode_tokens(
    lm: &Yue2Lm,
    request: &DecodeRequest<'_>,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<Decoded> {
    decode_tokens_with_graph_policy(lm, request, CudaGraphPolicy::Auto, None, rng, hooks)
}

/// [`decode_tokens`] with an explicit E11 droppable-rung [`CudaGraphPolicy`] and optional VRAM
/// headroom budget (`OPT-19`, `SW-7446`).
///
/// When CUDA graphs are skipped (optimized composition / `HostStreamed`, off-CUDA, tight budget,
/// explicit `CudaGraphPolicy::Disabled`, or FP8 AR), allocates **zero** CUDA-graph workspace
/// buffers and executes the eager path directly.
pub fn decode_tokens_with_graph_policy(
    lm: &Yue2Lm,
    request: &DecodeRequest<'_>,
    cuda_graphs: CudaGraphPolicy,
    budget_bytes: Option<u64>,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<Decoded> {
    let Hooks {
        cancelled,
        observer,
    } = hooks;
    let sampling = request.sampling;
    if sampling.temperature() == 0.0 {
        candle_audio::execution::no_draws("YuE2 temperature-zero categorical decode is greedy");
    } else {
        candle_audio::execution::require_seed(match request.phase {
            Phase::Abc => "yue2-abc",
            Phase::Semantic => "yue2-semantic",
        });
    }
    candle_audio::execution::runtime(lm.device(), lm.dtype());
    candle_audio::execution::sampling(
        "yue2-ar",
        serde_json::json!({"settings":format!("{sampling:?}"),"guidance_bits":request.guidance.map(|g|g.scale.to_bits()),"legacy_off":request.legacy_off}),
    );
    candle_audio::execution::policy(
        "yue2-ar",
        serde_json::json!({"legacy_off":request.legacy_off,"prefix_tokens":request.prefix.len()}),
    );
    let model_arith = arith_of(lm.dtype())?;
    let score_arith = if request.legacy_off {
        model_arith
    } else {
        Arith::F32
    };
    let budget = sampling.max_tokens() as usize;
    let scale = request.guidance.map_or(1.0, |g| g.scale);
    if !scale.is_finite() {
        return Err(gen_core::Error::Msg(format!(
            "YuE2: guidance scale {scale} is not finite"
        )));
    }
    // Upstream's refusals before prefill: each supplied branch plus the budget must fit the
    // context — nothing is truncated to make a request fit.
    check_generation_budget(
        request.prefix.len(),
        request.guidance.map(|g| g.negative.len()),
        sampling,
        scale,
    )
    .map_err(protocol_error)?;
    let guidance = request.guidance.filter(|g| g.scale != 1.0);
    let cfg_branches = if guidance.is_some() { 2 } else { 1 };
    let max_capacity = request
        .prefix
        .len()
        .max(guidance.map_or(0, |g| g.negative.len()))
        .saturating_add(budget);
    check_cancel(cancelled)?;
    let start = Instant::now();
    let prefill = |ids: &[u32]| -> gen_core::Result<(Vec<f32>, StaticKvCache)> {
        let mut cache = lm.new_cache(ids.len() + budget)?;
        let logits = lm.prefill(ids, &mut cache, || check_cancel(cancelled))?;
        Ok((host_row(&logits)?, cache))
    };
    let (mut conditional, positive, negative) =
        gen_core::with_prompt_encoding(&mut |event| observer.on_prompt_progress(event), || {
            let (conditional, positive) = prefill(request.prefix)?;
            let negative = match guidance {
                Some(g) => {
                    check_cancel(cancelled)?;
                    Some(prefill(g.negative)?)
                }
                None => None,
            };
            Ok::<_, gen_core::Error>((conditional, positive, negative))
        })?;
    let prefill_seconds = start.elapsed().as_secs_f64();

    // Evaluate the E11 droppable-rung plan AFTER prefill (KV caches already allocated) so live
    // CUDA free memory reflects remaining VRAM headroom accurately.
    let graph_plan =
        lm.plan_cuda_graph_decode(max_capacity, cfg_branches, cuda_graphs, budget_bytes);
    candle_audio::execution::policy("yue2-ar-cuda-graph", graph_plan.to_json());

    let end = request.phase.end_token();
    let mut history = Vec::new();
    let mut ended = false;
    let cuda_graph = if graph_plan.engaged() && budget > 1 {
        let _scope = cuda_graphs_scope(Some(true));
        let tally_before = graph_tally();
        if let Some((mut unconditional, neg_cache)) = negative {
            let graph_model = Yue2CfgGraphModel::new(lm).map_err(backend("cuda graph model"))?;
            let mut graph_cache = Yue2CfgGraphCache::new(positive, neg_cache, lm.device())
                .map_err(backend("cuda graph cache"))?;
            let runner = GraphRunner::new(&graph_model);
            for step in 0..budget {
                check_cancel(cancelled)?;
                let logits = match guidance {
                    Some(g) => cfg_mix(&conditional, &unconditional, g.scale, model_arith),
                    None => std::mem::take(&mut conditional),
                };
                observer.on_logits(step, &logits);
                let scores = distribution(
                    &logits,
                    sampling,
                    &history,
                    step,
                    request.phase,
                    score_arith,
                    request.legacy_off,
                );
                let token = next_token(&scores, sampling, score_arith, rng)?;
                observer.on_token(request.phase, token);
                if token == end {
                    ended = true;
                    break;
                }
                history.push(token);
                if step + 1 < budget {
                    let ids = [token as i32];
                    let out = runner
                        .forward_step(&mut graph_cache, StepRequest::last(&ids))
                        .map_err(backend("cuda graph CFG step"))?;
                    let (cond_row, uncond_row) = host_rows(&out.logits)?;
                    conditional = cond_row;
                    unconditional = uncond_row;
                }
            }
            let delta = graph_tally().since(&tally_before);
            let report = DecodeCudaGraphReport {
                engaged: true,
                workspace_bytes: (runner.workspace().total_bytes() as u64)
                    .max(graph_plan.workspace_bytes()),
                captured_graphs: runner.captured_graphs(),
                replayed_steps: delta.replayed,
                eager_steps: delta.eager,
                fallback_reason: runner.refusal().or(delta.fallback_reason),
                skip_reason: None,
            };
            report
        } else {
            let graph_model = Yue2B1GraphModel::new(lm).map_err(backend("cuda graph model"))?;
            let mut graph_cache = Yue2B1GraphCache::new(positive, lm.device())
                .map_err(backend("cuda graph cache"))?;
            let runner = GraphRunner::new(&graph_model);
            for step in 0..budget {
                check_cancel(cancelled)?;
                let logits = std::mem::take(&mut conditional);
                observer.on_logits(step, &logits);
                let scores = distribution(
                    &logits,
                    sampling,
                    &history,
                    step,
                    request.phase,
                    score_arith,
                    request.legacy_off,
                );
                let token = next_token(&scores, sampling, score_arith, rng)?;
                observer.on_token(request.phase, token);
                if token == end {
                    ended = true;
                    break;
                }
                history.push(token);
                if step + 1 < budget {
                    let ids = [token as i32];
                    let out = runner
                        .forward_step(&mut graph_cache, StepRequest::last(&ids))
                        .map_err(backend("cuda graph step"))?;
                    let row = out.logits.squeeze(0).map_err(backend("logits"))?;
                    conditional = host_row(&row)?;
                }
            }
            let delta = graph_tally().since(&tally_before);
            let report = DecodeCudaGraphReport {
                engaged: true,
                workspace_bytes: (runner.workspace().total_bytes() as u64)
                    .max(graph_plan.workspace_bytes()),
                captured_graphs: runner.captured_graphs(),
                replayed_steps: delta.replayed,
                eager_steps: delta.eager,
                fallback_reason: runner.refusal().or(delta.fallback_reason),
                skip_reason: None,
            };
            report
        }
    } else {
        let mut positive = positive;
        let mut negative = negative;
        for step in 0..budget {
            check_cancel(cancelled)?;
            let logits = match (&negative, guidance) {
                (Some((unconditional, _)), Some(g)) => {
                    cfg_mix(&conditional, unconditional, g.scale, model_arith)
                }
                _ => std::mem::take(&mut conditional),
            };
            observer.on_logits(step, &logits);
            let scores = distribution(
                &logits,
                sampling,
                &history,
                step,
                request.phase,
                score_arith,
                request.legacy_off,
            );
            let token = next_token(&scores, sampling, score_arith, rng)?;
            observer.on_token(request.phase, token);
            if token == end {
                ended = true;
                break;
            }
            history.push(token);
            if step + 1 < budget {
                if let Some((unconditional, cache)) = negative.as_mut() {
                    let (cond_row, uncond_row) =
                        host_rows(&lm.decode_cfg(token, &mut positive, cache)?)?;
                    conditional = cond_row;
                    *unconditional = uncond_row;
                } else {
                    conditional = host_row(&lm.decode(token, &mut positive)?)?;
                }
            }
        }
        DecodeCudaGraphReport {
            engaged: false,
            workspace_bytes: 0,
            captured_graphs: 0,
            replayed_steps: 0,
            eager_steps: history.len().saturating_sub(usize::from(!ended)) as u64,
            fallback_reason: None,
            skip_reason: graph_plan.skip_reason(),
        }
    };
    let output_tokens = history.len() + usize::from(ended);
    Ok(Decoded {
        tokens: history,
        ended,
        truncated: !ended,
        output_tokens,
        prefix_tokens: request.prefix.len(),
        cfg_branches,
        prefill_seconds,
        seconds: start.elapsed().as_secs_f64(),
        cuda_graph,
    })
}

/// Upstream's timing record for a decode (`generate_tokens`' `timing`, including CUDA-graph
/// telemetry when engaged).
pub(crate) fn timing_of(decoded: &Decoded) -> Map<String, Value> {
    let mut t = Map::new();
    t.insert("seconds".into(), Value::from(decoded.seconds));
    t.insert(
        "prefill_seconds".into(),
        Value::from(decoded.prefill_seconds),
    );
    t.insert("output_tokens".into(), Value::from(decoded.output_tokens));
    t.insert("content_tokens".into(), Value::from(decoded.tokens.len()));
    t.insert("prefix_tokens".into(), Value::from(decoded.prefix_tokens));
    t.insert("cfg_branches".into(), Value::from(decoded.cfg_branches));
    t.insert("execution".into(), Value::from("candle"));
    t.insert(
        "cuda_graph_engaged".into(),
        Value::from(decoded.cuda_graph.engaged),
    );
    t.insert(
        "cuda_graph_replayed_steps".into(),
        Value::from(decoded.cuda_graph.replayed_steps),
    );
    t.insert(
        "cuda_graph_workspace_bytes".into(),
        Value::from(decoded.cuda_graph.workspace_bytes),
    );
    t
}

/// Sample the score for a [`PlanStep::GenerateAbc`](crate::plan::PlanStep::GenerateAbc): the
/// planner's own prefix (`EOD … ABC_START`) with the ABC phase's controls, then
/// [`AbcPlanning::finish`] with the exact sampled ids (`ABC_END` excluded) and the truncation flag.
pub fn plan_score(
    lm: &Yue2Lm,
    planning: AbcPlanning,
    tokenizer: &Yue2TextTokenizer,
    config: &GenerationConfig,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<(SymbolicPlan, Decoded)> {
    plan_score_with_graph_policy(
        lm,
        planning,
        tokenizer,
        config,
        CudaGraphPolicy::Auto,
        None,
        rng,
        hooks,
    )
}

/// [`plan_score`] with an explicit E11 droppable-rung [`CudaGraphPolicy`] and optional VRAM
/// headroom budget (`OPT-19`).
#[allow(clippy::too_many_arguments)]
pub fn plan_score_with_graph_policy(
    lm: &Yue2Lm,
    planning: AbcPlanning,
    tokenizer: &Yue2TextTokenizer,
    config: &GenerationConfig,
    cuda_graphs: CudaGraphPolicy,
    budget_bytes: Option<u64>,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<(SymbolicPlan, Decoded)> {
    let decoded = decode_tokens_with_graph_policy(
        lm,
        &DecodeRequest {
            phase: Phase::Abc,
            prefix: planning.prefix(),
            sampling: config.abc(),
            guidance: None,
            legacy_off: false,
        },
        cuda_graphs,
        budget_bytes,
        rng,
        hooks,
    )?;
    let plan = planning
        .finish(
            tokenizer,
            decoded.tokens.clone(),
            timing_of(&decoded),
            decoded.truncated,
        )
        .map_err(|e| gen_core::Error::Msg(format!("YuE2 planner: {e}")))?;
    Ok((plan, decoded))
}

/// The semantic stage's codec tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticTokens {
    /// Codec indices `0 .. CODEC_SIZE` (vocabulary id − `CODEC_OFFSET`), the end id excluded.
    pub codes: Vec<u32>,
    /// The raw decode (vocabulary ids, stop/truncation, timing).
    pub decoded: Decoded,
}

/// `ABC_START abc… ABC_END MUSIC_START` — the tail every positive prefix of `plan` ends with (for
/// `cot = off`, the empty score).
fn semantic_tail(plan: &SymbolicPlan) -> Vec<u32> {
    let mut tail = Vec::with_capacity(plan.abc_ids().len() + 3);
    tail.push(ABC_START);
    tail.extend_from_slice(plan.abc_ids());
    tail.extend_from_slice(&[ABC_END, MUSIC_START]);
    tail
}

/// The tail a guidance negative of `plan` ends with: the same exact score for `full | melody`,
/// only `MUSIC_START` for `off`.
fn negative_tail(plan: &SymbolicPlan) -> Vec<u32> {
    match plan.request().cot() {
        CotMode::Off => vec![MUSIC_START],
        CotMode::Full | CotMode::Melody => semantic_tail(plan),
    }
}

/// `EOD`, then a non-empty body of ordinary text ids (`< EOD`), then exactly `tail`.
fn check_framing(branch: &str, prefix: &[u32], tail: &[u32]) -> gen_core::Result<()> {
    let refuse = |what: &str| {
        Err(gen_core::Error::Msg(format!(
            "YuE2 semantic stage: the {branch} prefix {what}"
        )))
    };
    if prefix.first() != Some(&EOD) {
        return refuse("must start with EOD");
    }
    if prefix.len() < 1 + tail.len() || !prefix.ends_with(tail) {
        return refuse("must end with the plan's exact score framing");
    }
    let body = &prefix[1..prefix.len() - tail.len()];
    if body.is_empty() {
        return refuse("has no instruction text between EOD and the score framing");
    }
    if let Some(bad) = body.iter().find(|&&t| t >= EOD) {
        return refuse(&format!(
            "holds id {bad} before the score framing; only ordinary text ids (< EOD) belong there"
        ));
    }
    Ok(())
}

/// Check that `conditioning` is `plan`'s ([`SymbolicPlan::semantic_conditioning`]'s output).
fn check_conditioning<'a>(
    plan: &SymbolicPlan,
    conditioning: &'a SemanticConditioning,
) -> gen_core::Result<Option<Guidance<'a>>> {
    let refuse = |what: String| Err(gen_core::Error::Msg(format!("YuE2 semantic stage: {what}")));
    let cot = plan.request().cot();
    let scale = conditioning.cfg_scale;
    if !(scale.is_finite() && (0.0..=20.0).contains(&scale)) {
        return refuse(format!("cfg_scale {scale} must be finite and in [0, 20]"));
    }
    if scale != plan.request().guidance() {
        return refuse(format!(
            "cfg_scale {scale} is not the plan's guidance {}",
            plan.request().guidance()
        ));
    }
    if conditioning.legacy_off != (cot == CotMode::Off) {
        return refuse("legacy_off must be set exactly for cot = off".into());
    }
    check_framing("positive", &conditioning.positive, &semantic_tail(plan))?;
    if conditioning.positive != plan.prefix() {
        return refuse("the positive prefix is not the plan's exact prefix".into());
    }
    match (&conditioning.negative, scale != 1.0) {
        (Some(negative), true) => {
            check_framing("negative", negative, &negative_tail(plan))?;
            Ok(Some(Guidance { negative, scale }))
        }
        (None, false) => Ok(None),
        (None, true) => refuse("guidance (cfg_scale != 1) requires a negative prefix".into()),
        (Some(_), false) => refuse("a negative prefix without guidance (cfg_scale = 1)".into()),
    }
}

/// Generate the semantic codec tokens for `plan` from its `conditioning` (see the module docs),
/// with the semantic phase's controls. The `cot = off` stage samples with the historical
/// arithmetic (`legacy_off`).
pub fn generate_semantic(
    lm: &Yue2Lm,
    plan: &SymbolicPlan,
    conditioning: &SemanticConditioning,
    config: &GenerationConfig,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<SemanticTokens> {
    generate_semantic_with_graph_policy(
        lm,
        plan,
        conditioning,
        config,
        CudaGraphPolicy::Auto,
        None,
        rng,
        hooks,
    )
}

/// [`generate_semantic`] with an explicit E11 droppable-rung [`CudaGraphPolicy`] and optional VRAM
/// headroom budget (`OPT-19`).
#[allow(clippy::too_many_arguments)]
pub fn generate_semantic_with_graph_policy(
    lm: &Yue2Lm,
    plan: &SymbolicPlan,
    conditioning: &SemanticConditioning,
    config: &GenerationConfig,
    cuda_graphs: CudaGraphPolicy,
    budget_bytes: Option<u64>,
    rng: &mut dyn TokenRng,
    hooks: Hooks<'_>,
) -> gen_core::Result<SemanticTokens> {
    let guidance = check_conditioning(plan, conditioning)?;
    let decoded = decode_tokens_with_graph_policy(
        lm,
        &DecodeRequest {
            phase: Phase::Semantic,
            prefix: &conditioning.positive,
            sampling: config.semantic(),
            guidance,
            legacy_off: conditioning.legacy_off,
        },
        cuda_graphs,
        budget_bytes,
        rng,
        hooks,
    )?;
    let codes = decoded.tokens.iter().map(|&t| t - CODEC_OFFSET).collect();
    Ok(SemanticTokens { codes, decoded })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::model::{synthetic, MotPaths};
    use crate::plan::PlanStep;
    use crate::protocol::{
        SongRequest, SongRequestSpec, CODEC_SIZE, CONTEXT, MUSIC_END, VOCAB_SIZE,
    };
    use crate::sampling::{self, test_sampling};
    use crate::test_fixtures;

    /// Draws from a fixed list (parity tests inject the reference's uniforms).
    pub(crate) struct Uniforms(pub std::collections::VecDeque<f32>);

    impl TokenRng for Uniforms {
        fn next_f32(&mut self) -> f32 {
            self.0.pop_front().expect("injected uniforms exhausted")
        }
    }

    #[derive(Default)]
    struct Record {
        logits: Vec<Vec<f32>>,
        tokens: Vec<u32>,
    }

    impl DecodeObserver for Record {
        fn on_logits(&mut self, _step: usize, logits: &[f32]) {
            self.logits.push(logits.to_vec());
        }
        fn on_token(&mut self, _phase: Phase, token: u32) {
            self.tokens.push(token);
        }
    }

    fn never() -> bool {
        false
    }

    fn greedy(max_tokens: i64) -> Sampling {
        test_sampling(0.0, 0.95, 100, 1.2, 50, 0, max_tokens)
    }

    const PREFIX: [u32; 7] = [EOD, 40, 1234, 99, ABC_START, ABC_END, MUSIC_START];

    fn run(
        lm: &Yue2Lm,
        req: &DecodeRequest<'_>,
        rng: &mut dyn TokenRng,
        cancelled: &dyn Fn() -> bool,
    ) -> (gen_core::Result<Decoded>, Record) {
        let mut rec = Record::default();
        let out = decode_tokens(
            lm,
            req,
            rng,
            Hooks {
                cancelled,
                observer: &mut rec,
            },
        );
        (out, rec)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn budget_exhaustion_is_reported_as_truncation() {
        let lm = synthetic::model(MotPaths::Ar);
        let s = greedy(5);
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: None,
            legacy_off: false,
        };
        let (out, rec) = run(&lm, &req, &mut stage_rng(1), &never);
        let out = out.unwrap();
        assert_eq!(out.tokens.len(), 5);
        assert!(out.truncated && !out.ended);
        assert_eq!(out.output_tokens, 5);
        assert_eq!(rec.tokens, out.tokens);
        assert!(out
            .tokens
            .iter()
            .all(|&t| Phase::Semantic.allows(t) && t != MUSIC_END));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::budget_exhaustion_is_reported_as_truncation");
    }

    /// The end id stops the decode: it is reported to the observer, excluded from the tokens, and
    /// the decode is not truncated. Driven through the real loop with an injected draw that lands
    /// on MUSIC_END's slot of the shaped distribution.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn end_id_stops_and_is_reported_but_not_returned() {
        let lm = synthetic::model(MotPaths::Ar);
        let s = greedy(1);
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: None,
            legacy_off: false,
        };
        let (_, rec) = run(&lm, &req, &mut stage_rng(1), &never);
        let row = &rec.logits[0];
        // Drive the real loop to the end id through an injected draw: a stochastic sampler with
        // top_k large enough to include MUSIC_END, and a uniform that lands on it.
        let stochastic = test_sampling(1.0, 1.0, VOCAB_SIZE.into(), 1.0, 50, 0, 4);
        let probs = sampling::probabilities(
            &distribution(row, &stochastic, &[], 0, Phase::Semantic, Arith::F32, false),
            Arith::F32,
        );
        let total: f64 = probs.iter().map(|&p| p as f64).sum();
        let below: f64 = probs[..MUSIC_END as usize].iter().map(|&p| p as f64).sum();
        let u = ((below + probs[MUSIC_END as usize] as f64 / 2.0) / total) as f32;
        let req = DecodeRequest {
            sampling: &stochastic,
            ..req
        };
        let (out, rec) = run(&lm, &req, &mut Uniforms([u].into()), &never);
        let out = out.unwrap();
        assert_eq!(
            rec.tokens,
            vec![MUSIC_END],
            "end id reported to the observer"
        );
        assert!(out.tokens.is_empty() && out.ended && !out.truncated);
        assert_eq!(out.output_tokens, 1);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::end_id_stops_and_is_reported_but_not_returned");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn min_tokens_bars_the_end_id_in_the_real_loop() {
        let lm = synthetic::model(MotPaths::Ar);
        let s = test_sampling(1.0, 1.0, VOCAB_SIZE.into(), 1.0, 50, 3, 3);
        // Uniform 0.999999 lands past the codec range (on MUSIC_END's slot if it had mass).
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: None,
            legacy_off: false,
        };
        let (out, _) = run(
            &lm,
            &req,
            &mut Uniforms([0.0, 0.5, 0.999_999].into()),
            &never,
        );
        let out = out.unwrap();
        assert_eq!(out.tokens.len(), 3);
        assert!(out.tokens.iter().all(|&t| t != MUSIC_END));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::min_tokens_bars_the_end_id_in_the_real_loop");
    }

    #[test]
    fn context_budget_is_refused_not_truncated() {
        let lm = synthetic::model(MotPaths::Ar);
        let long = vec![5u32; CONTEXT - 3];
        let s = greedy(4);
        let req = DecodeRequest {
            phase: Phase::Abc,
            prefix: &long,
            sampling: &s,
            guidance: None,
            legacy_off: false,
        };
        let (out, rec) = run(&lm, &req, &mut stage_rng(1), &never);
        let err = out.unwrap_err().to_string();
        assert!(err.contains("nothing is truncated implicitly"), "{err}");
        assert!(rec.tokens.is_empty(), "nothing ran");
        let neg = vec![5u32; CONTEXT];
        let req = DecodeRequest {
            prefix: &PREFIX,
            guidance: Some(Guidance {
                negative: &neg,
                scale: 1.5,
            }),
            ..req
        };
        let err = run(&lm, &req, &mut stage_rng(1), &never)
            .0
            .unwrap_err()
            .to_string();
        assert!(err.contains("negative prefix"), "{err}");
    }

    /// Cancellation is observed before the prefill and at every step boundary: tripping it after
    /// the second token ends the decode before a third token, with the typed error.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cancellation_is_observed_at_bounded_boundaries() {
        let lm = synthetic::model(MotPaths::Ar);
        let s = greedy(50);
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: Some(Guidance {
                negative: &[EOD, 77, MUSIC_START],
                scale: 1.5,
            }),
            legacy_off: false,
        };
        let (out, rec) = run(&lm, &req, &mut stage_rng(1), &|| true);
        assert!(matches!(out, Err(gen_core::Error::Canceled)));
        assert!(rec.logits.is_empty(), "cancelled before the prefill");

        let polls = Cell::new(0usize);
        let tokens = Cell::new(0usize);
        struct Count<'a>(&'a Cell<usize>);
        impl DecodeObserver for Count<'_> {
            fn on_token(&mut self, _: Phase, _: u32) {
                self.0.set(self.0.get() + 1);
            }
        }
        let cancel_after_two = || {
            polls.set(polls.get() + 1);
            tokens.get() >= 2
        };
        let out = decode_tokens(
            &lm,
            &req,
            &mut stage_rng(1),
            Hooks {
                cancelled: &cancel_after_two,
                observer: &mut Count(&tokens),
            },
        );
        assert!(matches!(out, Err(gen_core::Error::Canceled)));
        assert_eq!(tokens.get(), 2, "no token after the flag tripped");
        // before-prefill + positive chunk + before-negative + negative chunk + 3 step checks.
        assert_eq!(polls.get(), 7);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::cancellation_is_observed_at_bounded_boundaries");
    }

    /// Guidance runs the negative branch and mixes it in; scale 1 runs one branch and samples the
    /// conditional row unchanged.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn guidance_mixes_the_negative_branch() {
        let lm = synthetic::model(MotPaths::Ar);
        let s = greedy(3);
        let negative = [EOD, 77, 78, ABC_START, ABC_END, MUSIC_START];
        let plain = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: None,
            legacy_off: false,
        };
        let (a, ra) = run(&lm, &plain, &mut stage_rng(1), &never);
        let one = DecodeRequest {
            guidance: Some(Guidance {
                negative: &negative,
                scale: 1.0,
            }),
            ..plain
        };
        let (b, rb) = run(&lm, &one, &mut stage_rng(1), &never);
        assert_eq!(a.as_ref().unwrap().cfg_branches, 1);
        assert_eq!(b.as_ref().unwrap().cfg_branches, 1);
        assert_eq!(ra.logits, rb.logits);
        let cfg = DecodeRequest {
            guidance: Some(Guidance {
                negative: &negative,
                scale: 3.0,
            }),
            ..plain
        };
        let (c, rc) = run(&lm, &cfg, &mut stage_rng(1), &never);
        assert_eq!(c.unwrap().cfg_branches, 2);
        // Step 0: mixed = uncond + 3 (cond − uncond) with uncond from the negative prefill.
        let mut neg_cache = lm.new_cache(negative.len() + 3).unwrap();
        let uncond = host_row(&lm.prefill(&negative, &mut neg_cache, || Ok(())).unwrap()).unwrap();
        let want = cfg_mix(&ra.logits[0], &uncond, 3.0, Arith::F32);
        assert_eq!(rc.logits[0], want);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::guidance_mixes_the_negative_branch"
        );
    }

    fn tok() -> &'static Yue2TextTokenizer {
        test_fixtures::synthetic()
    }

    fn request(cot: CotMode, abc: Option<&str>, cfg_scale: Option<f64>) -> SongRequest {
        let mut spec = SongRequestSpec::new("warm piano pop, 88 BPM", "[Verse]\nNeon fades\n");
        spec.cot = cot;
        spec.abc = abc.map(str::to_string);
        spec.cfg_scale = cfg_scale;
        SongRequest::new(spec).unwrap()
    }

    fn ready(request: SongRequest) -> SymbolicPlan {
        match SymbolicPlan::prepare(request, tok()).unwrap() {
            PlanStep::Ready(plan) => plan,
            PlanStep::GenerateAbc(_) => panic!("expected a ready plan"),
        }
    }

    const SCORE: &str = "X:1\nL:1/16\nK:C\nV: Vocal\nE2G2A2G2|\n";

    fn config(semantic: Sampling) -> GenerationConfig {
        GenerationConfig::new(test_sampling(0.0, 0.9, 30, 1.005, 100, 0, 4), semantic, 32).unwrap()
    }

    fn semantic(
        lm: &Yue2Lm,
        plan: &SymbolicPlan,
        conditioning: &SemanticConditioning,
        config: &GenerationConfig,
    ) -> gen_core::Result<SemanticTokens> {
        generate_semantic(
            lm,
            plan,
            conditioning,
            config,
            &mut stage_rng(1),
            Hooks {
                cancelled: &never,
                observer: &mut (),
            },
        )
    }

    /// `ids` with `id` inserted at `at`.
    fn with(ids: &[u32], at: usize, id: u32) -> Vec<u32> {
        let mut v = ids.to_vec();
        v.insert(at, id);
        v
    }

    fn refused(result: gen_core::Result<SemanticTokens>, needle: &str, what: &str) {
        match result {
            Ok(_) => panic!("accepted {what}"),
            Err(e) => assert!(e.to_string().contains(needle), "{what}: {e}"),
        }
    }

    /// The semantic stage takes exactly the plan's conditioning: under guidance the negative must
    /// carry the plan's exact score; between `EOD` and the framing both prefixes hold ordinary text
    /// ids only; and scale, legacy flag and positive prefix must be the plan's.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn semantic_guidance_requires_the_exact_planned_score() {
        let lm = synthetic::model(MotPaths::Ar);
        let cfg = config(greedy(2));
        let plan = ready(request(CotMode::Full, Some(SCORE), Some(1.5)));
        let good = plan.semantic_conditioning(tok(), cfg.semantic()).unwrap();
        let ok = semantic(&lm, &plan, &good, &cfg).unwrap();
        assert_eq!(ok.decoded.cfg_branches, 2);
        assert!(ok.codes.iter().all(|&c| c < CODEC_SIZE));

        let neg = good.negative.clone().unwrap();
        let tail = semantic_tail(&plan);
        let body = &neg[1..neg.len() - tail.len()];
        let n = plan.abc_ids().len();
        let negative = |ids: Vec<u32>| SemanticConditioning {
            negative: Some(ids),
            ..good.clone()
        };
        let mut other_score = neg.clone();
        other_score[neg.len() - 3] += 1;
        let mut short_score = neg.clone();
        short_score.remove(neg.len() - 3);
        let mut no_score = vec![EOD];
        no_score.extend_from_slice(body);
        no_score.push(MUSIC_START);
        for (ids, needle, what) in [
            (no_score, "framing", "a negative without the score"),
            (other_score, "framing", "a negative with a different score"),
            (short_score, "framing", "a negative with a truncated score"),
            (neg[1..].to_vec(), "EOD", "a negative without EOD"),
            (
                with(&neg, 1, ABC_START),
                "ordinary",
                "score framing inside the negative body",
            ),
            (
                with(&neg, 2, MUSIC_START),
                "ordinary",
                "a stray MUSIC_START in the negative body",
            ),
        ] {
            refused(semantic(&lm, &plan, &negative(ids), &cfg), needle, what);
        }
        assert!(n > 0);

        let positive = |ids: Vec<u32>| SemanticConditioning {
            positive: ids,
            ..good.clone()
        };
        let mut other_text = good.positive.clone();
        other_text[1] = (other_text[1] + 1) % EOD;
        for (cond, needle, what) in [
            (
                positive(with(&good.positive, 1, ABC_END)),
                "ordinary",
                "a special id in the positive body",
            ),
            (
                positive(other_text),
                "exact prefix",
                "another request's positive prefix",
            ),
            (
                SemanticConditioning {
                    negative: None,
                    ..good.clone()
                },
                "requires a negative",
                "guidance without a negative",
            ),
            (
                SemanticConditioning {
                    cfg_scale: 2.0,
                    ..good.clone()
                },
                "guidance",
                "a scale that is not the plan's",
            ),
            (
                SemanticConditioning {
                    cfg_scale: f64::NAN,
                    ..good.clone()
                },
                "finite",
                "a NaN scale",
            ),
            (
                SemanticConditioning {
                    legacy_off: true,
                    ..good.clone()
                },
                "legacy_off",
                "legacy arithmetic outside cot = off",
            ),
        ] {
            refused(semantic(&lm, &plan, &cond, &cfg), needle, what);
        }

        // Without guidance: one branch, and a stray negative is refused.
        let plain = ready(request(CotMode::Full, Some(SCORE), None));
        let cond = plain.semantic_conditioning(tok(), cfg.semantic()).unwrap();
        assert!(cond.negative.is_none());
        assert_eq!(
            semantic(&lm, &plain, &cond, &cfg)
                .unwrap()
                .decoded
                .cfg_branches,
            1
        );
        let stray = SemanticConditioning {
            negative: Some(neg),
            ..cond
        };
        refused(
            semantic(&lm, &plain, &stray, &cfg),
            "without guidance",
            "a negative at scale 1",
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::semantic_guidance_requires_the_exact_planned_score");
    }

    /// The `cot = off` semantic stage samples with the historical arithmetic (top-p keeps three),
    /// the planned modes with the standard one (keeps one): with a vanishing `top_p` and a draw
    /// near 1, only the legacy rule can return anything but the top-1 id.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn off_semantic_stage_uses_the_legacy_sampler() {
        let lm = synthetic::model(MotPaths::Ar);
        let cfg = config(test_sampling(1.0, 1e-6, 100, 1.0, 1, 0, 1));
        let stage = |plan: &SymbolicPlan| {
            let cond = plan.semantic_conditioning(tok(), cfg.semantic()).unwrap();
            generate_semantic(
                &lm,
                plan,
                &cond,
                &cfg,
                &mut Uniforms([0.999].into()),
                Hooks {
                    cancelled: &never,
                    observer: &mut (),
                },
            )
            .unwrap()
            .decoded
            .tokens
        };
        let direct = |prefix: &[u32], legacy_off: bool| {
            let req = DecodeRequest {
                phase: Phase::Semantic,
                prefix,
                sampling: cfg.semantic(),
                guidance: None,
                legacy_off,
            };
            run(&lm, &req, &mut Uniforms([0.999].into()), &never)
                .0
                .unwrap()
                .tokens
        };
        let off = ready(request(CotMode::Off, None, Some(1.0)));
        assert_ne!(
            direct(off.prefix(), true),
            direct(off.prefix(), false),
            "the two rules must differ here"
        );
        assert_eq!(stage(&off), direct(off.prefix(), true));
        let full = ready(request(CotMode::Full, Some(SCORE), None));
        assert_eq!(stage(&full), direct(full.prefix(), false));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::off_semantic_stage_uses_the_legacy_sampler");
    }

    /// `cot = off` guidance is instruction-only: its negative is `EOD`, ordinary instruction ids and
    /// `MUSIC_START` — no score framing and no stray specials anywhere.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn off_mode_negative_is_instruction_only() {
        let lm = synthetic::model(MotPaths::Ar);
        let cfg = config(greedy(2));
        let plan = ready(request(CotMode::Off, None, None));
        let good = plan.semantic_conditioning(tok(), cfg.semantic()).unwrap();
        assert_eq!(good.cfg_scale, CotMode::Off.default_guidance());
        let ok = semantic(&lm, &plan, &good, &cfg).unwrap();
        assert_eq!(ok.decoded.cfg_branches, 2, "off defaults to guidance 1.01");
        let neg = good.negative.clone().unwrap();
        let last = neg.len() - 1;
        let negative = |ids: Vec<u32>| SemanticConditioning {
            negative: Some(ids),
            ..good.clone()
        };
        let mut framed = neg[..last].to_vec();
        framed.extend_from_slice(&[ABC_START, ABC_END, MUSIC_START]);
        for (ids, needle, what) in [
            (framed, "ordinary", "score framing in an off negative"),
            (
                with(&neg, last, ABC_END),
                "ordinary",
                "a stray ABC_END in an off negative",
            ),
            (
                with(&neg, 1, MUSIC_START),
                "ordinary",
                "a stray MUSIC_START in an off negative",
            ),
            (neg[1..].to_vec(), "EOD", "an off negative without EOD"),
            (
                vec![EOD, MUSIC_START],
                "instruction",
                "an off negative without instruction",
            ),
        ] {
            refused(semantic(&lm, &plan, &negative(ids), &cfg), needle, what);
        }
        let special = SemanticConditioning {
            positive: with(&good.positive, 1, MUSIC_END),
            ..good.clone()
        };
        refused(
            semantic(&lm, &plan, &special, &cfg),
            "ordinary",
            "a special id in an off positive body",
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::off_mode_negative_is_instruction_only");
    }

    /// The whole symbolic path on the synthetic model, for every `cot`:
    /// [`SymbolicPlan::prepare`] → [`plan_score`] (sampling the planner's own prefix) →
    /// [`AbcPlanning::finish`] → [`SymbolicPlan::semantic_conditioning`] → [`generate_semantic`].
    ///
    /// The ABC stage draws with `u = 0` over the whole allowed range (the lowest id with mass,
    /// id 0), so the planned ids stay inside the committed test tokenizer's partial rank table,
    /// which `finish` decodes; that the planner sampled `planning.prefix()` is shown by its logits
    /// rows equalling a direct decode of that prefix.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn symbolic_plan_drives_both_stages_end_to_end() {
        let lm = synthetic::model(MotPaths::Ar);
        let abc_steps = 4;
        let cfg = GenerationConfig::new(
            test_sampling(1.0, 1.0, VOCAB_SIZE.into(), 1.0, 1, 0, abc_steps),
            test_sampling(0.0, 0.95, 100, 1.2, 50, 3, 3),
            32,
        )
        .unwrap();
        let zeros = || Uniforms(vec![0.0; abc_steps as usize].into());
        for (cot, cfg_scale, branches) in [
            (CotMode::Full, None, 1),
            (CotMode::Melody, Some(1.5), 2),
            (CotMode::Off, None, 2),
        ] {
            let plan = match SymbolicPlan::prepare(request(cot, None, cfg_scale), tok()).unwrap() {
                PlanStep::GenerateAbc(planning) => {
                    let prefix = planning.prefix().to_vec();
                    assert_eq!(prefix.last(), Some(&ABC_START));
                    let direct_req = DecodeRequest {
                        phase: Phase::Abc,
                        prefix: &prefix,
                        sampling: cfg.abc(),
                        guidance: None,
                        legacy_off: false,
                    };
                    let (direct, direct_rows) = run(&lm, &direct_req, &mut zeros(), &never);
                    let mut rows = Record::default();
                    let (plan, decoded) = plan_score(
                        &lm,
                        planning,
                        tok(),
                        &cfg,
                        &mut zeros(),
                        Hooks {
                            cancelled: &never,
                            observer: &mut rows,
                        },
                    )
                    .unwrap();
                    assert_eq!(decoded.prefix_tokens, prefix.len());
                    assert_eq!(rows.logits, direct_rows.logits, "{cot:?}: planner prefix");
                    assert_eq!(decoded.tokens, direct.unwrap().tokens);
                    assert_eq!(decoded.tokens.len(), abc_steps as usize);
                    assert_eq!(plan.abc_ids(), &decoded.tokens[..]);
                    assert_eq!(plan.truncated(), decoded.truncated);
                    assert!(plan.truncated());
                    assert_eq!(
                        plan.timing()["output_tokens"],
                        Value::from(decoded.output_tokens)
                    );
                    plan
                }
                PlanStep::Ready(plan) => {
                    assert_eq!(cot, CotMode::Off);
                    plan
                }
            };
            assert!(plan.prefix().ends_with(&semantic_tail(&plan)));
            let cond = plan.semantic_conditioning(tok(), cfg.semantic()).unwrap();
            let out = semantic(&lm, &plan, &cond, &cfg).unwrap();
            assert_eq!(out.decoded.cfg_branches, branches, "{cot:?}");
            assert_eq!(out.decoded.prefix_tokens, plan.prefix().len());
            assert_eq!(out.codes.len(), 3);
            assert!(out.decoded.truncated);
            assert!(out.codes.iter().all(|&c| c < CODEC_SIZE));
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::symbolic_plan_drives_both_stages_end_to_end");
    }

    #[test]
    fn host_rows_splits_batched_logits_and_checks_finiteness() {
        use candle_audio::candle_core::{Device, Tensor};

        let paired = Tensor::from_vec(
            vec![1.0f32, -2.5, 3.25, 0.0, -4.0, 5.5, 0.5, 9.0],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let (cond, uncond) = host_rows(&paired).unwrap();
        assert_eq!(cond, vec![1.0, -2.5, 3.25, 0.0]);
        assert_eq!(uncond, vec![-4.0, 5.5, 0.5, 9.0]);
        assert_eq!(
            cond,
            host_row(&paired.narrow(0, 0, 1).unwrap().flatten_all().unwrap()).unwrap()
        );
        assert_eq!(
            uncond,
            host_row(&paired.narrow(0, 1, 1).unwrap().flatten_all().unwrap()).unwrap()
        );

        let wrong_batch = Tensor::zeros((1, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(host_rows(&wrong_batch).is_err());

        let nan_pos = Tensor::from_vec(
            vec![1.0f32, f32::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let err = host_rows(&nan_pos).unwrap_err().to_string();
        assert!(err.contains("at id 1"), "{err}");

        let inf_neg = Tensor::from_vec(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, f32::INFINITY, 8.0],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let err = host_rows(&inf_neg).unwrap_err().to_string();
        assert!(err.contains("at id 2"), "{err}");
    }

    /// `decode_tokens` under CFG runs batched `[2, 1, H]` decode steps reusing the two existing
    /// `positive` / `negative` caches and matches an explicit sequential `2×B=1` decode loop in
    /// tokens and logits while halving AR projection calls per decode step. Non-CFG (`None` or
    /// `scale == 1.0`) keeps single-branch `B=1` execution unchanged.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cfg_decode_tokens_matches_sequential_two_branch_reference() {
        let lm = synthetic::model(MotPaths::Ar);
        let projs_per_forward = 7 * lm.config().num_hidden_layers + 1;
        let budget = 5usize;
        let sampling = greedy(budget as i64);
        let negative = [EOD, 77, 78, MUSIC_START];
        let scale = 2.5f64;

        // Batched production path via `decode_tokens`.
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &sampling,
            guidance: Some(Guidance {
                negative: &negative,
                scale,
            }),
            legacy_off: false,
        };
        let proj_before = crate::model::ar_proj_call_count();
        let (decoded, rec) = run(&lm, &req, &mut stage_rng(1), &never);
        let batched_projs = crate::model::ar_proj_call_count() - proj_before;
        let decoded = decoded.unwrap();
        assert_eq!(decoded.cfg_branches, 2);
        assert_eq!(decoded.tokens.len(), budget);
        // 2 prefills (pos + neg) + (budget - 1) single batched CFG decode steps.
        assert_eq!(
            batched_projs,
            (2 + (budget - 1)) * projs_per_forward,
            "CFG decode_tokens must run one batched AR forward per decode step"
        );

        // Explicit sequential 2xB=1 reference loop.
        let mut pos_cache = lm.new_cache(PREFIX.len() + budget).unwrap();
        let mut neg_cache = lm.new_cache(negative.len() + budget).unwrap();
        let mut cond = host_row(&lm.prefill(&PREFIX, &mut pos_cache, || Ok(())).unwrap()).unwrap();
        let mut uncond =
            host_row(&lm.prefill(&negative, &mut neg_cache, || Ok(())).unwrap()).unwrap();
        let mut ref_history = Vec::new();
        let mut ref_logits = Vec::new();
        let mut rng = stage_rng(1);
        let end = Phase::Semantic.end_token();
        for step in 0..budget {
            let mixed = cfg_mix(&cond, &uncond, scale, Arith::F32);
            ref_logits.push(mixed.clone());
            let scores = distribution(
                &mixed,
                &sampling,
                &ref_history,
                step,
                Phase::Semantic,
                Arith::F32,
                false,
            );
            let tok = next_token(&scores, &sampling, Arith::F32, &mut rng).unwrap();
            if tok == end {
                break;
            }
            ref_history.push(tok);
            if step + 1 < budget {
                cond = host_row(&lm.decode(tok, &mut pos_cache).unwrap()).unwrap();
                uncond = host_row(&lm.decode(tok, &mut neg_cache).unwrap()).unwrap();
            }
        }

        assert_eq!(decoded.tokens, ref_history);
        assert_eq!(rec.logits.len(), ref_logits.len());
        for (step, (got, want)) in rec.logits.iter().zip(&ref_logits).enumerate() {
            let max_diff = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "step {step} CFG-mixed logits diverged: max |Δ| = {max_diff}"
            );
        }

        // Non-CFG (guidance = None and scale = 1.0) stays single-branch B=1.
        for guidance in [
            None,
            Some(Guidance {
                negative: &negative,
                scale: 1.0,
            }),
        ] {
            let plain = DecodeRequest { guidance, ..req };
            let before = crate::model::ar_proj_call_count();
            let (out, _) = run(&lm, &plain, &mut stage_rng(1), &never);
            let used = crate::model::ar_proj_call_count() - before;
            let out = out.unwrap();
            assert_eq!(out.cfg_branches, 1);
            assert_eq!(used, (1 + (budget - 1)) * projs_per_forward);
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::cfg_decode_tokens_matches_sequential_two_branch_reference"
        );
    }

    /// OPT-19 (SW-7446) weights-free contract test: `Yue2B1GraphCache` and `Yue2CfgGraphCache`
    /// maintain consistent lengths, rollbacks, replay advances, stable graph identities, and
    /// capacity bounds, and `DecodeCudaGraphReport::skipped` reports zero workspace bytes.
    #[test]
    fn cuda_graph_cache_adapters_support_rollback_replay_advance_and_identity() {
        use candle_audio::cuda_graph::{CudaGraphPlanRequest, CudaGraphSkipReason};
        use candle_llm::primitives::DecodeCache;

        let lm = synthetic::model(MotPaths::Ar);
        let b1_raw = lm.new_cache(12).unwrap();
        let mut b1 = Yue2B1GraphCache::new(b1_raw, lm.device()).unwrap();
        let id_b1 = b1.graph_identity();
        assert_eq!(b1.len(), 0);
        b1.stage_positions().unwrap();
        b1.replay_advance(4).unwrap();
        assert_eq!(b1.len(), 4);
        b1.rollback_to(2).unwrap();
        assert_eq!(b1.len(), 2);
        assert_eq!(b1.graph_identity(), id_b1);
        assert!(b1.replay_advance(11).is_err(), "capacity overflow refused");
        b1.reset();
        assert_eq!(b1.len(), 0);

        let pos = lm.new_cache(12).unwrap();
        let neg = lm.new_cache(8).unwrap();
        let mut cfg = Yue2CfgGraphCache::new(pos, neg, lm.device()).unwrap();
        let id_cfg = cfg.graph_identity();
        // Simulate unequal pos/neg prefill lengths (`positive = 5`, `negative = 3`).
        cfg.positive.advance(5).unwrap();
        cfg.negative.advance(3).unwrap();
        assert_eq!(cfg.len(), 5);
        cfg.stage_positions().unwrap();
        cfg.replay_advance(2).unwrap();
        assert_eq!(cfg.positive.offset(), 7);
        assert_eq!(cfg.negative.offset(), 5);
        cfg.rollback_to(5).unwrap();
        assert_eq!(cfg.positive.offset(), 5);
        assert_eq!(cfg.negative.offset(), 3);
        assert_eq!(cfg.graph_identity(), id_cfg);
        assert!(
            cfg.replay_advance(6).is_err(),
            "negative branch capacity overflow refused"
        );
        cfg.reset();
        assert_eq!(cfg.positive.offset(), 0);
        assert_eq!(cfg.negative.offset(), 0);

        let plan = candle_audio::cuda_graph::plan_cuda_graph_decode(&CudaGraphPlanRequest {
            policy: CudaGraphPolicy::Disabled,
            on_cuda: true,
            optimized_composition: false,
            process_switch_enabled: true,
            model_blocker: None,
            available_budget_bytes: Some(512 * 1024 * 1024),
            geometry: lm.cuda_graph_geometry(64, 2),
        });
        assert!(!plan.engaged());
        assert_eq!(plan.workspace_bytes(), 0);
        assert_eq!(
            plan.skip_reason(),
            Some(CudaGraphSkipReason::ExplicitlyDisabled)
        );
    }

    /// OPT-19 (SW-7446) AC1/AC2 portable synthetic parity proof: `Yue2B1GraphModel` and
    /// `Yue2CfgGraphModel` driven through `candle-llm`'s `GraphRunner` (exercising
    /// `decode_device_step`, `decode_cfg_device_step`, `DevicePositions`, `DeviceRope`, and
    /// `GraphRunner` eager fallback on CPU) match eager `decode` / `decode_cfg` logits within
    /// float tolerance, and `decode_tokens_with_graph_policy` reports zero graph workspace bytes
    /// on CPU and under `HostStreamed`.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_graph_device_step_b1_and_batched_cfg_match_eager_logits() {
        use crate::model::LayerResidency;
        use candle_audio::candle_core::DType;

        let lm = synthetic::model(MotPaths::Ar);
        let steps = 4usize;
        let negative = [10u32, 11, 12];
        let step_tokens = [42u32, 43, 44, 45];

        // 1. B=1: `Yue2B1GraphModel` + `GraphRunner` vs eager `Yue2Lm::decode`.
        let mut eager_b1 = lm.new_cache(PREFIX.len() + steps + 1).unwrap();
        let mut graph_b1_inner = lm.new_cache(PREFIX.len() + steps + 1).unwrap();
        let _ = lm.prefill(&PREFIX, &mut eager_b1, || Ok(())).unwrap();
        let _ = lm.prefill(&PREFIX, &mut graph_b1_inner, || Ok(())).unwrap();
        let mut graph_b1 = Yue2B1GraphCache::new(graph_b1_inner, lm.device()).unwrap();
        let b1_model = Yue2B1GraphModel {
            lm: &lm,
            device_rope: lm.device_rope().unwrap(),
        };
        let b1_runner = GraphRunner::new(&b1_model);
        for (i, &tok) in step_tokens.iter().enumerate() {
            let want = host_row(&lm.decode(tok, &mut eager_b1).unwrap()).unwrap();
            let got = host_row(
                &b1_runner
                    .forward_step(&mut graph_b1, StepRequest::last(&[tok as i32]))
                    .unwrap()
                    .logits
                    .squeeze(0)
                    .unwrap(),
            )
            .unwrap();
            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "B=1 step {i} device-step logits diverged from eager: max |Δ| = {max_diff}"
            );
        }

        // 2. B=2 CFG: `Yue2CfgGraphModel` + `GraphRunner` vs eager `Yue2Lm::decode_cfg`.
        let mut eager_pos = lm.new_cache(PREFIX.len() + steps + 1).unwrap();
        let mut eager_neg = lm.new_cache(negative.len() + steps + 1).unwrap();
        let mut g_pos = lm.new_cache(PREFIX.len() + steps + 1).unwrap();
        let mut g_neg = lm.new_cache(negative.len() + steps + 1).unwrap();
        let _ = lm.prefill(&PREFIX, &mut eager_pos, || Ok(())).unwrap();
        let _ = lm.prefill(&negative, &mut eager_neg, || Ok(())).unwrap();
        let _ = lm.prefill(&PREFIX, &mut g_pos, || Ok(())).unwrap();
        let _ = lm.prefill(&negative, &mut g_neg, || Ok(())).unwrap();
        let mut graph_cfg = Yue2CfgGraphCache::new(g_pos, g_neg, lm.device()).unwrap();
        let cfg_model = Yue2CfgGraphModel {
            lm: &lm,
            device_rope: lm.device_rope().unwrap(),
        };
        let cfg_runner = GraphRunner::new(&cfg_model);
        for (i, &tok) in step_tokens.iter().enumerate() {
            let want_rows = lm.decode_cfg(tok, &mut eager_pos, &mut eager_neg).unwrap();
            let (want_pos, want_neg) = host_rows(&want_rows).unwrap();
            let out = cfg_runner
                .forward_step(&mut graph_cfg, StepRequest::last(&[tok as i32]))
                .unwrap()
                .logits;
            let (got_pos, got_neg) = host_rows(&out).unwrap();
            for (branch, want, got) in [("pos", &want_pos, &got_pos), ("neg", &want_neg, &got_neg)]
            {
                let max_diff = want
                    .iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "B=2 CFG step {i} {branch} device-step logits diverged from eager: max |Δ| = {max_diff}"
                );
            }
        }

        // 3. End-to-end `decode_tokens_with_graph_policy`: off-CUDA and HostStreamed skip with
        //    zero workspace bytes and identical tokens.
        let s = greedy(4);
        let req = DecodeRequest {
            phase: Phase::Semantic,
            prefix: &PREFIX,
            sampling: &s,
            guidance: Some(Guidance {
                negative: &negative,
                scale: 1.5,
            }),
            legacy_off: false,
        };
        let mut noop = ();
        let auto_out = decode_tokens_with_graph_policy(
            &lm,
            &req,
            CudaGraphPolicy::Auto,
            None,
            &mut stage_rng(7),
            Hooks {
                cancelled: &never,
                observer: &mut noop,
            },
        )
        .unwrap();
        let disabled_out = decode_tokens_with_graph_policy(
            &lm,
            &req,
            CudaGraphPolicy::Disabled,
            None,
            &mut stage_rng(7),
            Hooks {
                cancelled: &never,
                observer: &mut noop,
            },
        )
        .unwrap();
        assert_eq!(auto_out.tokens, disabled_out.tokens);
        assert!(!auto_out.cuda_graph.engaged);
        assert_eq!(auto_out.cuda_graph.workspace_bytes, 0);
        assert_eq!(auto_out.cuda_graph.captured_graphs, 0);

        let streamed = synthetic::model_on_with_residency(
            MotPaths::Ar,
            &candle_audio::candle_core::Device::Cpu,
            DType::F32,
            LayerResidency::SINGLE_LAYER,
        );
        let streamed_out = decode_tokens_with_graph_policy(
            &streamed,
            &req,
            CudaGraphPolicy::Auto,
            None,
            &mut stage_rng(7),
            Hooks {
                cancelled: &never,
                observer: &mut noop,
            },
        )
        .unwrap();
        assert_eq!(streamed_out.tokens, disabled_out.tokens);
        assert!(!streamed_out.cuda_graph.engaged);
        assert_eq!(streamed_out.cuda_graph.workspace_bytes, 0);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::cuda_graph_device_step_b1_and_batched_cfg_match_eager_logits"
        );
    }

    /// OPT-19 (SW-7446) AC1/AC2 CUDA capture & replay proof: captures and replays synthetic B=1
    /// and batched B=2 CFG AR steps on an own-stream CUDA device matching eager logits/tokens, and
    /// skips cleanly with zero workspace bytes under tight budget and `HostStreamed`.
    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use crate::model::LayerResidency;
        use candle_audio::candle_core::DType;

        #[test]
        #[ignore = "model inference; explicit model-proof workflow"]
        fn cuda_graph_capture_and_replay_b1_and_cfg_match_eager_on_cuda() {
            let _scope = candle_llm::decode::cuda_graphs_scope(Some(true));
            let device = candle_llm::select_device().expect("CUDA own-stream device");
            assert!(device.is_cuda(), "expected CUDA device, got {device:?}");

            let lm = synthetic::model_on(MotPaths::Ar, &device, DType::BF16);
            let s = greedy(6);
            let negative = [10u32, 11, 12];

            for (label, guidance) in [
                ("b1", None),
                (
                    "cfg_b2",
                    Some(Guidance {
                        negative: &negative,
                        scale: 1.5,
                    }),
                ),
            ] {
                let req = DecodeRequest {
                    phase: Phase::Semantic,
                    prefix: &PREFIX,
                    sampling: &s,
                    guidance,
                    legacy_off: false,
                };
                let mut eager_rec = Record::default();
                let eager = decode_tokens_with_graph_policy(
                    &lm,
                    &req,
                    CudaGraphPolicy::Disabled,
                    None,
                    &mut stage_rng(11),
                    Hooks {
                        cancelled: &never,
                        observer: &mut eager_rec,
                    },
                )
                .unwrap();
                assert!(!eager.cuda_graph.engaged, "{label}");
                assert_eq!(eager.cuda_graph.workspace_bytes, 0, "{label}");

                let mut graph_rec = Record::default();
                let graphed = decode_tokens_with_graph_policy(
                    &lm,
                    &req,
                    CudaGraphPolicy::Auto,
                    Some(512 * 1024 * 1024),
                    &mut stage_rng(11),
                    Hooks {
                        cancelled: &never,
                        observer: &mut graph_rec,
                    },
                )
                .unwrap();
                assert!(
                    graphed.cuda_graph.engaged,
                    "{label}: {:#?}",
                    graphed.cuda_graph
                );
                assert!(
                    graphed.cuda_graph.captured_graphs >= 1,
                    "{label}: expected >= 1 captured graph, got {:?}",
                    graphed.cuda_graph
                );
                assert!(
                    graphed.cuda_graph.replayed_steps > 0,
                    "{label}: expected replayed steps, got {:?}",
                    graphed.cuda_graph
                );
                assert_eq!(graphed.tokens, eager.tokens, "{label}: tokens diverged");
                assert_eq!(graph_rec.logits.len(), eager_rec.logits.len(), "{label}");
                for (step, (g, e)) in graph_rec.logits.iter().zip(&eager_rec.logits).enumerate() {
                    let max_diff = g
                        .iter()
                        .zip(e)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 1e-2,
                        "{label} step {step} graphed logits diverged from eager: max |Δ| = {max_diff}"
                    );
                }

                // Tight budget skips cleanly with zero workspace bytes.
                let mut noop = ();
                let tight = decode_tokens_with_graph_policy(
                    &lm,
                    &req,
                    CudaGraphPolicy::Auto,
                    Some(1),
                    &mut stage_rng(11),
                    Hooks {
                        cancelled: &never,
                        observer: &mut noop,
                    },
                )
                .unwrap();
                assert!(!tight.cuda_graph.engaged, "{label}: tight budget must skip");
                assert_eq!(tight.cuda_graph.workspace_bytes, 0, "{label}");
                assert_eq!(tight.cuda_graph.captured_graphs, 0, "{label}");
                assert_eq!(tight.tokens, eager.tokens, "{label}: tight budget tokens");
            }

            // HostStreamed optimized composition skips cleanly with zero workspace bytes.
            let streamed = synthetic::model_on_with_residency(
                MotPaths::Ar,
                &device,
                DType::BF16,
                LayerResidency::SINGLE_LAYER,
            );
            let req = DecodeRequest {
                phase: Phase::Semantic,
                prefix: &PREFIX,
                sampling: &s,
                guidance: Some(Guidance {
                    negative: &negative,
                    scale: 1.5,
                }),
                legacy_off: false,
            };
            let mut noop = ();
            let streamed_out = decode_tokens_with_graph_policy(
                &streamed,
                &req,
                CudaGraphPolicy::Auto,
                Some(512 * 1024 * 1024),
                &mut stage_rng(11),
                Hooks {
                    cancelled: &never,
                    observer: &mut noop,
                },
            )
            .unwrap();
            assert!(!streamed_out.cuda_graph.engaged);
            assert_eq!(streamed_out.cuda_graph.workspace_bytes, 0);
            assert_eq!(streamed_out.cuda_graph.captured_graphs, 0);

            #[cfg(feature = "model-inference-proof")]
            println!(
                "\nMODEL_INFERENCE_BODY_COMPLETED generate::tests::cuda::cuda_graph_capture_and_replay_b1_and_cfg_match_eager_on_cuda"
            );
        }
    }
}
