//! Speculative decoding driver for Google's Gemma 4 assistant drafts (`Gemma4AssistantDraft`,
//! SW-7411): single-request [`SpeculativeTarget`] + [`Proposer`] over [`ContiguousKvCache`] and
//! multi-request batched speculative decode [`generate_gemma4_assistant_batch`].

use std::cell::RefCell;
use std::rc::Rc;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::ops::{concatenate_axis, zeros};
use mlx_rs::Array;

use core_llm::{ProposerKind, SamplerPath};

use crate::decode::batch::BatchRequest;
use crate::decode::cancel::CancelFlag;
use crate::decode::engine::{
    decide_with_drafts, CacheRollback, Decision, DraftSampler, Drafts, LogitsScope, MlxSampler,
    Proposal, ProposeContext, Proposer, Rollback, SpeculativeTarget, TargetOutput, TokenSampler,
    TruncateRollback,
};
use crate::decode::stream::{
    default_seed, FinishReason, GenerationConfig, GenerationOutput, StreamEvent,
};
use crate::decode::BufferRelease;
use crate::error::{Error, Result};
use crate::models::{CausalLm, Gemma4AssistantDraft, Gemma4AssistantSharedKv};
use crate::primitives::attention::AttnMask;
use crate::primitives::input_ids;
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};

const PAD_ID: i32 = 0;

#[derive(Clone, Debug, Default)]
struct OwnedSharedKv {
    sliding: Option<(Array, Array)>,
    full: Option<(Array, Array)>,
}

impl OwnedSharedKv {
    fn as_borrowed(&self) -> Gemma4AssistantSharedKv<'_> {
        Gemma4AssistantSharedKv {
            sliding: self.sliding.as_ref().map(|(k, v)| (k, v)),
            full: self.full.as_ref().map(|(k, v)| (k, v)),
        }
    }
}

fn peek_shared_kv(
    cache: &ContiguousKvCache,
    layers: (Option<usize>, Option<usize>),
) -> Result<OwnedSharedKv> {
    let sliding = layers.0.map(|i| cache.peek(i)).transpose()?.flatten();
    let full = layers.1.map(|i| cache.peek(i)).transpose()?.flatten();
    Ok(OwnedSharedKv { sliding, full })
}

/// [`CacheRollback`] over [`ContiguousKvCache`] that releases captured shared-KV buffer views
/// before writing or truncating, then refreshes them from the truncated cache.
pub struct Gemma4AssistantRollback {
    inner: TruncateRollback,
    shared_layers: (Option<usize>, Option<usize>),
    captured_kv: Rc<RefCell<Option<OwnedSharedKv>>>,
}

impl CacheRollback<ContiguousKvCache> for Gemma4AssistantRollback {
    fn label(&self) -> &'static str {
        <TruncateRollback as CacheRollback<ContiguousKvCache>>::label(&self.inner)
    }

    fn begin(&mut self, cache: &mut ContiguousKvCache) -> Result<()> {
        *self.captured_kv.borrow_mut() = None;
        self.inner.begin(cache)
    }

    fn recover(&mut self, cache: &mut ContiguousKvCache, keep: i32) -> Result<Rollback> {
        *self.captured_kv.borrow_mut() = None;
        let out = self.inner.recover(cache, keep)?;
        let kv = peek_shared_kv(cache, self.shared_layers)?;
        *self.captured_kv.borrow_mut() = Some(kv);
        Ok(out)
    }
}

/// [`SpeculativeTarget`] wrapping a Gemma 4 [`CausalLm`] and exposing post-`model.norm` hidden
/// states alongside the shared `(sliding, full)` KV states for [`Gemma4AssistantProposer`].
pub struct Gemma4AssistantTarget<'m> {
    model: &'m CausalLm,
    shared_layers: (Option<usize>, Option<usize>),
    captured_kv: Rc<RefCell<Option<OwnedSharedKv>>>,
}

impl<'m> Gemma4AssistantTarget<'m> {
    /// Wrap a loaded Gemma 4 [`CausalLm`]. Errors when `model` has no Gemma 4 config.
    pub fn new(model: &'m CausalLm) -> Result<Self> {
        let shared_layers = model.gemma4_shared_kv_layers().ok_or_else(|| {
            Error::Config(
                "Gemma4AssistantTarget requires a Gemma 4 target with layer schedule".into(),
            )
        })?;
        Ok(Self {
            model,
            shared_layers,
            captured_kv: Rc::new(RefCell::new(None)),
        })
    }

    pub fn model(&self) -> &'m CausalLm {
        self.model
    }

    /// Release any held shared-KV slice views before mutating `ContiguousKvCache` (preserves
    /// in-place block buffer donation).
    pub fn clear_shared_kv(&self) {
        *self.captured_kv.borrow_mut() = None;
    }

    /// Refresh shared `(sliding, full)` KV views from `cache` (used after an external prefill or
    /// prefix-cache restore before entering [`generate_speculative`](crate::decode::generate_speculative)).
    pub fn capture_shared_kv(&self, cache: &ContiguousKvCache) -> Result<()> {
        self.clear_shared_kv();
        let kv = peek_shared_kv(cache, self.shared_layers)?;
        *self.captured_kv.borrow_mut() = Some(kv);
        Ok(())
    }
}

impl SpeculativeTarget for Gemma4AssistantTarget<'_> {
    type Cache = ContiguousKvCache;
    type Rollback = Gemma4AssistantRollback;

    fn new_cache(&self) -> ContiguousKvCache {
        self.model.new_cache()
    }

    fn cache_len(&self, cache: &ContiguousKvCache) -> i32 {
        cache.offset()
    }

    fn rollback(&self, _: usize) -> Gemma4AssistantRollback {
        Gemma4AssistantRollback {
            inner: TruncateRollback,
            shared_layers: self.shared_layers,
            captured_kv: Rc::clone(&self.captured_kv),
        }
    }

    fn forward(
        &self,
        cache: &mut ContiguousKvCache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        self.clear_shared_kv();
        let (hidden, logits) = match (scope, want_hidden) {
            (LogitsScope::Last, true) => {
                let (h, l) = self
                    .model
                    .decode_hidden_and_last_logits(ids, cache, rope_offset)?;
                (Some(h), l)
            }
            (LogitsScope::Last, false) => {
                (None, self.model.decode_logits(ids, cache, rope_offset)?)
            }
            (LogitsScope::All, true) => {
                let (h, l) = self
                    .model
                    .decode_hidden_and_logits_all(ids, cache, rope_offset)?;
                (Some(h), l)
            }
            (LogitsScope::All, false) => {
                (None, self.model.decode_logits_all(ids, cache, rope_offset)?)
            }
        };
        let kv = peek_shared_kv(cache, self.shared_layers)?;
        *self.captured_kv.borrow_mut() = Some(kv);
        Ok(TargetOutput { logits, hidden })
    }

    fn attention_label(&self) -> &'static str {
        SpeculativeTarget::attention_label(self.model)
    }
}

/// Google Gemma 4 assistant [`Proposer`] over [`Gemma4AssistantTarget`].
///
/// The assistant shares the target's KV cache (`shared_kv_states`) at a constant `position_ids`
/// equal to the step's first speculative position and therefore keeps **no self KV cache**.
pub struct Gemma4AssistantProposer<'a> {
    draft: &'a Gemma4AssistantDraft,
    width: usize,
}

impl<'a> Gemma4AssistantProposer<'a> {
    pub fn new(draft: &'a Gemma4AssistantDraft, width: usize) -> Self {
        Self { draft, width }
    }
}

impl<'m> Proposer<Gemma4AssistantTarget<'m>> for Gemma4AssistantProposer<'_> {
    fn kind(&self) -> ProposerKind {
        ProposerKind::DraftModel
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn warm(
        &mut self,
        _: &Gemma4AssistantTarget<'m>,
        _: &[i32],
        _: Option<&Array>,
    ) -> Result<Option<Array>> {
        Ok(None)
    }

    fn propose(
        &mut self,
        target: &Gemma4AssistantTarget<'m>,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        let count = ctx.max_drafts.min(self.width);
        if count == 0 {
            return Ok(Proposal::default());
        }
        let mut cur_hidden = ctx
            .previous_hidden
            .ok_or_else(|| {
                Error::Msg("Gemma4AssistantProposer: missing target hidden state".into())
            })?
            .clone();
        let shared = target
            .captured_kv
            .borrow()
            .as_ref()
            .ok_or_else(|| {
                Error::Msg("Gemma4AssistantProposer: shared target KV states not captured".into())
            })?
            .clone();

        let pos = [ctx.position];
        let mut cur_tok = ctx.cur;
        let mut drafts = Vec::with_capacity(count);
        let mut dists = Vec::with_capacity(count);
        let mut device_draft_logits = Vec::with_capacity(count);
        let mut draft_history = ctx.history.to_vec();

        for step in 0..count {
            let tok_arr = Array::from_slice(&[cur_tok], &[1, 1]);
            let embeds = target.model().embed(&tok_arr)?;
            let (logits, next_hidden) = self.draft.step_forward(
                &embeds,
                &cur_hidden,
                &pos,
                shared.as_borrowed(),
                AttnMask::Causal,
                AttnMask::Causal,
            )?;
            let (token, dist, dev_logits) =
                sampler.sample_draft_for_verify(&logits, &draft_history)?;
            if let Some(d) = dist {
                dists.push(d);
            }
            if let Some(dl) = dev_logits {
                device_draft_logits.push(dl);
            }
            drafts.push(token);
            draft_history.push(token);
            if sampler.is_stop(token) || step + 1 == count {
                break;
            }
            cur_tok = token;
            cur_hidden = next_hidden;
        }
        drop(shared);
        Ok(Proposal {
            drafts: Drafts::Host(drafts),
            dists,
            device_draft_logits,
        })
    }

    fn commit(
        &mut self,
        _: &Gemma4AssistantTarget<'m>,
        _: i32,
        _: &[i32],
        _: Option<&Array>,
        _: i32,
    ) -> Result<()> {
        Ok(())
    }
}

/// One request slot fed to [`generate_gemma4_assistant_batch`].
pub struct AssistantBatchSlot {
    pub request: BatchRequest,
    /// Per-request draft depth (`0` falls back to verify-only steps for this lane).
    pub draft_depth: usize,
    /// Pre-spliced multimodal `(embeds: [1, prompt_len, H], expanded_ids, vision_block_ids)`
    /// when the prompt carries visual tokens, or `None` for plain text.
    pub multimodal: Option<(Array, Vec<i32>, Option<Vec<i32>>)>,
}

/// Per-request speculative generation outcome returned by [`generate_gemma4_assistant_batch`].
#[derive(Clone, Debug)]
pub struct AssistantBatchOutput {
    pub output: GenerationOutput,
    pub prompt_len: usize,
    pub multimodal: bool,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub verify_steps: u64,
    pub target_forwards: u64,
    pub prefill_forwards: u64,
    pub sampler_path: Option<SamplerPath>,
}

struct ActiveLane {
    orig_index: usize,
    draft_depth: usize,
    sampler: MlxSampler,
    stop_tokens: Vec<i32>,
    max_new_tokens: usize,
    history: Vec<i32>,
    generated: Vec<i32>,
    cur_tok: i32,
    cur_pos: i32,
    last_hidden: Array,
    kv_valid_positions: Vec<Option<i32>>,
    prompt_len: usize,
    multimodal: bool,
    finish: FinishReason,
    proposed_tokens: u64,
    accepted_tokens: u64,
    verify_steps: u64,
    target_forwards: u64,
}

/// Decode multiple Gemma 4 requests together using `assistant` as a shared batched draft.
///
/// Supports arbitrary prompt lengths (left-padded), mixed text + Gemma 4 multimodal prompts,
/// per-request greedy or stochastic sampling (preserving each request's exact target distribution
/// via [`decide_with_drafts`]), and dynamic lane compaction when early sequences finish.
pub fn generate_gemma4_assistant_batch(
    model: &CausalLm,
    assistant: &Gemma4AssistantDraft,
    slots: &[AssistantBatchSlot],
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<Vec<AssistantBatchOutput>> {
    if slots.is_empty() {
        return Err(Error::Msg(
            "generate_gemma4_assistant_batch: no requests".into(),
        ));
    }
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let shared_layers = model.gemma4_shared_kv_layers().ok_or_else(|| {
        Error::Config("generate_gemma4_assistant_batch requires a Gemma 4 target".into())
    })?;
    let target_window = model
        .config()
        .gemma4
        .as_ref()
        .and_then(|g| g.sliding.sliding_window)
        .unwrap_or(1024) as isize;
    let hidden_size = model.config().hidden_size;
    let compute_dtype = model.compute_dtype();
    let vocab_i32 = model.config().vocab_size;

    let n = slots.len();
    let mut seq_lens = Vec::with_capacity(n);
    let mut block_ids_per_row = Vec::with_capacity(n);
    let mut effective_prompts = Vec::with_capacity(n);
    let mut raw_embeds = Vec::with_capacity(n);
    let mut is_mm = Vec::with_capacity(n);

    for (i, slot) in slots.iter().enumerate() {
        if let Some((embeds, expanded_ids, blocks)) = &slot.multimodal {
            if expanded_ids.is_empty() {
                return Err(Error::Msg(format!(
                    "generate_gemma4_assistant_batch: request {i} has empty prompt"
                )));
            }
            seq_lens.push(expanded_ids.len());
            block_ids_per_row.push(blocks.clone());
            effective_prompts.push(expanded_ids.clone());
            let e = if embeds.dtype() != compute_dtype {
                embeds.as_dtype(compute_dtype)?
            } else {
                embeds.clone()
            };
            raw_embeds.push(e);
            is_mm.push(true);
        } else {
            let ids = &slot.request.prompt_ids;
            if ids.is_empty() {
                return Err(Error::Msg(format!(
                    "generate_gemma4_assistant_batch: request {i} has empty prompt"
                )));
            }
            seq_lens.push(ids.len());
            block_ids_per_row.push(None);
            effective_prompts.push(ids.clone());
            raw_embeds.push(model.embed(&input_ids(ids))?);
            is_mm.push(false);
        }
    }

    let width = *seq_lens.iter().max().unwrap_or(&0);
    let mut padded_embeds = Vec::with_capacity(n);
    for (embeds, &len) in raw_embeds.into_iter().zip(&seq_lens) {
        if len < width {
            let pad = (width - len) as i32;
            let zero_pad = zeros::<f32>(&[1, pad, hidden_size])?.as_dtype(compute_dtype)?;
            padded_embeds.push(concatenate_axis(&[&zero_pad, &embeds], 1)?);
        } else {
            padded_embeds.push(embeds);
        }
    }
    let refs: Vec<&Array> = padded_embeds.iter().collect();
    let batch_embeds = concatenate_axis(&refs, 0)?;

    let (positions, full_mask, sliding_mask) =
        model.build_gemma4_batched_prefill_masks(&seq_lens, &block_ids_per_row)?;
    let mut cache = model.new_cache();
    let (prefill_hidden, prefill_logits) = model
        .decode_hidden_and_last_logits_from_embeds_masked_split(
            &batch_embeds,
            &mut cache,
            &positions,
            &full_mask,
            &sliding_mask,
        )?;
    MlxExecPolicy::new().materialize_all([&prefill_hidden, &prefill_logits])?;
    drop(batch_embeds);
    drop(padded_embeds);

    let mut finished_outputs: Vec<Option<AssistantBatchOutput>> = vec![None; n];
    let mut active: Vec<ActiveLane> = Vec::with_capacity(n);
    let mut retain_prefill_indices: Vec<i32> = Vec::with_capacity(n);

    for (i, slot) in slots.iter().enumerate() {
        let len = seq_lens[i];
        let pad = width - len;
        let seed = slot.request.seed.unwrap_or_else(default_seed);
        let mut sampler = MlxSampler::new(slot.request.sampling, seed);
        sampler.begin_generation(len)?;

        if slot.request.max_new_tokens == 0 {
            on_event(
                i,
                StreamEvent::Done {
                    reason: FinishReason::MaxTokens,
                    generated: 0,
                },
            );
            finished_outputs[i] = Some(AssistantBatchOutput {
                output: GenerationOutput {
                    tokens: Vec::new(),
                    finish_reason: FinishReason::MaxTokens,
                },
                prompt_len: len,
                multimodal: is_mm[i],
                proposed_tokens: 0,
                accepted_tokens: 0,
                verify_steps: 0,
                target_forwards: 1,
                prefill_forwards: 1,
                sampler_path: sampler.path(),
            });
            continue;
        }

        let row_logits = prefill_logits.try_index((i as i32..i as i32 + 1, ..))?;
        let row_hidden = prefill_hidden.try_index((i as i32..i as i32 + 1, .., ..))?;
        let mut history = effective_prompts[i].clone();
        let gen_cfg = GenerationConfig {
            max_new_tokens: slot.request.max_new_tokens,
            sampling: slot.request.sampling,
            seed: Some(seed),
            stop_tokens: slot.request.stop_tokens.clone(),
        };
        let (_, decision) = decide_with_drafts(
            &row_logits,
            &Drafts::Host(Vec::new()),
            &[],
            &[],
            &history,
            &gen_cfg,
            &mut sampler,
            None,
        )?;
        let first = decision.committed[0];
        if slot.request.stop_tokens.contains(&first) {
            on_event(
                i,
                StreamEvent::Done {
                    reason: FinishReason::StopToken,
                    generated: 0,
                },
            );
            finished_outputs[i] = Some(AssistantBatchOutput {
                output: GenerationOutput {
                    tokens: Vec::new(),
                    finish_reason: FinishReason::StopToken,
                },
                prompt_len: len,
                multimodal: is_mm[i],
                proposed_tokens: 0,
                accepted_tokens: 0,
                verify_steps: 0,
                target_forwards: 1,
                prefill_forwards: 1,
                sampler_path: sampler.path(),
            });
            continue;
        }

        on_event(i, StreamEvent::Token { id: first, step: 0 });
        let generated = vec![first];
        history.push(first);
        if generated.len() >= slot.request.max_new_tokens {
            on_event(
                i,
                StreamEvent::Done {
                    reason: FinishReason::MaxTokens,
                    generated: generated.len(),
                },
            );
            finished_outputs[i] = Some(AssistantBatchOutput {
                output: GenerationOutput {
                    tokens: generated,
                    finish_reason: FinishReason::MaxTokens,
                },
                prompt_len: len,
                multimodal: is_mm[i],
                proposed_tokens: 0,
                accepted_tokens: 0,
                verify_steps: 0,
                target_forwards: 1,
                prefill_forwards: 1,
                sampler_path: sampler.path(),
            });
            continue;
        }

        let kv_valid_positions: Vec<Option<i32>> = (0..pad)
            .map(|_| None)
            .chain((0..len).map(|p| Some(p as i32)))
            .collect();

        retain_prefill_indices.push(i as i32);
        active.push(ActiveLane {
            orig_index: i,
            draft_depth: slot.draft_depth,
            sampler,
            stop_tokens: slot.request.stop_tokens.clone(),
            max_new_tokens: slot.request.max_new_tokens,
            history,
            generated,
            cur_tok: first,
            cur_pos: len as i32,
            last_hidden: row_hidden,
            kv_valid_positions,
            prompt_len: len,
            multimodal: is_mm[i],
            finish: FinishReason::MaxTokens,
            proposed_tokens: 0,
            accepted_tokens: 0,
            verify_steps: 0,
            target_forwards: 1,
        });
    }

    drop(prefill_hidden);
    drop(prefill_logits);

    if active.is_empty() {
        return Ok(finished_outputs
            .into_iter()
            .map(|o| o.expect("all finished slots populated"))
            .collect());
    }
    if retain_prefill_indices.len() < n {
        cache.retain_sequences(&retain_prefill_indices)?;
    }

    let mut release = BufferRelease::new();
    while !active.is_empty() {
        if cancel.is_cancelled() {
            for lane in active.drain(..) {
                let idx = lane.orig_index;
                on_event(
                    idx,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: lane.generated.len(),
                    },
                );
                finished_outputs[idx] = Some(into_batch_output(lane, FinishReason::Cancelled));
            }
            break;
        }

        let b = active.len();
        let old_kv_len = cache.offset() as usize;

        let lane_draft_caps: Vec<usize> = active
            .iter()
            .map(|lane| {
                let remaining = lane.max_new_tokens.saturating_sub(lane.generated.len());
                lane.draft_depth.min(remaining.saturating_sub(1))
            })
            .collect();
        let k_max = lane_draft_caps.iter().copied().max().unwrap_or(0);

        let mut lane_drafts: Vec<Vec<i32>> = vec![Vec::new(); b];
        let mut lane_dists: Vec<Vec<Vec<(i32, f32)>>> = vec![Vec::new(); b];
        let mut lane_dev_logits: Vec<Vec<Array>> = vec![Vec::new(); b];

        if k_max > 0 {
            let shared = peek_shared_kv(&cache, shared_layers)?;
            let valid_refs: Vec<Vec<Option<i32>>> = active
                .iter()
                .map(|l| l.kv_valid_positions.clone())
                .collect();
            let cur_positions: Vec<i32> = active.iter().map(|l| l.cur_pos).collect();
            let (asst_full_mask, asst_sliding_mask) =
                assistant.build_masked_positions_masks(&valid_refs, &cur_positions)?;

            let mut step_toks: Vec<i32> = active.iter().map(|l| l.cur_tok).collect();
            let h_refs: Vec<&Array> = active.iter().map(|l| &l.last_hidden).collect();
            let mut step_hidden = concatenate_axis(&h_refs, 0)?;
            let mut draft_histories: Vec<Vec<i32>> =
                active.iter().map(|l| l.history.clone()).collect();
            let mut stopped: Vec<bool> = lane_draft_caps.iter().map(|&cap| cap == 0).collect();

            for s in 0..k_max {
                let tok_arr = Array::from_slice(&step_toks, &[b as i32, 1]);
                let embeds = model.embed(&tok_arr)?;
                let (logits, next_hidden) = assistant.step_forward(
                    &embeds,
                    &step_hidden,
                    &cur_positions,
                    shared.as_borrowed(),
                    AttnMask::Additive(&asst_full_mask),
                    AttnMask::Additive(&asst_sliding_mask),
                )?;
                MlxExecPolicy::new().materialize_all([&logits, &next_hidden])?;

                for row in 0..b {
                    if stopped[row] || s >= lane_draft_caps[row] {
                        continue;
                    }
                    let row_logits = logits.try_index((row as i32..row as i32 + 1, ..))?;
                    let lane = &mut active[row];
                    let gen_cfg = GenerationConfig {
                        max_new_tokens: lane.max_new_tokens,
                        sampling: *lane.sampler.params(),
                        seed: None,
                        stop_tokens: lane.stop_tokens.clone(),
                    };
                    let mut draft_sampler = DraftSampler::new(&gen_cfg, &mut lane.sampler, None);
                    let (tok, dist, dev_l) = draft_sampler
                        .sample_draft_for_verify(&row_logits, &draft_histories[row])?;
                    if let Some(d) = dist {
                        lane_dists[row].push(d);
                    }
                    if let Some(dl) = dev_l {
                        lane_dev_logits[row].push(dl);
                    }
                    lane_drafts[row].push(tok);
                    draft_histories[row].push(tok);
                    step_toks[row] = tok;
                    if lane.stop_tokens.contains(&tok) || s + 1 >= lane_draft_caps[row] {
                        stopped[row] = true;
                    }
                }
                step_hidden = next_hidden;
                if stopped.iter().all(|&x| x) {
                    break;
                }
            }
            drop(shared);
        }

        let v_width = 1 + lane_drafts.iter().map(Vec::len).max().unwrap_or(0);
        let total_kv = old_kv_len + v_width;
        let mut verify_ids = vec![PAD_ID; b * v_width];
        let mut verify_positions = Vec::with_capacity(b * v_width);
        let mut full_data =
            vec![crate::models::gemma4_assistant::MASK_NEG_VALUE; b * v_width * total_kv];
        let mut sliding_data =
            vec![crate::models::gemma4_assistant::MASK_NEG_VALUE; b * v_width * total_kv];

        for (row, lane) in active.iter().enumerate() {
            verify_ids[row * v_width] = lane.cur_tok;
            for (d_idx, &dtok) in lane_drafts[row].iter().enumerate() {
                verify_ids[row * v_width + 1 + d_idx] = dtok;
            }
            for col in 0..v_width {
                let q_pos = lane.cur_pos + col as i32;
                verify_positions.push(q_pos);
                let mask_row_off = (row * v_width + col) * total_kv;
                for (j, kp_opt) in lane.kv_valid_positions.iter().enumerate() {
                    if let Some(kp) = *kp_opt {
                        full_data[mask_row_off + j] = 0.0;
                        if (q_pos as isize - kp as isize) < target_window {
                            sliding_data[mask_row_off + j] = 0.0;
                        }
                    }
                }
                for kv_q in 0..=col {
                    full_data[mask_row_off + old_kv_len + kv_q] = 0.0;
                    if (col as isize - kv_q as isize) < target_window {
                        sliding_data[mask_row_off + old_kv_len + kv_q] = 0.0;
                    }
                }
            }
        }

        let verify_arr = Array::from_slice(&verify_ids, &[b as i32, v_width as i32]);
        let verify_embeds = model.embed(&verify_arr)?;
        let verify_full_mask =
            Array::from_slice(&full_data, &[b as i32, 1, v_width as i32, total_kv as i32])
                .as_dtype(compute_dtype)?;
        let verify_sliding_mask = Array::from_slice(
            &sliding_data,
            &[b as i32, 1, v_width as i32, total_kv as i32],
        )
        .as_dtype(compute_dtype)?;

        let (normed_h, all_logits) = model.decode_hidden_and_logits_all_masked_split(
            &verify_embeds,
            &mut cache,
            &verify_positions,
            &verify_full_mask,
            &verify_sliding_mask,
        )?;
        MlxExecPolicy::new().materialize_all([&normed_h, &all_logits])?;

        let mut kept_per_lane = Vec::with_capacity(b);
        let mut lane_old_cur_pos = Vec::with_capacity(b);
        let mut lane_step_committed = 0usize;

        for (row, lane) in active.iter_mut().enumerate() {
            lane_old_cur_pos.push(lane.cur_pos);
            let n_drafts = lane_drafts[row].len();
            let v_rows = 1 + n_drafts;
            let row_logits = all_logits.try_index((
                row as i32..row as i32 + 1,
                0..v_rows as i32,
                0..vocab_i32,
            ))?;
            let gen_cfg = GenerationConfig {
                max_new_tokens: lane.max_new_tokens,
                sampling: *lane.sampler.params(),
                seed: None,
                stop_tokens: lane.stop_tokens.clone(),
            };
            let drafts_host = Drafts::Host(std::mem::take(&mut lane_drafts[row]));
            let (
                verified_drafts,
                Decision {
                    committed,
                    accepted,
                    ..
                },
            ) = decide_with_drafts(
                &row_logits,
                &drafts_host,
                &lane_dists[row],
                &lane_dev_logits[row],
                &lane.history,
                &gen_cfg,
                &mut lane.sampler,
                None,
            )?;

            lane.verify_steps += 1;
            lane.target_forwards += 1;
            lane.proposed_tokens += verified_drafts.len() as u64;
            lane.accepted_tokens += accepted as u64;
            lane_step_committed += committed.len();

            let mut stop_hit = false;
            for &tok in &committed {
                if lane.stop_tokens.contains(&tok) {
                    lane.finish = FinishReason::StopToken;
                    stop_hit = true;
                    break;
                }
                if lane.generated.len() >= lane.max_new_tokens {
                    lane.finish = FinishReason::MaxTokens;
                    stop_hit = true;
                    break;
                }
                let step_idx = lane.generated.len();
                on_event(
                    lane.orig_index,
                    StreamEvent::Token {
                        id: tok,
                        step: step_idx,
                    },
                );
                lane.generated.push(tok);
                lane.history.push(tok);
                lane.cur_tok = tok;
            }
            let kept = 1 + accepted;
            lane.cur_pos += kept as i32;
            let acc_i32 = accepted as i32;
            let row_h =
                normed_h.try_index((row as i32..row as i32 + 1, acc_i32..acc_i32 + 1, ..))?;
            lane.last_hidden = row_h;
            kept_per_lane.push(kept);
            if stop_hit || lane.generated.len() >= lane.max_new_tokens {
                lane.finish = if stop_hit {
                    lane.finish
                } else {
                    FinishReason::MaxTokens
                };
            }
        }

        let max_kept = *kept_per_lane.iter().max().unwrap_or(&1);
        cache.truncate(old_kv_len as i32 + max_kept as i32)?;
        drop(normed_h);
        drop(all_logits);
        release.advance(lane_step_committed.max(1));

        for (row, lane) in active.iter_mut().enumerate() {
            let kept = kept_per_lane[row];
            let base_p = lane_old_cur_pos[row];
            for t in 0..max_kept {
                if t < kept {
                    lane.kv_valid_positions.push(Some(base_p + t as i32));
                } else {
                    lane.kv_valid_positions.push(None);
                }
            }
        }

        let mut keep_rows: Vec<i32> = Vec::with_capacity(b);
        let mut next_active = Vec::with_capacity(b);
        for (row, lane) in active.into_iter().enumerate() {
            let ended = lane.finish == FinishReason::StopToken
                || lane.generated.len() >= lane.max_new_tokens;
            if ended {
                let reason = lane.finish;
                let idx = lane.orig_index;
                on_event(
                    idx,
                    StreamEvent::Done {
                        reason,
                        generated: lane.generated.len(),
                    },
                );
                finished_outputs[idx] = Some(into_batch_output(lane, reason));
            } else {
                keep_rows.push(row as i32);
                next_active.push(lane);
            }
        }
        if !keep_rows.is_empty() && keep_rows.len() < b {
            cache.retain_sequences(&keep_rows)?;
        }
        active = next_active;
    }

    Ok(finished_outputs
        .into_iter()
        .map(|o| o.expect("every slot must complete"))
        .collect())
}

fn into_batch_output(lane: ActiveLane, reason: FinishReason) -> AssistantBatchOutput {
    AssistantBatchOutput {
        output: GenerationOutput {
            tokens: lane.generated,
            finish_reason: reason,
        },
        prompt_len: lane.prompt_len,
        multimodal: lane.multimodal,
        proposed_tokens: lane.proposed_tokens,
        accepted_tokens: lane.accepted_tokens,
        verify_steps: lane.verify_steps,
        target_forwards: lane.target_forwards,
        prefill_forwards: 1,
        sampler_path: lane.sampler.path(),
    }
}
