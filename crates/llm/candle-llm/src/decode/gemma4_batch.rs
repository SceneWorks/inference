//! Batched speculative decoding for Gemma 4 with Google's `Gemma4Assistant` draft (`SW-7412`).
//!
//! Runs heterogeneous-length (and mixed text + vision) Gemma 4 requests together through a single
//! left-padded prefill + iterative batched draft/verify/acceptance/rollback loop:
//! * Assistant draft steps attend across the batch (`[B, 1, 2 * backbone]`) directly to the
//!   target's `ContiguousKvCache` donor layers (`sliding_attention` + `full_attention`), masking
//!   left-padding and any per-lane verify gap columns uniformly.
//! * Target verification passes `[cur, d_0 .. d_{K-1}]` in one batched forward with exact
//!   per-position RoPE tables and explicit causal + sliding-window + validity masks, keeping
//!   greedy decoding 100% token-identical to single-request plain decode and stochastic sampling
//!   lossless via [`core_llm::speculative::accept_token`].

use candle_core::{IndexOp, Tensor};
use core_llm::speculative::{accept_token, sample_weighted, Acceptance};
use core_llm::{FinishReason as CoreFinish, Scheduler, SeqId, SeqSpec};

use crate::decode::batch::{BatchedEmbedsOutcome, EmbedsBatchRequest};
use crate::decode::cancel::CancelFlag;
use crate::decode::speculative::SpeculativeStats;
use crate::decode::stream::{FinishReason, GenerationOutput, StreamEvent};
use crate::decode::{record_lane_token, LaneStep};
use crate::error::{Error, Result};
use crate::models::{CausalLm, Gemma4Assistant};
use crate::primitives::attention::{AttnMask, MASK_NEG};
use crate::primitives::kv_cache::KvCache;
use crate::primitives::sampler::{
    argmax_rows_tensor, sample, shaped_candidates, SamplingParams, SplitMix64, TokenRng,
};
use crate::primitives::ContiguousKvCache;

fn is_plain_greedy(s: &SamplingParams) -> bool {
    s.temperature <= 0.0 && s.repetition_penalty == 1.0 && s.presence_penalty == 0.0
}

/// Provable tight upper bound on physical generation KV columns appended across all verify rounds
/// of [`generate_gemma4_speculative_batch`] (excluding the transient `draft_depth` overshoot
/// before the final `cache.truncate`).
///
/// In each round `r`, `max_kept_r = max_{active i} k_{i,r} <= sum_{active i} k_{i,r}`, so
/// `sum_r max_kept_r <= sum_i g_i`. At the same time, every active lane advances by at least
/// 1 token per round, so there are at most `max_i g_i` rounds of at most `1 + draft_depth`
/// columns each: `sum_r max_kept_r <= max_gen * (1 + draft_depth)`.
pub(crate) fn gemma4_speculative_batch_physical_gen_cap(
    max_new_tokens: &[u32],
    draft_depth: u32,
) -> u64 {
    let sum_g: u64 = max_new_tokens
        .iter()
        .fold(0u64, |acc, &g| acc.saturating_add(u64::from(g)));
    let max_g: u64 = max_new_tokens.iter().copied().max().unwrap_or(0).into();
    let round_cap = max_g.saturating_mul(1u64.saturating_add(u64::from(draft_depth)));
    sum_g.min(round_cap)
}

/// Telemetry and outputs of [`generate_gemma4_speculative_batch`].
#[derive(Clone, Debug)]
pub struct BatchedGemma4SpeculativeOutcome {
    pub batched: BatchedEmbedsOutcome,
    pub speculative: Vec<SpeculativeStats>,
    pub draft_depth: u32,
}

struct ActiveLane {
    req_index: usize,
    seq: SeqId,
    rng: SplitMix64,
    sampling: SamplingParams,
    stop_tokens: Vec<i32>,
    max_new_tokens: usize,
    history: Vec<i32>,
    next_token: i32,
    last_hidden: Tensor,
    seq_len: i32,
    valid_cols: Vec<bool>,
    col_rope_pos: Vec<i32>,
}

struct LaneOutcomeMeta {
    prefill_forwards: u64,
    decode_steps: u64,
    stats: SpeculativeStats,
}

/// Drive a left-padded batch of Gemma 4 text and/or vision requests together with `assistant`
/// proposing up to `drafts` tokens per target verify pass.
#[allow(clippy::too_many_arguments)]
pub fn generate_gemma4_speculative_batch(
    target: &CausalLm,
    assistant: &Gemma4Assistant,
    requests: &[EmbedsBatchRequest],
    cancels: &[CancelFlag],
    drafts: usize,
    on_event: &mut dyn FnMut(usize, StreamEvent),
) -> Result<BatchedGemma4SpeculativeOutcome> {
    if requests.is_empty() {
        return Ok(BatchedGemma4SpeculativeOutcome {
            batched: BatchedEmbedsOutcome {
                outputs: Vec::new(),
                prefill_forwards: Vec::new(),
                decode_steps: Vec::new(),
            },
            speculative: Vec::new(),
            draft_depth: drafts.max(1) as u32,
        });
    }
    if cancels.len() != requests.len() {
        return Err(Error::Msg(format!(
            "generate_gemma4_speculative_batch: {} requests but {} cancel flags",
            requests.len(),
            cancels.len()
        )));
    }
    if target.gemma4_shared_kv_donors().is_none() {
        return Err(Error::Config(
            "generate_gemma4_speculative_batch: target lacks Gemma 4 shared-KV donor layers".into(),
        ));
    }

    let n_reqs = requests.len();
    let device = target.device();
    let dtype = target.compute_dtype();
    let sliding_window = target
        .config()
        .gemma4
        .as_deref()
        .and_then(|g| g.sliding.sliding_window)
        .unwrap_or(1024)
        .max(1) as i64;
    let draft_depth = drafts.max(1);
    let backbone_hidden = target.config().hidden_size as usize;

    let mut sched = Scheduler::new();
    let mut seq_ids = Vec::with_capacity(n_reqs);
    let mut meta: Vec<LaneOutcomeMeta> = (0..n_reqs)
        .map(|_| LaneOutcomeMeta {
            prefill_forwards: 0,
            decode_steps: 0,
            stats: SpeculativeStats::default(),
        })
        .collect();

    let mut prefill_indices = Vec::new();
    for (ri, er) in requests.iter().enumerate() {
        let req = &er.request;
        if req.prompt_ids.is_empty() {
            return Err(Error::Msg(format!(
                "generate_gemma4_speculative_batch: request {ri} has empty prompt"
            )));
        }
        let (s, h) = er.embeds.dims2()?;
        if s != req.prompt_ids.len() || er.block_ids.len() != s || h != backbone_hidden {
            return Err(Error::Msg(format!(
                "generate_gemma4_speculative_batch: request {ri} shape mismatch (prompt={}, embeds={s}x{h}, block_ids={}, hidden={backbone_hidden})",
                req.prompt_ids.len(),
                er.block_ids.len()
            )));
        }
        let seq = sched.admit(SeqSpec::new(
            req.prompt_ids.clone(),
            req.max_new_tokens,
            req.stop_tokens.clone(),
        ));
        seq_ids.push(seq);
        if cancels[ri].is_cancelled() {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::Cancelled,
                    generated: 0,
                },
            );
        } else if req.max_new_tokens == 0 {
            on_event(
                ri,
                StreamEvent::Done {
                    reason: FinishReason::MaxTokens,
                    generated: 0,
                },
            );
        } else {
            prefill_indices.push(ri);
        }
    }

    if prefill_indices.is_empty() {
        return Ok(finish_outcome(
            n_reqs,
            &seq_ids,
            &sched,
            meta,
            draft_depth as u32,
        ));
    }

    // Batched left-padded prefill capturing both last-token logits and post-norm hidden states.
    let b0 = prefill_indices.len();
    let max_prompt = prefill_indices
        .iter()
        .map(|&ri| requests[ri].request.prompt_ids.len())
        .max()
        .unwrap_or(1);

    let mut embed_rows = Vec::with_capacity(b0);
    let mut prefill_positions = vec![0i32; b0 * max_prompt];
    let mut full_vals = vec![MASK_NEG; b0 * max_prompt * max_prompt];
    let mut pad_lens = Vec::with_capacity(b0);
    let mut block_refs = Vec::with_capacity(b0);

    for (bi, &ri) in prefill_indices.iter().enumerate() {
        let er = &requests[ri];
        let p_len = er.request.prompt_ids.len();
        let pad = max_prompt - p_len;
        pad_lens.push(pad);
        block_refs.push(er.block_ids.as_slice());

        let padded = if pad > 0 {
            let z = Tensor::zeros((pad, backbone_hidden), dtype, device)?;
            let embs = if er.embeds.device().same_device(device) && er.embeds.dtype() == dtype {
                er.embeds.clone()
            } else {
                er.embeds.to_device(device)?.to_dtype(dtype)?
            };
            Tensor::cat(&[&z, &embs], 0)?
        } else if er.embeds.device().same_device(device) && er.embeds.dtype() == dtype {
            er.embeds.clone()
        } else {
            er.embeds.to_device(device)?.to_dtype(dtype)?
        };
        embed_rows.push(padded.unsqueeze(0)?);

        for q in 0..max_prompt {
            let q_pos = if q < pad { 0 } else { (q - pad) as i32 };
            prefill_positions[bi * max_prompt + q] = q_pos;
            let row_off = (bi * max_prompt + q) * max_prompt;
            if q < pad {
                // Keep diagonal unmasked for pad queries so softmax is never all -inf.
                full_vals[row_off + q] = 0.0;
            } else {
                for k in pad..=q {
                    full_vals[row_off + k] = 0.0;
                }
            }
        }
    }

    let embed_refs: Vec<&Tensor> = embed_rows.iter().collect();
    let batched_embeds = Tensor::cat(&embed_refs, 0)?;
    let full_mask =
        Tensor::from_vec(full_vals, (b0, 1, max_prompt, max_prompt), device)?.to_dtype(dtype)?;
    // Reuse the shared Gemma 4 sliding-vision mask (same rule as `decode/batch.rs`): returns
    // `None` for text-only batches so no redundant `[B, 1, mp, mp]` sliding mask is allocated.
    let sliding_mask = target.gemma4_sliding_mask(&block_refs, &pad_lens, max_prompt)?;
    let tables = target.rope_tables(&prefill_positions, b0 as i32, max_prompt as i32)?;

    let mut cache: ContiguousKvCache = target.new_cache();
    let (prefill_logits, prefill_hidden_opt) = target
        .decode_logits_from_embeds_vision_with_hidden(
            &batched_embeds,
            &mut cache,
            &tables,
            AttnMask::Additive(&full_mask),
            sliding_mask.as_ref(),
            true,
        )?;
    let prefill_hidden = prefill_hidden_opt.ok_or_else(|| {
        Error::Msg("generate_gemma4_speculative_batch: target did not return prefill hidden".into())
    })?;

    let mut lanes: Vec<ActiveLane> = Vec::with_capacity(b0);
    let mut keep_after_prefill: Vec<i32> = Vec::with_capacity(b0);

    for (bi, &ri) in prefill_indices.iter().enumerate() {
        meta[ri].prefill_forwards = 1;
        meta[ri].stats.prefill_forwards = 1;
        meta[ri].stats.forwards = 1;
        let er = &requests[ri];
        let req = &er.request;
        let pad = pad_lens[bi];
        let p_len = req.prompt_ids.len();

        let seed = req
            .seed
            .unwrap_or_else(|| 0x5EED_u64.wrapping_add(ri as u64));
        let mut rng = SplitMix64::new(seed);
        let sampling = req.sampling.for_prompt(p_len);
        let row_logits = prefill_logits.i(bi)?.unsqueeze(0)?;
        let first_tok = sample(&row_logits, &req.prompt_ids, &sampling, &mut rng, None)?;
        let mut history = req.prompt_ids.clone();
        let mut next_token = first_tok;
        if let LaneStep::Done = record_lane_token(
            &mut sched,
            seq_ids[ri],
            ri,
            first_tok,
            &mut history,
            &mut next_token,
            on_event,
        ) {
            continue;
        }

        let last_hidden = prefill_hidden
            .narrow(0, bi, 1)?
            .narrow(1, max_prompt - 1, 1)?
            .contiguous()?;
        let mut valid_cols = vec![false; max_prompt];
        let mut col_rope_pos = vec![-1i32; max_prompt];
        for (offset, pos) in (0..p_len).enumerate() {
            valid_cols[pad + offset] = true;
            col_rope_pos[pad + offset] = pos as i32;
        }
        keep_after_prefill.push(bi as i32);
        lanes.push(ActiveLane {
            req_index: ri,
            seq: seq_ids[ri],
            rng,
            sampling,
            stop_tokens: req.stop_tokens.clone(),
            max_new_tokens: req.max_new_tokens,
            history,
            next_token,
            last_hidden,
            seq_len: p_len as i32,
            valid_cols,
            col_rope_pos,
        });
    }

    if lanes.is_empty() {
        return Ok(finish_outcome(
            n_reqs,
            &seq_ids,
            &sched,
            meta,
            draft_depth as u32,
        ));
    }
    if keep_after_prefill.len() < b0 {
        cache.retain_sequences(&keep_after_prefill)?;
    }

    // Batched speculative decode + lossless verify loop.
    loop {
        // Retire cancelled lanes cleanly before drafting.
        let mut keep_cancel = Vec::with_capacity(lanes.len());
        let mut surviving = Vec::with_capacity(lanes.len());
        let mut any_cancelled = false;
        for (bi, lane) in lanes.into_iter().enumerate() {
            if cancels[lane.req_index].is_cancelled() {
                any_cancelled = true;
                on_event(
                    lane.req_index,
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: sched.generated(lane.seq).len(),
                    },
                );
            } else {
                keep_cancel.push(bi as i32);
                surviving.push(lane);
            }
        }
        lanes = surviving;
        if lanes.is_empty() {
            break;
        }
        if any_cancelled {
            cache.retain_sequences(&keep_cancel)?;
        }

        let b = lanes.len();
        let cache_width = lanes[0].valid_cols.len();
        let mut max_rem = 0usize;
        let mut lane_draft_caps = Vec::with_capacity(b);
        for l in &lanes {
            let rem = l
                .max_new_tokens
                .saturating_sub(sched.generated(l.seq).len());
            max_rem = max_rem.max(rem);
            lane_draft_caps.push(draft_depth.min(rem.saturating_sub(1)));
        }
        if max_rem == 0 {
            break;
        }
        let k_step = lane_draft_caps.iter().copied().max().unwrap_or(0);

        // Step A: draft up to each lane's `lane_draft_caps[bi]` (`<= k_step`) candidate tokens.
        let mut lane_drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(k_step); b];
        let mut lane_draft_dists: Vec<Vec<Vec<(i32, f32)>>> = vec![Vec::with_capacity(k_step); b];
        let mut lane_draft_stopped: Vec<bool> =
            lane_draft_caps.iter().map(|&cap| cap == 0).collect();

        if k_step > 0 {
            let shared_kv = target.gemma4_shared_kv_from_cache(&cache).ok_or_else(|| {
                Error::Msg("generate_gemma4_speculative_batch: target shared KV missing".into())
            })?;
            let full_kv_len = shared_kv.full_k.dim(2)?;
            let sliding_kv_len = shared_kv.sliding_k.dim(2)?;
            if full_kv_len != cache_width || sliding_kv_len != cache_width {
                return Err(Error::Msg(format!(
                    "generate_gemma4_speculative_batch: cache width mismatch (track={cache_width}, full={full_kv_len}, sliding={sliding_kv_len})"
                )));
            }

            let mut flat_valid = Vec::with_capacity(b * cache_width);
            let mut flat_col_pos = Vec::with_capacity(b * cache_width);
            let mut cur_lens = Vec::with_capacity(b);
            for lane in &lanes {
                flat_valid.extend_from_slice(&lane.valid_cols);
                flat_col_pos.extend_from_slice(&lane.col_rope_pos);
                cur_lens.push(lane.seq_len);
            }
            let (asst_full_mask, asst_sliding_mask) = assistant.build_attention_masks(
                b,
                full_kv_len,
                sliding_kv_len,
                Some(&flat_valid),
                Some((&flat_col_pos, &cur_lens)),
            )?;
            let all_greedy = lanes.iter().all(|l| is_plain_greedy(&l.sampling));
            let vocab = assistant.config().vocab_size;

            let hidden_refs: Vec<&Tensor> = lanes.iter().map(|l| &l.last_hidden).collect();
            let mut hidden_batch = Tensor::cat(&hidden_refs, 0)?; // [B, 1, backbone]
            let mut cur_toks: Vec<i32> = lanes.iter().map(|l| l.next_token).collect();
            let mut draft_histories: Vec<Vec<i32>> =
                lanes.iter().map(|l| l.history.clone()).collect();

            for step in 0..k_step {
                let tok_u32: Vec<u32> = cur_toks.iter().map(|&t| t.max(0) as u32).collect();
                let tok_ids = Tensor::from_vec(tok_u32, (b, 1), device)?;
                let tok_embs = target.embed(&tok_ids)?;
                let step_in = Gemma4Assistant::concat_step_inputs(&tok_embs, &hidden_batch)?;
                let out = assistant.forward_step_embeds_with_masks(
                    &step_in,
                    &cur_lens,
                    &shared_kv,
                    asst_full_mask.as_ref(),
                    asst_sliding_mask.as_ref(),
                )?;
                let logits_2d = out.logits.reshape((b, vocab))?;

                if all_greedy {
                    let next_ids = argmax_rows_tensor(&logits_2d)?.to_vec1::<u32>()?;
                    for bi in 0..b {
                        if lane_draft_stopped[bi] {
                            continue;
                        }
                        let d = next_ids[bi] as i32;
                        lane_drafts[bi].push(d);
                        cur_toks[bi] = d;
                        if lanes[bi].stop_tokens.contains(&d)
                            || lane_drafts[bi].len() >= lane_draft_caps[bi]
                        {
                            lane_draft_stopped[bi] = true;
                        }
                    }
                } else {
                    for bi in 0..b {
                        if lane_draft_stopped[bi] {
                            continue;
                        }
                        let row = logits_2d.narrow(0, bi, 1)?;
                        let lane = &mut lanes[bi];
                        let d = if lane.sampling.temperature <= 0.0 {
                            let tok = sample(
                                &row,
                                &draft_histories[bi],
                                &lane.sampling,
                                &mut lane.rng,
                                None,
                            )?;
                            lane_draft_dists[bi].push(Vec::new());
                            tok
                        } else {
                            let dist = shaped_candidates(
                                &row,
                                &draft_histories[bi],
                                &lane.sampling,
                                None,
                            )?;
                            let fallback = dist.first().map(|&(t, _)| t).unwrap_or(0);
                            let tok = sample_weighted(&dist, lane.rng.next_f32(), fallback);
                            lane_draft_dists[bi].push(dist);
                            tok
                        };
                        lane_drafts[bi].push(d);
                        draft_histories[bi].push(d);
                        cur_toks[bi] = d;
                        if lane.stop_tokens.contains(&d)
                            || lane_drafts[bi].len() >= lane_draft_caps[bi]
                        {
                            lane_draft_stopped[bi] = true;
                        }
                    }
                }

                if step + 1 < k_step {
                    if lane_draft_stopped.iter().all(|&s| s) {
                        break;
                    }
                    hidden_batch = out.last_hidden_state;
                }
            }
        }

        // Step B: batched target verify `[cur, d_0 .. d_{k_step-1}]` with explicit masks.
        let q_len = 1 + k_step;
        let new_cache_width = cache_width + q_len;
        let mut verify_ids_vec = Vec::with_capacity(b * q_len);
        let mut verify_positions = Vec::with_capacity(b * q_len);
        let mut full_vals = vec![MASK_NEG; b * q_len * new_cache_width];
        let mut sliding_vals = vec![MASK_NEG; b * q_len * new_cache_width];

        for (bi, lane) in lanes.iter().enumerate() {
            verify_ids_vec.push(lane.next_token.max(0) as u32);
            for t in 0..k_step {
                let d = lane_drafts[bi].get(t).copied().unwrap_or(0);
                verify_ids_vec.push(d.max(0) as u32);
            }
            for qi in 0..q_len {
                let q_pos = i64::from(lane.seq_len) + qi as i64;
                verify_positions.push(lane.seq_len + qi as i32);
                let row_off = (bi * q_len + qi) * new_cache_width;
                for kj in 0..cache_width {
                    if lane.valid_cols[kj] {
                        full_vals[row_off + kj] = 0.0;
                        let k_pos = i64::from(lane.col_rope_pos[kj]);
                        if k_pos >= 0 && (q_pos - k_pos) < sliding_window {
                            sliding_vals[row_off + kj] = 0.0;
                        }
                    }
                }
                for t in 0..=qi {
                    full_vals[row_off + cache_width + t] = 0.0;
                    if ((qi - t) as i64) < sliding_window {
                        sliding_vals[row_off + cache_width + t] = 0.0;
                    }
                }
            }
        }

        let verify_ids = Tensor::from_vec(verify_ids_vec, (b, q_len), device)?;
        let full_mask =
            Tensor::from_vec(full_vals, (b, 1, q_len, new_cache_width), device)?.to_dtype(dtype)?;
        let sliding_mask = Tensor::from_vec(sliding_vals, (b, 1, q_len, new_cache_width), device)?
            .to_dtype(dtype)?;
        let (verify_logits, verify_hidden_opt) = target.decode_logits_verify_explicit(
            &verify_ids,
            &mut cache,
            &verify_positions,
            AttnMask::Additive(&full_mask),
            Some(&sliding_mask),
            true,
        )?;
        let verify_hidden = verify_hidden_opt.ok_or_else(|| {
            Error::Msg("generate_gemma4_speculative_batch: target verify hidden missing".into())
        })?;

        // Step C: lossless acceptance per lane + truncate cache + retire finished lanes.
        struct VerifiedLane {
            accepted: usize,
            bonus: Option<i32>,
            hit_stop_in_accepted: bool,
            kept: usize,
        }
        let mut verified = Vec::with_capacity(b);
        for (bi, lane) in lanes.iter_mut().enumerate() {
            meta[lane.req_index].decode_steps += 1;
            let lane_logits = verify_logits.i(bi)?; // [q_len, vocab]
            let proposed_n = lane_drafts[bi].len();
            meta[lane.req_index].stats.forwards += 1;
            meta[lane.req_index].stats.verify_steps += 1;
            meta[lane.req_index].stats.proposed += proposed_n;

            let mut accepted = 0usize;
            let mut bonus = None;
            let mut hit_stop = false;
            if is_plain_greedy(&lane.sampling) {
                let target_argmax = argmax_rows_tensor(&lane_logits)?.to_vec1::<u32>()?;
                for (step, &d) in lane_drafts[bi].iter().enumerate() {
                    let t_tok = target_argmax[step] as i32;
                    if t_tok == d {
                        accepted += 1;
                        if lane.stop_tokens.contains(&d) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        bonus = Some(t_tok);
                        break;
                    }
                }
                if !hit_stop && bonus.is_none() {
                    bonus = Some(target_argmax[proposed_n] as i32);
                }
            } else if lane.sampling.temperature <= 0.0 {
                // Penalized greedy (`temperature <= 0.0` with repetition/presence penalties):
                // verify exact penalized-argmax equivalence without invoking `shaped_candidates`.
                let mut sim_history = lane.history.clone();
                for (step, &d) in lane_drafts[bi].iter().enumerate() {
                    let row = lane_logits.narrow(0, step, 1)?;
                    let t_tok = sample(&row, &sim_history, &lane.sampling, &mut lane.rng, None)?;
                    if t_tok == d {
                        accepted += 1;
                        sim_history.push(d);
                        if lane.stop_tokens.contains(&d) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        bonus = Some(t_tok);
                        break;
                    }
                }
                if !hit_stop && bonus.is_none() {
                    let row = lane_logits.narrow(0, proposed_n, 1)?;
                    bonus = Some(sample(
                        &row,
                        &sim_history,
                        &lane.sampling,
                        &mut lane.rng,
                        None,
                    )?);
                }
            } else {
                let mut sim_history = lane.history.clone();
                let mut rejected = false;
                for (step, &d) in lane_drafts[bi].iter().enumerate() {
                    let row = lane_logits.narrow(0, step, 1)?;
                    let target_dist = shaped_candidates(&row, &sim_history, &lane.sampling, None)?;
                    let u_accept = lane.rng.next_f32();
                    let u_resample = lane.rng.next_f32();
                    match accept_token(
                        &target_dist,
                        &lane_draft_dists[bi][step],
                        d,
                        u_accept,
                        u_resample,
                    ) {
                        Acceptance::Accepted(tok) => {
                            accepted += 1;
                            sim_history.push(tok);
                            if lane.stop_tokens.contains(&tok) {
                                hit_stop = true;
                                break;
                            }
                        }
                        Acceptance::Rejected(tok) => {
                            bonus = Some(tok);
                            rejected = true;
                            break;
                        }
                    }
                }
                if !rejected && !hit_stop {
                    let row = lane_logits.narrow(0, proposed_n, 1)?;
                    let bonus_dist = shaped_candidates(&row, &sim_history, &lane.sampling, None)?;
                    let fallback = bonus_dist.first().map(|&(t, _)| t).unwrap_or(0);
                    bonus = Some(sample_weighted(&bonus_dist, lane.rng.next_f32(), fallback));
                }
            }
            verified.push(VerifiedLane {
                accepted,
                bonus,
                hit_stop_in_accepted: hit_stop,
                kept: 1 + accepted,
            });
        }

        let max_kept = verified.iter().map(|v| v.kept).max().unwrap_or(1);
        cache.truncate((cache_width + max_kept) as i32)?;

        let mut keep_lanes = Vec::with_capacity(b);
        let mut next_lanes = Vec::with_capacity(b);
        for (bi, mut lane) in lanes.into_iter().enumerate() {
            let v = &verified[bi];
            meta[lane.req_index].stats.accepted += v.accepted;
            if v.accepted < lane_drafts[bi].len() {
                meta[lane.req_index].stats.direct_rollbacks += 1;
            }

            let mut done = false;
            for &d in &lane_drafts[bi][..v.accepted] {
                if let LaneStep::Done = record_lane_token(
                    &mut sched,
                    lane.seq,
                    lane.req_index,
                    d,
                    &mut lane.history,
                    &mut lane.next_token,
                    on_event,
                ) {
                    done = true;
                    break;
                }
            }
            if !done && !v.hit_stop_in_accepted {
                if let Some(b_tok) = v.bonus {
                    if let LaneStep::Done = record_lane_token(
                        &mut sched,
                        lane.seq,
                        lane.req_index,
                        b_tok,
                        &mut lane.history,
                        &mut lane.next_token,
                        on_event,
                    ) {
                        done = true;
                    }
                }
            }
            if done {
                continue;
            }

            lane.last_hidden = verify_hidden
                .narrow(0, bi, 1)?
                .narrow(1, v.accepted, 1)?
                .contiguous()?;
            for col in 0..max_kept {
                if col < v.kept {
                    lane.valid_cols.push(true);
                    lane.col_rope_pos.push(lane.seq_len + col as i32);
                } else {
                    lane.valid_cols.push(false);
                    lane.col_rope_pos.push(-1);
                }
            }
            lane.seq_len += v.kept as i32;
            keep_lanes.push(bi as i32);
            next_lanes.push(lane);
        }

        if next_lanes.is_empty() {
            break;
        }
        if keep_lanes.len() < b {
            cache.retain_sequences(&keep_lanes)?;
        }
        lanes = next_lanes;
    }

    Ok(finish_outcome(
        n_reqs,
        &seq_ids,
        &sched,
        meta,
        draft_depth as u32,
    ))
}

fn finish_outcome(
    n_reqs: usize,
    seq_ids: &[SeqId],
    sched: &Scheduler,
    meta: Vec<LaneOutcomeMeta>,
    draft_depth: u32,
) -> BatchedGemma4SpeculativeOutcome {
    let mut outputs = Vec::with_capacity(n_reqs);
    let mut prefill_forwards = Vec::with_capacity(n_reqs);
    let mut decode_steps = Vec::with_capacity(n_reqs);
    let mut speculative = Vec::with_capacity(n_reqs);
    for (ri, m) in meta.into_iter().enumerate() {
        let seq = seq_ids[ri];
        let finish_reason = match sched.finish_reason(seq) {
            Some(CoreFinish::Stop) => FinishReason::StopToken,
            Some(CoreFinish::Length) => FinishReason::MaxTokens,
            _ => FinishReason::Cancelled,
        };
        outputs.push(GenerationOutput {
            tokens: sched.generated(seq).to_vec(),
            finish_reason,
        });
        prefill_forwards.push(m.prefill_forwards);
        decode_steps.push(m.decode_steps);
        speculative.push(m.stats);
    }
    BatchedGemma4SpeculativeOutcome {
        batched: BatchedEmbedsOutcome {
            outputs,
            prefill_forwards,
            decode_steps,
        },
        speculative,
        draft_depth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    /// Simulate the exact physical KV width evolution of `generate_gemma4_speculative_batch`
    /// under an arbitrary per-round acceptance schedule `(round, lane) -> accepted_drafts` and
    /// return `(final_gen_cols, peak_verify_gen_cols)`.
    fn simulate_physical_gen_cols(
        max_new_tokens: &[u32],
        draft_depth: usize,
        mut accepted_for: impl FnMut(usize, usize, usize) -> usize,
    ) -> (u64, u64) {
        let mut remaining: Vec<usize> = max_new_tokens
            .iter()
            .filter_map(|&g| (g > 1).then_some((g - 1) as usize))
            .collect();
        let mut cache_gen_cols = 0u64;
        let mut peak_verify_cols = 0u64;
        let mut round = 0usize;
        while !remaining.is_empty() {
            let caps: Vec<usize> = remaining
                .iter()
                .map(|&rem| draft_depth.min(rem.saturating_sub(1)))
                .collect();
            let k_step = caps.iter().copied().max().unwrap_or(0);
            let q_len = 1 + k_step;
            peak_verify_cols = peak_verify_cols.max(cache_gen_cols + q_len as u64);

            let mut max_kept = 1usize;
            let mut next_rem = Vec::with_capacity(remaining.len());
            for (lane_idx, (&rem, &cap)) in remaining.iter().zip(&caps).enumerate() {
                let acc = accepted_for(round, lane_idx, cap).min(cap);
                let kept = 1 + acc;
                max_kept = max_kept.max(kept);
                let produced = kept.min(rem);
                if rem > produced {
                    next_rem.push(rem - produced);
                }
            }
            cache_gen_cols += max_kept as u64;
            remaining = next_rem;
            round += 1;
        }
        (cache_gen_cols, peak_verify_cols)
    }

    #[test]
    fn gemma4_batch_long_vision_span_matches_shared_sliding_vision_mask() {
        // Vision span of length 6 strictly exceeds `sliding_window = 3` (mirrors 1120 soft tokens
        // vs 1024 sliding window on 31B/26B). Future tokens in the same vision block must remain
        // unmasked (`0.0`), while past tokens strictly older than `sliding_window` stay masked.
        let r0 = [-1, 0, 0, 0, 0, 0, 0, -1];
        let r1 = [-1, -1];
        let mask = crate::models::llama::build_gemma4_sliding_vision_mask(
            &[&r0, &r1],
            &[0, 6],
            8,
            3,
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        let flat = mask.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let at = |b: usize, q: usize, k: usize| flat[(b * 8 + q) * 8 + k];

        // Query at start of vision span (`q = 1`) attends all future tokens `k = 2..=6` in the
        // same vision block, including `k = 4, 5, 6` where `k - q >= sliding_window (3)`.
        for k in 0..=6 {
            assert_eq!(at(0, 1, k), 0.0, "q=1 must see k={k} in same vision block");
        }
        assert!(at(0, 1, 7) < -1e20, "q=1 must not see text after vision");

        // Query at end of vision span (`q = 6`) obeys the causal lower bound `k > q - window`:
        // masks `k = 0..=3`, allows `k = 4, 5, 6`.
        for k in 0..=3 {
            assert!(at(0, 6, k) < -1e20, "q=6 must mask k={k} outside window");
        }
        for k in 4..=6 {
            assert_eq!(at(0, 6, k), 0.0, "q=6 must see k={k} inside window");
        }

        // Text-only rows report `has_gemma4_vision_blocks == false` so `CausalLm::gemma4_sliding_mask`
        // skips allocating a redundant `[B, 1, mp, mp]` prefill sliding mask.
        assert!(!crate::models::llama::has_gemma4_vision_blocks(&r1));
        assert!(crate::models::llama::has_gemma4_vision_blocks(&r0));
    }

    #[test]
    fn gemma4_speculative_batch_physical_gen_cap_covers_alternating_acceptance_gaps() {
        // Depth = 3, 2 lanes alternating full accept (kept=4) and zero accept (kept=1):
        // physical width grows past `max_gen = 20` due to permanent invalid gaps, yet stays
        // strictly within `physical_gen_cap` (final) and `physical_gen_cap + depth` (peak verify).
        let gens_2 = [20u32, 20u32];
        let depth = 3u32;
        let cap_2 = gemma4_speculative_batch_physical_gen_cap(&gens_2, depth);
        assert_eq!(cap_2, 40);
        let (final_2, peak_2) =
            simulate_physical_gen_cols(&gens_2, depth as usize, |round, lane, cap| {
                if round % 2 == lane % 2 {
                    cap
                } else {
                    0
                }
            });
        assert!(
            final_2 > 20,
            "alternating gaps must exceed single-lane max_gen=20 (got {final_2})"
        );
        assert!(
            final_2 <= cap_2,
            "final physical gen cols {final_2} exceeded cap {cap_2}"
        );
        assert!(
            peak_2 <= cap_2 + u64::from(depth),
            "peak verify gen cols {peak_2} exceeded cap+depth {}",
            cap_2 + u64::from(depth)
        );

        // 8 lanes with `g = 16`, `depth = 3`: `round_cap = 16 * 4 = 64 < sum_g = 128`.
        let gens_8 = [16u32; 8];
        let cap_8 = gemma4_speculative_batch_physical_gen_cap(&gens_8, depth);
        assert_eq!(cap_8, 64);
        let (final_8, peak_8) =
            simulate_physical_gen_cols(&gens_8, depth as usize, |round, lane, cap| {
                if round % 8 == lane % 8 {
                    cap
                } else {
                    0
                }
            });
        assert!(final_8 > 16 && final_8 <= cap_8);
        assert!(peak_8 <= cap_8 + u64::from(depth));

        // Heterogeneous lengths `[5, 12, 30]`, `depth = 4`: `sum_g = 47 < 30 * 5 = 150`.
        let gens_het = [5u32, 12u32, 30u32];
        let cap_het = gemma4_speculative_batch_physical_gen_cap(&gens_het, 4);
        assert_eq!(cap_het, 47);
        let (final_het, peak_het) =
            simulate_physical_gen_cols(
                &gens_het,
                4,
                |round, lane, cap| {
                    if (round + lane) % 3 == 0 {
                        cap
                    } else {
                        0
                    }
                },
            );
        assert!(final_het <= cap_het);
        assert!(peak_het <= cap_het + 4);
    }
}
