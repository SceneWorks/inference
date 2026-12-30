//! Attention leaves: grouped-query KV expansion and a scaled-dot-product-attention wrapper.
//!
//! The decoders run GQA — fewer KV heads than query heads — so cached K/V must be expanded to the
//! query head count before attention. [`repeat_kv`] is the `[b, hkv, s, hd] -> [b, hkv*groups, s, hd]`
//! head expansion the mlx-gen stacks use. [`sdpa`] wraps MLX's fused `scaled_dot_product_attention`,
//! exposing the two masking modes the references need: implicit bottom-right [`AttnMask::Causal`]
//! (decode) and an explicit [`AttnMask::Additive`] mask (the block-causal / bidirectional paths).

use mlx_layers::attention::AttentionOp;
use mlx_rs::{Array, Dtype};

use crate::error::Result;

#[cfg(any(test, feature = "campaign"))]
pub(crate) use mlx_layers::attention::SDPA_PREFILL_BLOCK_QLEN;
#[cfg(test)]
use mlx_layers::attention::{
    causal_mask, gqa_factor, pre_sc24442_route, prefill_tiles, sliding_mask_tile,
    sliding_tile_keys, unfused_tile_rows, vector_kernel_serves, MASK_NEG,
    SDPA_UNFUSED_TILE_BUDGET_BYTES, SDPA_VECTOR_MAX_QUERY_HEAD_ROWS,
};
pub(crate) use mlx_layers::attention::{
    prefill_attention_tile_bytes, sdpa_route, vector_verify_rows, MLX_SDPA_VECTOR_MAX_QLEN,
    SDPA_EVAL_GROUP_QLEN, SDPA_MAX_FUSED_QLEN,
};

/// How attention should be masked.
#[derive(Debug, Clone, Copy)]
pub enum AttnMask<'a> {
    /// No mask (fully bidirectional) — e.g. a vision tower.
    None,
    /// Implicit causal mask. MLX aligns the `q_len` queries to the bottom-right of the cached
    /// keys, so query `r` attends keys `0..=offset+r` — exactly right for cached decode.
    Causal,
    /// An explicit additive mask broadcast over the score tensor (`0` keep, `-inf` block).
    Additive(&'a Array),
    /// **Sliding-window** causal mask (Gemma 4's `sliding_attention` layers): causal *and* limited to
    /// the `window` most recent keys, so query `q` sees key `j` iff `0 <= q − j < window` (the
    /// query's own position counts toward the window). Queries are bottom-right aligned over the
    /// cached keys like [`AttnMask::Causal`], so a cached decode step attends the tail of its cache.
    ///
    /// MLX's fused kernel has no sliding mode, so [`sdpa`] / [`sdpa_capped`] materialize this into an
    /// additive mask ([`sliding_causal_mask`]) before dispatching.
    SlidingCausal {
        /// Number of most-recent keys a query may attend, inclusive of its own position. A window
        /// `>= k_len` is exactly [`AttnMask::Causal`].
        window: i32,
    },
}

impl<'a> AttnMask<'a> {
    #[inline]
    pub(crate) fn to_layers(self) -> mlx_layers::attention::AttnMask<'a> {
        match self {
            AttnMask::None => mlx_layers::attention::AttnMask::None,
            AttnMask::Causal => mlx_layers::attention::AttnMask::Causal,
            AttnMask::Additive(a) => mlx_layers::attention::AttnMask::Additive(a),
            AttnMask::SlidingCausal { window } => {
                mlx_layers::attention::AttnMask::SlidingCausal { window }
            }
        }
    }
}

/// Expand grouped-query KV heads to the full query head count.
///
/// `x` is `[batch, n_kv_heads, seq, head_dim]`; the result is `[batch, n_kv_heads * groups, seq,
/// head_dim]` where `groups = n_query_heads / n_kv_heads`. `groups == 1` (MHA) is a no-op clone.
pub fn repeat_kv(x: &Array, groups: i32) -> Result<Array> {
    Ok(mlx_layers::attention::repeat_kv(x, groups)?)
}

/// Bidirectional SDPA over `[batch, heads, seq, head_dim]` tensors, optionally tiling the query
/// axis so each tile computes at most `max_scores` attention scores (`SW-7429` / `OPT-2`).
pub(crate) fn sdpa_bidirectional_within(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    max_scores: Option<usize>,
) -> Result<Array> {
    BidirectionalPrecision::Native.attend(queries, keys, values, scale, max_scores)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BidirectionalPrecision {
    Native,
    /// Glimmer vision uses FP32 (Q @ Kᵀ) * scale, softmax and @ V. MLX 0.32
    /// instead scales Q first on its vector route (D=96), and its fallback
    /// (D=16) additionally rounds the scores and probabilities to BF16.
    F32PostScale,
    /// FP32 logits and softmax. Narrow normalized probabilities before PV.
    F32Scores,
}

impl BidirectionalPrecision {
    fn tile_rows(self, row_scores: usize, max_scores: Option<usize>) -> i32 {
        let budget = max_scores.unwrap_or(usize::MAX);
        let rows = i32::try_from((budget / row_scores.max(1)).max(1)).unwrap_or(i32::MAX);
        match self {
            Self::Native | Self::F32Scores => rows,
            // Retain the vector query bound charged by prefill_attention_tile_bytes.
            Self::F32PostScale => rows.min(SDPA_MAX_FUSED_QLEN),
        }
    }

    pub(crate) fn attend(
        self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        max_scores: Option<usize>,
    ) -> Result<Array> {
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        use mlx_rs::ops::indexing::TryIndexOp;
        if self == Self::Native && max_scores.is_none() {
            return sdpa(queries, keys, values, scale, AttnMask::None);
        }
        let q_shape = queries.shape();
        let batch = q_shape[0].max(1) as usize;
        let heads = q_shape[1].max(1) as usize;
        let q_len = q_shape[2];
        let k_len = keys.shape()[2].max(1) as usize;
        let row_scores = batch.saturating_mul(heads).saturating_mul(k_len);
        let q_chunk = self.tile_rows(row_scores, max_scores);
        // Widen K/V once per independent segment, never per query tile.
        // Cast Q per tile. The arithmetic policy selects probability precision.
        let widened = if self != Self::Native {
            crate::decode::cancel::check_prefill()?;
            Some((
                keys.as_dtype(Dtype::Float32)?,
                values.as_dtype(Dtype::Float32)?,
            ))
        } else {
            None
        };
        let tile = |q: &Array| -> Result<Array> {
            if let Some((k, v)) = &widened {
                crate::decode::cancel::check_prefill()?;
                if self == Self::F32Scores {
                    return Ok(AttentionOp::attend_bhsd_f32_scores(q, k, v, scale)?);
                }
                Ok(AttentionOp::attend_gemv_fp32_post_scale_bhsd(
                    q, k, v, scale,
                )?)
            } else {
                sdpa(q, keys, values, scale, AttnMask::None)
            }
        };
        let exec = mlx_layers::exec_policy::MlxExecPolicy::new();
        if q_chunk >= q_len {
            let out = tile(queries)?;
            if widened.is_some() {
                // Release the full-precision planes before the next segment.
                exec.materialize(&out)?;
            }
            return Ok(out);
        }
        let mut outputs = Vec::with_capacity((q_len as usize).div_ceil(q_chunk as usize));
        for start in (0..q_len).step_by(q_chunk as usize) {
            let end = (start + q_chunk).min(q_len);
            let q_tile = queries.try_index((.., .., start..end, ..))?;
            let out_tile = tile(&q_tile)?;
            exec.materialize(&out_tile)?;
            outputs.push(out_tile);
        }
        let refs: Vec<&Array> = outputs.iter().collect();
        Ok(mlx_rs::ops::concatenate_axis(&refs, 2)?)
    }
}

/// Scaled-dot-product attention over `[batch, heads, seq, head_dim]` tensors.
///
/// Delegates through [`mlx_layers::attention::AttentionOp::attend_llm_with_hooks`] (`SW-6986`),
/// preserving native GQA and kernel-aware prefill tiling (`sc-20676` / `sc-24442`).
pub fn sdpa(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: AttnMask<'_>,
) -> Result<Array> {
    let route = sdpa_route(queries, keys, values);
    #[cfg(test)]
    let route = route_override::apply(queries, route);
    #[cfg(test)]
    let on_fused: Option<mlx_layers::attention::FusedCallHook<'_>> = Some(&kernel_tally::note);
    #[cfg(not(test))]
    let on_fused: Option<mlx_layers::attention::FusedCallHook<'_>> = None;
    Ok(AttentionOp::attend_llm_with_hooks(
        queries,
        keys,
        values,
        scale,
        mask.to_layers(),
        route,
        on_fused,
    )?)
}

#[cfg(test)]
type SdpaRoute = Option<(i32, i32)>;

/// Test-only routing override: replay the **pre-sc-24442** `sdpa` routing so a test can compare a
/// whole decoder's greedy output under the old and new dispatch in one process (no golden files).
///
/// Before sc-24442, `sdpa` sent `q_len > 8` × multi-head × power-of-2 `head_dim >= 64` calls through
/// 8-row tiles (the sc-7455 mitigation) and every other shape through one fused call.
#[cfg(test)]
pub(crate) mod route_override {
    use std::cell::Cell;

    use super::{pre_sc24442_route, SdpaRoute};
    use mlx_rs::Array;

    thread_local! {
        static PRE_SC24442: Cell<bool> = const { Cell::new(false) };
        static DIFFERING_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    /// Replace `route` with the pre-sc-24442 one inside [`with_pre_sc24442_routing`]; otherwise
    /// count the calls whose route differs from it (so a comparison can prove it exercised a change).
    pub(super) fn apply(queries: &Array, route: SdpaRoute) -> SdpaRoute {
        let old = pre_sc24442_route(queries);
        if PRE_SC24442.with(Cell::get) {
            return old;
        }
        if old != route {
            DIFFERING_CALLS.with(|c| c.set(c.get() + 1));
        }
        route
    }

    /// Run `f` with `sdpa` routed as before sc-24442 (on this thread).
    pub(crate) fn with_pre_sc24442_routing<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                PRE_SC24442.with(|p| p.set(false));
            }
        }
        PRE_SC24442.with(|p| p.set(true));
        let _reset = Reset;
        f()
    }

    /// Calls (on this thread) whose current route differs from the pre-sc-24442 one; resets the
    /// count.
    fn take_differing_calls() -> usize {
        DIFFERING_CALLS.with(|c| c.replace(0))
    }

    /// Largest last-position logit drift the routing change may cause. The decoders compute in
    /// bf16, whose logits (|logit| ~1–3 on the fixtures) carry an ulp of 0.008–0.016; a different
    /// kernel tiling reassociates the attention sums and moves a logit by about one ulp (measured
    /// max 0.0156). A wrong attention (a mis-sliced tile, a lost mask) moves them by far more.
    const LOGIT_DRIFT_TOL: f32 = 0.03125;

    /// What one fixture comparison saw; see [`assert_greedy_matches_pre_sc24442`].
    #[derive(Debug, Default, Clone, Copy)]
    pub(crate) struct GreedyComparison {
        /// Current-run `sdpa` calls whose route differs from the pre-sc-24442 one.
        pub differing_calls: usize,
        /// Steps whose greedy token was compared (reference top-2 margin above `2 ×` the drift
        /// bound, so no in-tolerance drift can flip it).
        pub compared_steps: usize,
        /// Steps skipped as near-ties: the reference's own top-2 margin is within the drift bound,
        /// so either token is a correct greedy pick for a bf16 decoder.
        pub tie_steps: usize,
    }

    impl std::ops::AddAssign for GreedyComparison {
        fn add_assign(&mut self, o: Self) {
            self.differing_calls += o.differing_calls;
            self.compared_steps += o.compared_steps;
            self.tie_steps += o.tie_steps;
        }
    }

    /// Greedy-decode `steps` tokens (the first from the `prompt` prefill, the rest from cached
    /// single-token steps) under the pre-sc-24442 routing, then replay the same token sequence under
    /// the current routing with a fresh cache. At every step the last-position logits must agree
    /// within [`LOGIT_DRIFT_TOL`], and the current routing must pick the reference's greedy token
    /// unless the reference itself is a near-tie (top-2 margin `<= 2 × LOGIT_DRIFT_TOL`). With the
    /// inputs replayed, agreement at every step is exactly "the same greedy tokens" for a
    /// free-running decode. `decode(ids, cache, offset)` returns the last position's logits.
    pub(crate) fn assert_greedy_matches_pre_sc24442<C>(
        label: &str,
        prompt: &[i32],
        steps: usize,
        new_cache: impl Fn() -> C,
        decode: impl Fn(&Array, &mut C, i32) -> Array,
    ) -> GreedyComparison {
        let argmax = |l: &[f32]| {
            l.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i32)
                .unwrap()
        };
        let run = |replay: Option<&[i32]>| {
            let mut cache = new_cache();
            let (mut ids, mut offset) = (prompt.to_vec(), 0);
            let mut logits = Vec::new();
            for step in 0..steps {
                let input = Array::from_slice(&ids, &[1, ids.len() as i32]);
                let out = decode(&input, &mut cache, offset)
                    .as_dtype(mlx_rs::Dtype::Float32)
                    .unwrap()
                    .reshape(&[-1])
                    .unwrap();
                let host = out.as_slice::<f32>().to_vec();
                offset += ids.len() as i32;
                ids = vec![replay.map_or_else(|| argmax(&host), |r| r[step])];
                logits.push(host);
            }
            logits
        };
        let stream = mlx_rs::Stream::gpu();
        let on_stream =
            |f: &dyn Fn() -> Vec<Vec<f32>>| mlx_rs::with_new_default_stream(stream.clone(), f);
        take_differing_calls();
        let old_logits = on_stream(&|| with_pre_sc24442_routing(|| run(None)));
        let old_tokens: Vec<i32> = old_logits.iter().map(|l| argmax(l)).collect();
        let new_logits = on_stream(&|| run(Some(&old_tokens)));
        let mut seen = GreedyComparison {
            differing_calls: take_differing_calls(),
            ..Default::default()
        };

        for (step, (old, new)) in old_logits.iter().zip(&new_logits).enumerate() {
            let mut sorted = old.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] <= 2.0 * LOGIT_DRIFT_TOL {
                seen.tie_steps += 1;
            } else {
                seen.compared_steps += 1;
                assert_eq!(
                    argmax(new),
                    old_tokens[step],
                    "{label}: step {step} greedy token changed with the sdpa routing"
                );
            }
            let drift = old
                .iter()
                .zip(new)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                drift <= LOGIT_DRIFT_TOL,
                "{label}: step {step} logits drifted {drift} with the sdpa routing"
            );
        }
        seen
    }
}

/// Test-only record of the MLX SDPA kernel every fused call reaches, so a test can prove which
/// kernel a decoder's attention — a speculative verify's above all — actually ran (epic sc-24432
/// AT1): the production vector / full kernels, or MLX's score-materializing fallback.
#[cfg(test)]
pub(crate) mod kernel_tally {
    use std::cell::RefCell;

    use mlx_rs::Array;

    use super::{
        gqa_factor, vector_kernel_serves, MLX_SDPA_VECTOR_MAX_QLEN, SDPA_VECTOR_MAX_QUERY_HEAD_ROWS,
    };

    /// The MLX 0.32 kernel one fused call reaches (`ScaledDotProductAttention::use_fallback`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum SdpaKernel {
        /// The single-pass vector (decode) kernel.
        Vector,
        /// The fused full (steel) kernel.
        Full,
        /// MLX's unfused, score-materializing fallback.
        Fallback,
    }

    /// One fused call: its query/key head dim, query rows and the kernel it reached.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct SdpaCall {
        pub head_dim: i32,
        pub q_len: i32,
        pub kernel: SdpaKernel,
    }

    thread_local! {
        static CALLS: RefCell<Option<Vec<SdpaCall>>> = const { RefCell::new(None) };
    }

    /// The kernel MLX runs a `[b, hq, q_len, qd]` × `[b, hkv, k_len, qd]` × `[…, vd]` call on.
    pub(crate) fn kernel(queries: &Array, keys: &Array, values: &Array) -> SdpaKernel {
        let (hq, q_len, qd) = (queries.shape()[1], queries.shape()[2], queries.shape()[3]);
        let (hkv, k_len, vd) = (keys.shape()[1], keys.shape()[2], values.shape()[3]);
        if q_len <= MLX_SDPA_VECTOR_MAX_QLEN
            && q_len <= k_len
            && q_len * gqa_factor(hq, hkv) <= SDPA_VECTOR_MAX_QUERY_HEAD_ROWS
            && vector_kernel_serves(qd, vd, gqa_factor(hq, hkv))
        {
            SdpaKernel::Vector
        } else if q_len > MLX_SDPA_VECTOR_MAX_QLEN && qd == vd && matches!(qd, 64 | 80 | 128) {
            SdpaKernel::Full
        } else {
            SdpaKernel::Fallback
        }
    }

    /// Note one fused call, when a [`record`] is running on this thread.
    pub(super) fn note(queries: &Array, keys: &Array, values: &Array) {
        CALLS.with(|calls| {
            if let Some(calls) = calls.borrow_mut().as_mut() {
                calls.push(SdpaCall {
                    head_dim: queries.shape()[3],
                    q_len: queries.shape()[2],
                    kernel: kernel(queries, keys, values),
                });
            }
        });
    }

    /// Run `f`, returning its result and every fused SDPA call it made on this thread.
    pub(crate) fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<SdpaCall>) {
        struct Stop;
        impl Drop for Stop {
            fn drop(&mut self) {
                CALLS.with(|calls| calls.borrow_mut().take());
            }
        }
        CALLS.with(|calls| *calls.borrow_mut() = Some(Vec::new()));
        let stop = Stop;
        let out = f();
        let calls = CALLS.with(|calls| calls.borrow_mut().take().unwrap_or_default());
        drop(stop);
        (out, calls)
    }
}

#[cfg(test)]
fn sdpa_tiled_prefill(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: AttnMask<'_>,
    rows: i32,
    eval_rows: i32,
) -> Result<Array> {
    Ok(AttentionOp::attend_llm_with_hooks(
        queries,
        keys,
        values,
        scale,
        mask.to_layers(),
        Some((rows, eval_rows)),
        Some(&kernel_tally::note),
    )?)
}

/// Convenience: causal attention (the decode default).
pub fn sdpa_causal(queries: &Array, keys: &Array, values: &Array, scale: f32) -> Result<Array> {
    sdpa(queries, keys, values, scale, AttnMask::Causal)
}

/// Scaled-dot-product attention with optional Gemma-2 score soft-cap, dispatching to the fused MLX
/// kernel when it can serve the case and an explicit eager path otherwise.
pub fn sdpa_capped(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    softcap: Option<f32>,
    mask: AttnMask<'_>,
) -> Result<Array> {
    let q_hd = queries.shape()[3];
    let v_hd = values.shape()[3];
    if softcap.is_none() && q_hd == v_hd {
        return sdpa(queries, keys, values, scale, mask);
    }
    Ok(AttentionOp::attend_llm_eager(
        queries,
        keys,
        values,
        scale,
        softcap,
        mask.to_layers(),
    )?)
}

#[cfg(test)]
fn sdpa_eager(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    softcap: Option<f32>,
    mask: AttnMask<'_>,
) -> Result<Array> {
    Ok(AttentionOp::attend_llm_eager(
        queries,
        keys,
        values,
        scale,
        softcap,
        mask.to_layers(),
    )?)
}

/// The additive **sliding-window** causal mask `[1, 1, q_len, k_len]` (`0` keep / a large finite
/// negative to block) — Gemma 4's `sliding_attention` layers.
pub fn sliding_causal_mask(q_len: i32, k_len: i32, window: i32) -> Result<Array> {
    Ok(mlx_layers::attention::sliding_causal_mask(
        q_len, k_len, window,
    )?)
}

/// The additive symmetric **bidirectional** sliding-window mask `[1, 1, q_len, k_len]` (`0` keep /
/// a large finite negative to block) — Gemma 4 `use_bidirectional_attention: "all"` and
/// bidirectional encoder taps on sliding-window layers.
pub fn sliding_bidirectional_mask(q_len: i32, k_len: i32, window: i32) -> Result<Array> {
    Ok(mlx_layers::attention::sliding_bidirectional_mask(
        q_len, k_len, window,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};

    #[test]
    fn glimmer_vision_attention_preserves_score_budget() {
        // MLX 0.32 falls back to native-dtype scores for the tiny ViT,
        // and pre-scales Q in the vector kernel for the full ViT.
        assert!(!vector_kernel_serves(16, 16, 1));
        assert!(vector_kernel_serves(96, 96, 1));
        let mode = BidirectionalPrecision::F32PostScale;
        assert_eq!(mode.tile_rows(16, Some(48)), 3);
        assert_eq!(mode.tile_rows(16, Some(1)), 1);
        assert_eq!(BidirectionalPrecision::Native.tile_rows(16, Some(320)), 20);
        let heads = core_llm::glimmer::VISION_HEADS;
        let cap = crate::models::qwen35::qwen4::SMALL_ATTN_SCORES;
        for n in [8, 32, 1024, 4 * core_llm::glimmer::MAX_IMAGE_TOKENS] {
            let tile = n.min(mode.tile_rows(n * heads, Some(cap)) as usize);
            assert!(tile * n * heads <= cap);
            // Three eager score planes; no dense mask and no KV expansion.
            let bytes =
                prefill_attention_tile_bytes(n as u64, heads as u64, heads as u64, 96, 4).unwrap();
            assert!(bytes >= (tile * n * heads * 3 * 4) as u64);
        }
    }

    #[test]
    fn repeat_kv_noop_for_one_group() {
        let x = Array::from_slice(
            &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 2, 3, 4],
        );
        let y = repeat_kv(&x, 1).unwrap();
        assert_eq!(y.shape(), &[1, 2, 3, 4]);
    }

    #[test]
    fn repeat_kv_expands_head_axis() {
        let x = Array::from_slice(
            &(0..16).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 2, 2, 4],
        );
        let y = repeat_kv(&x, 4).unwrap();
        assert_eq!(y.shape(), &[1, 8, 2, 4]);
    }

    #[test]
    fn repeat_kv_duplicates_each_head() {
        // Two KV heads, head_dim 2, seq 1: head0 = [0,1], head1 = [2,3].
        let x = Array::from_slice(&[0.0f32, 1.0, 2.0, 3.0], &[1, 2, 1, 2]);
        let y = repeat_kv(&x, 2).unwrap(); // [1, 4, 1, 2]
        let h = y.as_slice::<f32>().to_vec();
        // groups are adjacent: head0,head0,head1,head1
        assert_eq!(h, vec![0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0]);
    }

    #[test]
    fn sdpa_causal_runs_and_shapes() {
        // [b=1, heads=1, seq=2, hd=4]
        let q = Array::from_slice(
            &(0..8).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            &[1, 1, 2, 4],
        );
        let out = sdpa_causal(&q, &q, &q, 0.5).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2, 4]);
    }

    fn randf(shape: &[i32], seed: u64) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let mut s = seed;
        let data: Vec<f32> = (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        Array::from_slice(&data, shape)
    }

    /// Host readback in logical row-major order ([`crate::primitives::nn::to_f32_host`]). MLX's
    /// fused full attention kernel returns a transposed view (strides `[L·H·D, D, H·D, 1]`), and a
    /// raw `as_slice` returns the physical buffer — the misread behind sc-7430.
    fn host_f32(a: &Array) -> Vec<f32> {
        crate::primitives::nn::to_f32_host(a).unwrap()
    }

    /// Query rows a long-prompt reference checks: both ends plus interior rows around every
    /// `boundary` (tile edges), deduplicated. Short prompts check every row.
    fn check_rows(q_len: usize, boundaries: &[usize]) -> Vec<usize> {
        if q_len <= 64 {
            return (0..q_len).collect();
        }
        let mut rows: Vec<usize> = (0..4).chain(q_len - 4..q_len).collect();
        rows.extend((1..8).map(|i| i * q_len / 8));
        for &b in boundaries.iter().filter(|&&b| b > 0 && b < q_len) {
            rows.extend([b - 1, b]);
        }
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// f64 host GQA attention for the listed query rows only, over the dtype-rounded inputs
    /// (`host_f32` of the MLX arrays), so the comparison measures kernel error, not input rounding.
    /// Returns `(logical output index, value)` pairs. Causal aligns queries bottom-right.
    fn host_attn_rows(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        causal: bool,
        rows: &[usize],
    ) -> Vec<(usize, f32)> {
        let (qs, ks) = (q.shape(), k.shape());
        let (h, ql, hd) = (qs[1] as usize, qs[2] as usize, qs[3] as usize);
        let (hkv, kl) = (ks[1] as usize, ks[2] as usize);
        let (qh, kh, vh) = (host_f32(q), host_f32(k), host_f32(v));
        let mut out = Vec::with_capacity(h * rows.len() * hd);
        for head in 0..h {
            let kb = (head / (h / hkv)) * kl * hd;
            for &i in rows {
                let jmax = if causal { kl - ql + i } else { kl - 1 };
                let qrow = &qh[(head * ql + i) * hd..][..hd];
                let logits: Vec<f64> = (0..=jmax)
                    .map(|j| {
                        let krow = &kh[kb + j * hd..][..hd];
                        let dot: f64 = qrow
                            .iter()
                            .zip(krow)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum();
                        dot * scale as f64
                    })
                    .collect();
                let m = logits.iter().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
                let denom: f64 = w.iter().sum();
                for d in 0..hd {
                    let acc: f64 = w
                        .iter()
                        .enumerate()
                        .map(|(j, wj)| wj * vh[kb + j * hd + d] as f64)
                        .sum();
                    out.push(((head * ql + i) * hd + d, (acc / denom) as f32));
                }
            }
        }
        out
    }

    /// `max|got − ref| / max|ref|` over the reference's rows (nonfinite values fail).
    fn rel_err_rows(got: &[f32], reference: &[(usize, f32)]) -> f32 {
        assert!(
            got.iter().all(|x| x.is_finite()),
            "attention output contains nonfinite values"
        );
        let maxd = reference
            .iter()
            .map(|&(i, r)| (got[i] - r).abs())
            .fold(0.0f32, f32::max);
        let maxr = reference
            .iter()
            .map(|&(_, r)| r.abs())
            .fold(0.0f32, f32::max);
        maxd / (maxr + 1e-20)
    }

    /// Random `[1, heads, len, hd]` in `dtype`.
    fn randd(heads: i32, len: i32, hd: i32, seed: u64, dtype: Dtype) -> Array {
        randf(&[1, heads, len, hd], seed).as_dtype(dtype).unwrap()
    }

    /// Passing GQA-shaped K/V straight to `sdpa` (MLX native GQA) is numerically identical to the
    /// old `repeat_kv`-then-`sdpa` path — across decode (q_len=1), prefill (q_len>8), batched, and
    /// MHA shapes, for both the implicit-causal and no-mask paths. This is the correctness gate for
    /// dropping the per-step `repeat_kv` from the model (sc-7307).
    #[test]
    fn sdpa_native_gqa_matches_repeat_kv() {
        // (b, n_heads, n_kv_heads, seq, head_dim)
        let cases = [
            (1, 8, 2, 1, 64),   // decode, groups=4 (vector path)
            (1, 32, 8, 1, 128), // decode, Qwen3-like hd=128, groups=4
            (1, 8, 2, 16, 64),  // prefill q_len=16>8 (full/steel path), groups=4
            (2, 6, 3, 5, 64),   // batched, groups=2
            (1, 4, 4, 7, 64),   // MHA groups=1 (repeat_kv is a no-op — must be unchanged)
        ];
        for (b, nh, nkv, s, hd) in cases {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[b, nh, s, hd], 1);
            let k = randf(&[b, nkv, s, hd], 2);
            let v = randf(&[b, nkv, s, hd], 3);
            let groups = nh / nkv;

            for mask in [AttnMask::None, AttnMask::Causal] {
                let native = sdpa(&q, &k, &v, scale, mask).unwrap();
                let expanded = sdpa(
                    &q,
                    &repeat_kv(&k, groups).unwrap(),
                    &repeat_kv(&v, groups).unwrap(),
                    scale,
                    mask,
                )
                .unwrap();
                assert_eq!(native.shape(), expanded.shape());
                let (a, e) = (host_f32(&native), host_f32(&expanded));
                let maxdiff = a
                    .iter()
                    .zip(&e)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    maxdiff < 1e-4,
                    "shape {b}/{nh}/{nkv}/{s}/{hd} mask {mask:?}: max|Δ| = {maxdiff}"
                );
            }
        }
    }

    /// From-scratch host attention `softmax(scale·QKᵀ [+causal])·V` over `[1, h, ·, hd]` GQA tensors,
    /// f64 accumulation — the ground truth the chunked-prefill mitigation is
    /// gated against. Causal aligns the `ql` queries to the bottom-right of the `kl` keys
    /// (offset = kl − ql), so it also covers a cached prefix.
    fn host_attn_gqa(
        q: &Array,
        k: &Array,
        v: &Array,
        groups: i32,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let (qs, ks) = (q.shape(), k.shape());
        let (h, ql, hd) = (qs[1] as usize, qs[2] as usize, qs[3] as usize);
        let kl = ks[2] as usize;
        let (qh, kh, vh) = (
            q.as_slice::<f32>(),
            k.as_slice::<f32>(),
            v.as_slice::<f32>(),
        );
        let offset = kl as isize - ql as isize;
        let mut out = vec![0f32; h * ql * hd];
        for head in 0..h {
            let (qb, kb) = (head * ql * hd, (head / groups as usize) * kl * hd);
            for i in 0..ql {
                let jmax = if causal {
                    (offset + i as isize) as usize
                } else {
                    kl - 1
                };
                let mut logits = vec![0f64; kl];
                let mut m = f64::MIN;
                for j in 0..=jmax {
                    let dot: f64 = (0..hd)
                        .map(|d| qh[qb + i * hd + d] as f64 * kh[kb + j * hd + d] as f64)
                        .sum();
                    logits[j] = dot * scale as f64;
                    m = m.max(logits[j]);
                }
                let mut denom = 0f64;
                for lj in logits.iter_mut().take(jmax + 1) {
                    *lj = (*lj - m).exp();
                    denom += *lj;
                }
                for d in 0..hd {
                    let acc: f64 = (0..=jmax)
                        .map(|j| logits[j] / denom * vh[kb + j * hd + d] as f64)
                        .sum();
                    out[(head * ql + i) * hd + d] = acc as f32;
                }
            }
        }
        out
    }

    /// The eager path (no soft-cap, equal head dims) must match the fused kernel within a small
    /// tolerance — across decode/prefill/GQA shapes and the causal + no-mask cases. This is the
    /// correctness gate that lets Gemma-2 (which forces eager via soft-cap) and MLA (mismatched dims)
    /// trust the eager softmax against the same reference the rest of the engine uses.
    /// Host reference: per-head softmax(scale·q·kᵀ [+causal])·v over `[1, h, s, *]` MHA tensors. The
    /// value head dim (`vhd`) may differ from the q/k head dim (`hd`) — the DeepSeek MLA case.
    fn host_attn(q: &Array, k: &Array, v: &Array, scale: f32, causal: bool) -> Vec<f32> {
        let (qs, vs) = (q.shape(), v.shape());
        let (h, s, hd) = (qs[1] as usize, qs[2] as usize, qs[3] as usize);
        let vhd = vs[3] as usize;
        let (qh, kh, vh) = (
            q.as_slice::<f32>(),
            k.as_slice::<f32>(),
            v.as_slice::<f32>(),
        );
        let qk_at = |t: &[f32], head: usize, i: usize, d: usize| t[(head * s + i) * hd + d];
        let v_at = |head: usize, j: usize, d: usize| vh[(head * s + j) * vhd + d];
        let mut out = vec![0f32; h * s * vhd];
        for head in 0..h {
            for i in 0..s {
                let mut logits = vec![0f32; s];
                for (j, lj) in logits.iter_mut().enumerate() {
                    let dot: f32 = (0..hd)
                        .map(|d| qk_at(qh, head, i, d) * qk_at(kh, head, j, d))
                        .sum();
                    *lj = dot * scale;
                }
                let jmax = if causal { i } else { s - 1 };
                let m = (0..=jmax).map(|j| logits[j]).fold(f32::MIN, f32::max);
                let mut denom = 0f32;
                let mut w = vec![0f32; s];
                for j in 0..=jmax {
                    w[j] = (logits[j] - m).exp();
                    denom += w[j];
                }
                for d in 0..vhd {
                    let acc: f32 = (0..=jmax).map(|j| w[j] / denom * v_at(head, j, d)).sum();
                    out[(head * s + i) * vhd + d] = acc;
                }
            }
        }
        out
    }

    fn rel_err(a: &[f32], host: &[f32]) -> f32 {
        assert!(
            a.iter().chain(host).all(|x| x.is_finite()),
            "attention comparison contains nonfinite values"
        );
        let maxd = a
            .iter()
            .zip(host)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let maxh = host.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        maxd / (maxh + 1e-20)
    }

    #[test]
    fn repeat_kv_long_sequence_preserves_finite_values() {
        // Include the Llama GQA head ratio (8 KV heads -> 24 query heads) on both sides
        // of the 256-token expansion boundary, using a small head dimension.
        for (kv_heads, groups, seq, head_dim) in [
            (2, 2, 256, 64),
            (2, 2, 257, 64),
            (2, 2, 268, 64),
            (8, 3, 257, 8),
            (8, 3, 268, 8),
        ] {
            let k = randf(&[1, kv_heads, seq, head_dim], 2);
            let expanded = repeat_kv(&k, groups).unwrap();
            let source = host_f32(&k);
            let observed = host_f32(&expanded);
            let head_len = seq as usize * head_dim as usize;
            assert_eq!(observed.len(), groups as usize * source.len());
            for head in 0..kv_heads as usize {
                for copy in 0..groups as usize {
                    let start = (head * groups as usize + copy) * head_len;
                    for offset in 0..head_len {
                        assert_eq!(
                            observed[start + offset],
                            source[head * head_len + offset],
                            "KV heads {kv_heads}, groups {groups}, sequence {seq}, head {head}, copy {copy}, offset {offset}"
                        );
                    }
                }
            }
        }
    }

    /// The vector-kernel gate (sc-7430). Fused `sdpa` is numerically correct vs a host reference for
    /// `q_len <= 8`: decode (`q_len = 1`, any cache length) and short / 8-row-chunked prefill,
    /// multi-head GQA, the power-of-2 head dims 64 & 128, both masks. The full kernel (`q_len > 8`)
    /// is gated separately by `fused_full_kernel_matches_host_across_dtypes`.
    #[test]
    fn fused_sdpa_correct_vs_host_for_short_qlen() {
        // (n_heads, n_kv_heads, q_len, k_len, head_dim)
        let cases = [
            (8, 2, 1, 64, 64),    // decode, long cache, hd=64
            (32, 8, 1, 256, 128), // decode, long cache, hd=128 (Qwen3-like)
            (8, 2, 8, 8, 64),     // short prefill q_len=8 (chunk boundary)
            (8, 2, 8, 256, 64),   // chunked prefill: 8 new queries into a 256-key cache
            (2, 1, 8, 268, 64),   // chunked prefill across the 256-key boundary
            (8, 2, 8, 8, 128),    // q_len=8 at hd=128 (chunk boundary for the Qwen3 head dim)
            (4, 4, 4, 64, 128),   // MHA, hd=128
        ];
        for (nh, nkv, ql, kl, hd) in cases {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[1, nh, ql, hd], 1);
            let k = randf(&[1, nkv, kl, hd], 2);
            let v = randf(&[1, nkv, kl, hd], 3);
            let groups = nh / nkv;
            for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                let out = sdpa(&q, &k, &v, scale, mask).unwrap();
                let host = host_attn_gqa(&q, &k, &v, groups, scale, causal);
                let e = rel_err(&host_f32(&out), &host);
                assert!(e < 2e-3, "fused sdpa wrong on a SAFE shape {nh}/{nkv}/{ql}/{kl}/{hd} causal={causal}: rel={e}");
            }
        }
    }

    /// The eager path must match a from-scratch host attention (the ground truth) — across GQA / MHA
    /// shapes, both masks, GQA expansion, and a mismatched value head dim (MLA). This is the
    /// correctness gate for Gemma-2 (forced eager by its score soft-cap) and DeepSeek-V2 MLA, pinning
    /// the eager f32 path directly to truth.
    #[test]
    fn sdpa_eager_matches_host_reference() {
        // (b, n_heads, n_kv_heads, seq, qk_head_dim, v_head_dim)
        let cases = [
            (1, 8, 2, 16, 64, 64), // prefill, groups=4
            (1, 2, 2, 16, 64, 64), // MHA big s/hd
            (1, 4, 4, 7, 32, 32),  // MHA small
            (1, 2, 2, 5, 6, 4),    // MLA-style: q/k head_dim 6, v head_dim 4
        ];
        let maxdiff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        for (b, nh, nkv, s, hd, vhd) in cases {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[b, nh, s, hd], 1);
            let k = randf(&[b, nkv, s, hd], 2);
            let v = randf(&[b, nkv, s, vhd], 3);
            let groups = nh / nkv;
            let kx = repeat_kv(&k, groups).unwrap(); // [1, nh, s, hd] for the host reference
            let vx = repeat_kv(&v, groups).unwrap();
            for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                let href = host_attn(&q, &kx, &vx, scale, causal);
                let eager = sdpa_eager(&q, &k, &v, scale, None, mask).unwrap();
                let de = maxdiff(&href, eager.as_slice::<f32>());
                assert!(
                    de < 2e-3,
                    "eager {b}/{nh}/{nkv}/{s}/{hd}/{vhd} causal={causal}: max|Δ| vs host = {de}"
                );
            }
        }
    }

    #[test]
    fn sdpa_eager_long_gqa_matches_independent_host() {
        for q_len in [1, 8] {
            let (heads, kv_heads, k_len, head_dim) = (2, 1, 268, 64);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = randf(&[1, heads, q_len, head_dim], 1);
            let k = randf(&[1, kv_heads, k_len, head_dim], 2);
            let v = randf(&[1, kv_heads, k_len, head_dim], 3);
            for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                let out = sdpa_eager(&q, &k, &v, scale, None, mask).unwrap();
                let host = host_attn_gqa(&q, &k, &v, heads / kv_heads, scale, causal);
                let error = rel_err(out.as_slice::<f32>(), &host);
                assert!(
                    error < 2e-3,
                    "eager long GQA q_len={q_len} causal={causal}: rel={error}"
                );
            }
        }
    }

    /// **The full-kernel tripwire (sc-20676).** MLX's fused full (steel / NAX) kernel — the RAW op,
    /// not the [`sdpa`] wrapper — matches an f64 host reference for every dtype, head dim, and row
    /// count [`prefill_tiles`] hands it: bf16/f16/f32 × head_dim {64, 80, 128} × q_len from 9 up to
    /// one full [`SDPA_PREFILL_BLOCK_QLEN`] block × square and cached-prefix keys × causal / none,
    /// multi-head GQA. (sc-7430's "O(1)-wrong above 8 rows" was a strided-output misread; see
    /// [`SDPA_MAX_FUSED_QLEN`].) If a future MLX bump breaks any of these, this goes red — narrow
    /// [`prefill_tiles`] back to 8-row chunks for the failing cell.
    ///
    /// Tolerances are relative to `max|ref|`: f32 2e-3 covers MLX's default TF32 on NAX hardware
    /// (measured ≤ 1.1e-3; ≤ 3e-6 with `MLX_ENABLE_TF32=0` or without NAX — the same policy every
    /// f32 matmul in the graph already runs under); bf16 1e-2 and f16 2e-3 (measured ≤ 4e-3 / 8e-4).
    #[test]
    fn fused_full_kernel_matches_host_across_dtypes() {
        let (heads, kv_heads) = (6, 2);
        for (dtype, tolerance) in [
            (Dtype::Bfloat16, 1e-2f32),
            (Dtype::Float16, 2e-3),
            (Dtype::Float32, 2e-3),
        ] {
            for head_dim in [64, 80, 128] {
                let scale = 1.0 / (head_dim as f32).sqrt();
                for (q_len, k_len) in [
                    (9, 9),
                    (16, 16),
                    (64, 64),
                    (512, 512),
                    (64, 1024),
                    (2048, 2048),
                ] {
                    let q = randd(heads, q_len, head_dim, 1, dtype);
                    let k = randd(kv_heads, k_len, head_dim, 2, dtype);
                    let v = randd(kv_heads, k_len, head_dim, 3, dtype);
                    let rows = check_rows(q_len as usize, &[]);
                    for causal in [true, false] {
                        let mask = causal.then_some(ScaledDotProductAttentionMask::Causal);
                        let raw =
                            scaled_dot_product_attention(&q, &k, &v, scale, mask, None).unwrap();
                        let reference = host_attn_rows(&q, &k, &v, scale, causal, &rows);
                        let e = rel_err_rows(&host_f32(&raw), &reference);
                        assert!(
                            e < tolerance,
                            "fused full kernel {dtype:?} hd{head_dim} q{q_len} k{k_len} causal={causal}: rel={e}"
                        );
                    }
                }
            }
        }
    }

    /// The routing rule itself: only the shapes the full-kernel tripwire covers get 2048-row blocks;
    /// vector-kernel shapes get `min(8, 32 / gqa)`-row chunks; everything else runs MLX's unfused
    /// fallback — one call while the prompt fits the tile budget, budget-sized chunks beyond it.
    #[test]
    fn prefill_tiles_routes_each_kernel_family() {
        let block = Some((SDPA_PREFILL_BLOCK_QLEN, SDPA_PREFILL_BLOCK_QLEN));
        let chunk = |rows| Some((rows, SDPA_EVAL_GROUP_QLEN));
        assert_eq!(SDPA_PREFILL_BLOCK_QLEN, 2048);
        for hd in [64, 80, 128] {
            assert_eq!(prefill_tiles(9, 24, 8, hd, hd, 9), block, "hd {hd}");
            let long = prefill_tiles(131_072, 1, 1, hd, hd, 131_072);
            assert_eq!(long, block, "single head, hd {hd}");
            let short = prefill_tiles(8, 24, 8, hd, hd, 8);
            assert_eq!(short, None, "q_len 8 is the vector kernel");
        }
        // Vector-kernel head dims: rows · gqa ≤ 32.
        for (hd, heads, kv_heads, rows) in [
            (96, 32, 32, 8),
            (256, 8, 2, 8),
            (256, 16, 2, 4),
            (256, 24, 4, 5),
            (256, 32, 1, 1),
        ] {
            let tiles = prefill_tiles(4096, heads, kv_heads, hd, hd, 4096);
            assert_eq!(tiles, chunk(rows), "hd {hd} gqa {}", heads / kv_heads);
        }
        let mla = prefill_tiles(4096, 8, 8, 192, 128, 4096);
        assert_eq!(mla, chunk(8), "MLA 192/128 is vector-served");
        // Unfused shapes (head dim 72 SigLIP / Qwen-VL towers, 112, tiny dims, gqa > 32, q ≠ v
        // outside the vector set): one call while the prompt fits the tile budget.
        let budget_rows = |heads: u64, k_len: u64| {
            (SDPA_UNFUSED_TILE_BUDGET_BYTES / (heads * k_len * 4 * 3)) as i32
        };
        assert_eq!(
            prefill_tiles(1024, 16, 16, 72, 72, 1024),
            None,
            "SigLIP 1k tokens: one call"
        );
        for hd in [8, 32, 48, 112] {
            assert_eq!(prefill_tiles(40, 8, 2, hd, hd, 40), None, "short hd {hd}");
        }
        assert_eq!(prefill_tiles(40, 64, 1, 256, 256, 40), None, "gqa 64 short");
        assert_eq!(
            prefill_tiles(40, 8, 8, 128, 64, 40),
            None,
            "q/v 128/64 short"
        );
        // ... and budget-sized, per-tile-evaluated chunks past it.
        let rows = budget_rows(16, 32_768);
        assert_eq!(rows, 42);
        let long = prefill_tiles(32_768, 16, 16, 72, 72, 32_768);
        assert_eq!(long, Some((rows, rows)), "hd72 at 32k tokens");
        let rows = budget_rows(16, 4096);
        assert_eq!(
            prefill_tiles(4096, 16, 16, 72, 72, 4096),
            Some((rows, rows))
        );
        // Never below the vector-kernel floor, even when one row exceeds the budget.
        assert_eq!(
            prefill_tiles(1 << 20, 64, 64, 72, 72, 1 << 20),
            Some((SDPA_MAX_FUSED_QLEN, SDPA_MAX_FUSED_QLEN))
        );
    }

    /// Admission prices the tile the routing actually runs: a `rows × k_len` mask slice for
    /// full-kernel blocks, a per-head score/mask/softmax set for everything else (vector chunks,
    /// budgeted unfused tiles, or the whole prompt when it fits). Derived from the routing
    /// constants, not measured bytes.
    #[test]
    fn prefill_attention_tile_bytes_follows_the_routing() {
        let (prompt, heads, kv_heads, bytes) = (131_072u64, 24u64, 8u64, 4u64);
        let block = SDPA_PREFILL_BLOCK_QLEN as u64;
        for hd in [64, 80, 128] {
            assert_eq!(
                prefill_attention_tile_bytes(prompt, heads, kv_heads, hd, bytes),
                Some(prompt * block * bytes),
                "full-kernel hd {hd}"
            );
            // A prompt shorter than one block slices only its own rows.
            let short = prefill_attention_tile_bytes(100, heads, kv_heads, hd, bytes);
            assert_eq!(short, Some(100 * 100 * bytes));
        }
        for (hd, heads, kv_heads, rows) in [(96, 32, 32, 8), (256, 16, 2, 4)] {
            assert_eq!(
                prefill_attention_tile_bytes(prompt, heads, kv_heads, hd, bytes),
                Some(prompt * rows * heads * bytes * 3),
                "vector chunks hd {hd} gqa {}",
                heads / kv_heads
            );
        }
        // Unfused hd72: the budgeted tile at long context (≤ the budget), the whole prompt when
        // it fits.
        let rows = unfused_tile_rows(16, prompt as i32) as u64;
        let long = prefill_attention_tile_bytes(prompt, 16, 16, 72, bytes).unwrap();
        assert_eq!(long, prompt * rows * 16 * bytes * 3);
        assert!(long <= SDPA_UNFUSED_TILE_BUDGET_BYTES);
        let short = prefill_attention_tile_bytes(1024, 16, 16, 72, bytes);
        assert_eq!(short, Some(1024 * 1024 * 16 * bytes * 3));
        // Decode-sized prompts: one call over `prompt` rows.
        let decode = prefill_attention_tile_bytes(5, heads, kv_heads, 128, bytes);
        assert_eq!(decode, Some(5 * 5 * heads * bytes * 3));
    }

    /// [`sdpa_tiled_prefill`]'s tile/offset/eval-group bookkeeping at small tiles (many tiles, ragged
    /// tail, groups of several tiles, a cached prefix) matches the host reference for all three mask
    /// kinds — the same code path [`sdpa`] runs at 2048-row blocks and 8-row chunks.
    #[test]
    fn sdpa_tiled_prefill_matches_host_at_small_tiles() {
        let (heads, kv_heads, q_len, k_len, hd) = (6, 2, 203, 250, 64);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = randd(heads, q_len, hd, 1, Dtype::Float32);
        let k = randd(kv_heads, k_len, hd, 2, Dtype::Float32);
        let v = randd(kv_heads, k_len, hd, 3, Dtype::Float32);
        let rows: Vec<usize> = (0..q_len as usize).collect();
        let causal_ref = host_attn_rows(&q, &k, &v, scale, true, &rows);
        let none_ref = host_attn_rows(&q, &k, &v, scale, false, &rows);
        let additive = causal_mask(q_len, k_len).unwrap();
        for (tile, eval_rows) in [(16, 64), (64, 64), (100, 100), (8, 64), (6, 64)] {
            for (mask, reference, name) in [
                (AttnMask::Causal, &causal_ref, "causal"),
                (AttnMask::None, &none_ref, "none"),
                (AttnMask::Additive(&additive), &causal_ref, "additive"),
            ] {
                let out = sdpa_tiled_prefill(&q, &k, &v, scale, mask, tile, eval_rows).unwrap();
                assert_eq!(out.shape(), &[1, heads, q_len, hd]);
                let e = rel_err_rows(&host_f32(&out), reference);
                assert!(e < 2e-3, "tile {tile}/{eval_rows} {name}: rel={e}");
            }
        }
    }

    /// Production prefill for a bf16 causal GQA prompt far past one block (two block boundaries, a
    /// ragged tail, and a cached prefix) matches the f64 host reference, including the rows either
    /// side of each block edge.
    #[test]
    fn sdpa_long_bf16_causal_gqa_prefill_matches_host() {
        let (heads, kv_heads, hd) = (6, 2, 128);
        let (q_len, k_len) = (
            2 * SDPA_PREFILL_BLOCK_QLEN + 5,
            2 * SDPA_PREFILL_BLOCK_QLEN + 37,
        );
        let scale = 1.0 / (hd as f32).sqrt();
        let q = randd(heads, q_len, hd, 1, Dtype::Bfloat16);
        let k = randd(kv_heads, k_len, hd, 2, Dtype::Bfloat16);
        let v = randd(kv_heads, k_len, hd, 3, Dtype::Bfloat16);
        let block = SDPA_PREFILL_BLOCK_QLEN as usize;
        let rows = check_rows(q_len as usize, &[block, 2 * block]);
        let out = sdpa(&q, &k, &v, scale, AttnMask::Causal).unwrap();
        assert_eq!(out.shape(), &[1, heads, q_len, hd]);
        out.eval().unwrap();
        // Three blocks concatenate into a fresh row-major array; one unblocked fused call would
        // return the kernel's transposed `[b, q_len, heads, hd]` view. Proves the prefill was tiled.
        let (heads_u, q_len_u, hd_u) = (heads as usize, q_len as usize, hd as usize);
        assert_eq!(
            out.strides(),
            &[heads_u * q_len_u * hd_u, q_len_u * hd_u, hd_u, 1],
            "a multi-block prefill must be tiled, not one quadratic dispatch"
        );
        let reference = host_attn_rows(&q, &k, &v, scale, true, &rows);
        let e = rel_err_rows(&host_f32(&out), &reference);
        assert!(e < 1e-2, "long bf16 causal GQA prefill: rel={e}");
    }

    /// [`sdpa`] is numerically correct vs the host reference for `q_len > 8` prefill on both routes —
    /// 2048-row blocks (head dims 64/128) and 8-row chunks (head dim 256) — across GQA/MHA, causal &
    /// no-mask, square prefill and a cached-prefix offset, incl. the SmolLM2-135M prefill shape.
    #[test]
    fn sdpa_prefill_matches_host_for_long_qlen() {
        // (n_heads, n_kv_heads, q_len, k_len, head_dim)
        let cases = [
            (8, 2, 16, 16, 64),   // prefill square, GQA, hd64
            (8, 8, 64, 64, 128),  // prefill square, MHA, hd128
            (32, 8, 40, 40, 128), // Qwen3-like
            (8, 2, 16, 80, 64),   // 16 new queries into a 64-key cache (offset = 64)
            (9, 3, 26, 26, 64),   // SmolLM2-135M prefill shape
            (2, 1, 264, 268, 64), // cached keys, past the 8-row path's 256-row eval group
            (4, 2, 40, 48, 256),  // hd256: row chunks (8 rows at gqa 2), cached prefix
            (16, 2, 40, 48, 256), // hd256 at gqa 8: 4-row chunks keep rows·gqa ≤ 32
            (4, 4, 40, 40, 96),   // Phi-3's hd96: row chunks, never one unfused call
            (6, 1, 30, 30, 32),   // tiny hd32 at gqa 6: unfused, one call (fits the budget)
            (8, 2, 40, 48, 72),   // SigLIP/Qwen-VL hd72 GQA: unfused, one call, cached prefix
        ];
        for (nh, nkv, ql, kl, hd) in cases {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[1, nh, ql, hd], 1);
            let k = randf(&[1, nkv, kl, hd], 2);
            let v = randf(&[1, nkv, kl, hd], 3);
            let groups = nh / nkv;
            for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                let out = sdpa(&q, &k, &v, scale, mask).unwrap();
                assert_eq!(out.shape(), &[1, nh, ql, hd]);
                let host = host_attn_gqa(&q, &k, &v, groups, scale, causal);
                let e = rel_err(&host_f32(&out), &host);
                assert!(
                    e < 2e-3,
                    "prefill sdpa wrong {nh}/{nkv}/{ql}/{kl}/{hd} causal={causal}: rel={e}"
                );
            }
        }
    }

    /// Prefill also handles an explicit **Additive** mask (the batched-prefill block-causal mask,
    /// shape `[b,1,q_len,k_len]`) on both routes — the 8-row route slices the mask's query axis per
    /// chunk — matching a causal host reference. Guards the `decode/batch.rs` prefill path.
    #[test]
    fn sdpa_prefill_additive_mask_matches_host() {
        for hd in [64, 256] {
            let (nh, ql) = (8, 20); // q_len=20 > 8
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[1, nh, ql, hd], 1);
            let k = randf(&[1, nh, ql, hd], 2);
            let v = randf(&[1, nh, ql, hd], 3);
            // Additive causal mask [1,1,ql,ql]: 0 on/below the diagonal, -inf above.
            let mut md = vec![0f32; (ql * ql) as usize];
            for r in 0..ql {
                for j in 0..ql {
                    if j > r {
                        md[(r * ql + j) as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            let m = Array::from_slice(&md, &[1, 1, ql, ql]);
            let out = sdpa(&q, &k, &v, scale, AttnMask::Additive(&m)).unwrap();
            let host = host_attn_gqa(&q, &k, &v, 1, scale, true);
            let e = rel_err(&host_f32(&out), &host);
            assert!(
                e < 2e-3,
                "additive-mask prefill sdpa wrong at hd {hd}: rel={e}"
            );
        }
    }

    /// sc-20676: the batched left-padded prefill (`decode_logits_masked`, `[b, 1, q, k]` bf16
    /// additive mask) on the fused full kernel — one block, and 16-row tiles whose mask slices must
    /// keep each batch row's own padding — matches an f64 host reference per batch row.
    #[test]
    fn sdpa_bf16_batched_left_pad_additive_mask_matches_host() {
        let (batch, heads, kv_heads, len) = (2usize, 4usize, 2usize, 40usize);
        let pads = [0usize, 13];
        // Row i of batch row b sees keys j ≤ i past its padding; a padding row sees only itself.
        let visible = |b: usize, i: usize, j: usize| (j <= i && j >= pads[b]) || j == i;
        let mut mask = vec![0f32; batch * len * len];
        for b in 0..batch {
            for i in 0..len {
                for j in 0..len {
                    if !visible(b, i, j) {
                        mask[(b * len + i) * len + j] = MASK_NEG;
                    }
                }
            }
        }
        let (bi, hi, kvi, li) = (batch as i32, heads as i32, kv_heads as i32, len as i32);
        let mask = Array::from_slice(&mask, &[bi, 1, li, li])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        for hd in [64usize, 128] {
            let hdi = hd as i32;
            let q = randf(&[bi, hi, li, hdi], 1)
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let k = randf(&[bi, kvi, li, hdi], 2)
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let v = randf(&[bi, kvi, li, hdi], 3)
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let (qh, kh, vh) = (host_f32(&q), host_f32(&k), host_f32(&v));
            let scale = 1.0 / (hd as f64).sqrt();
            let mut reference = vec![0f32; batch * heads * len * hd];
            for b in 0..batch {
                for h in 0..heads {
                    let kv = b * kv_heads + h / (heads / kv_heads);
                    for i in 0..len {
                        let qrow = &qh[((b * heads + h) * len + i) * hd..][..hd];
                        let keys: Vec<usize> = (0..len).filter(|&j| visible(b, i, j)).collect();
                        let logits: Vec<f64> = keys
                            .iter()
                            .map(|&j| {
                                let krow = &kh[(kv * len + j) * hd..][..hd];
                                let dot: f64 = qrow
                                    .iter()
                                    .zip(krow)
                                    .map(|(a, c)| *a as f64 * *c as f64)
                                    .sum();
                                dot * scale
                            })
                            .collect();
                        let m = logits.iter().cloned().fold(f64::MIN, f64::max);
                        let w: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
                        let denom: f64 = w.iter().sum();
                        for d in 0..hd {
                            let acc: f64 = keys
                                .iter()
                                .zip(&w)
                                .map(|(&j, wj)| wj * vh[(kv * len + j) * hd + d] as f64)
                                .sum();
                            reference[((b * heads + h) * len + i) * hd + d] = (acc / denom) as f32;
                        }
                    }
                }
            }
            let whole = sdpa(&q, &k, &v, scale as f32, AttnMask::Additive(&mask)).unwrap();
            let tiled =
                sdpa_tiled_prefill(&q, &k, &v, scale as f32, AttnMask::Additive(&mask), 16, 16)
                    .unwrap();
            for (name, out) in [("one block", whole), ("16-row tiles", tiled)] {
                let e = rel_err(&host_f32(&out), &reference);
                assert!(e < 1e-2, "bf16 batched left-pad hd{hd} {name}: rel={e}");
            }
        }
    }

    /// f64 host GQA attention (batch 1) under an arbitrary visibility rule `visible(row, key)`.
    fn host_attn_visible(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        rows: &[usize],
        visible: impl Fn(usize, usize) -> bool,
    ) -> Vec<(usize, f32)> {
        let (qs, ks) = (q.shape(), k.shape());
        let (h, ql, hd) = (qs[1] as usize, qs[2] as usize, qs[3] as usize);
        let (hkv, kl) = (ks[1] as usize, ks[2] as usize);
        let (qh, kh, vh) = (host_f32(q), host_f32(k), host_f32(v));
        let mut out = Vec::new();
        for head in 0..h {
            let kb = (head / (h / hkv)) * kl * hd;
            for &i in rows {
                let keys: Vec<usize> = (0..kl).filter(|&j| visible(i, j)).collect();
                let qrow = &qh[(head * ql + i) * hd..][..hd];
                let logits: Vec<f64> = keys
                    .iter()
                    .map(|&j| {
                        let krow = &kh[kb + j * hd..][..hd];
                        qrow.iter()
                            .zip(krow)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum::<f64>()
                            * scale as f64
                    })
                    .collect();
                let m = logits.iter().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
                let denom: f64 = w.iter().sum();
                for d in 0..hd {
                    let acc: f64 = keys
                        .iter()
                        .zip(&w)
                        .map(|(&j, wj)| wj * vh[kb + j * hd + d] as f64)
                        .sum();
                    out.push(((head * ql + i) * hd + d, (acc / denom) as f32));
                }
            }
        }
        out
    }

    /// A sliding tile sees only the union of its rows' windows, and its device-built mask is the
    /// window rule over exactly those keys.
    #[test]
    fn sliding_tile_keys_and_mask_cover_only_the_window() {
        // 100 cached keys, rows 8..12 (positions 108..111), window 5: keys 104..=111.
        assert_eq!(sliding_tile_keys(100, 8, 12, 5), (108, 104, 112));
        assert_eq!(
            sliding_tile_keys(0, 0, 4, 16),
            (0, 0, 4),
            "clamped at the first key"
        );
        let m = sliding_mask_tile(108, 4, 104, 8, 5, Dtype::Float32).unwrap();
        assert_eq!(m.shape(), &[1, 1, 4, 8]);
        let m = host_f32(&m);
        for r in 0..4 {
            for j in 0..8 {
                let (pos, key) = (108 + r, 104 + j);
                let keep = key <= pos && pos - key < 5;
                assert_eq!(m[r * 8 + j] == 0.0, keep, "row {r} key {j}");
            }
        }
    }

    /// Sliding-window prefill builds its mask per tile on device over the tile's key window
    /// (sc-20676) — never the full `[q_len, k_len]` mask — and matches the host reference: vector,
    /// full-kernel and unfused head dims, a cached prefix, windows narrower and wider than a tile.
    #[test]
    fn sdpa_sliding_window_tiles_match_host() {
        let (q_len, k_len) = (37, 50);
        let offset = k_len - q_len;
        for (hd, heads, kv_heads) in [(64, 4, 2), (256, 4, 2), (72, 4, 2)] {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randd(heads, q_len, hd, 1, Dtype::Float32);
            let k = randd(kv_heads, k_len, hd, 2, Dtype::Float32);
            let v = randd(kv_heads, k_len, hd, 3, Dtype::Float32);
            let rows: Vec<usize> = (0..q_len as usize).collect();
            for window in [1, 5, 16, 200] {
                let visible = |i: usize, j: usize| {
                    let pos = offset as usize + i;
                    j <= pos && pos - j < window as usize
                };
                let reference = host_attn_visible(&q, &k, &v, scale, &rows, visible);
                let mask = AttnMask::SlidingCausal { window };
                let whole = sdpa(&q, &k, &v, scale, mask).unwrap();
                let tiled = sdpa_tiled_prefill(&q, &k, &v, scale, mask, 8, 16).unwrap();
                for (name, out) in [("sdpa", whole), ("8-row tiles", tiled)] {
                    let e = rel_err_rows(&host_f32(&out), &reference);
                    assert!(e < 2e-3, "sliding hd{hd} window {window} {name}: rel={e}");
                }
            }
        }
        let bad = sdpa(
            &randd(2, 16, 64, 1, Dtype::Float32),
            &randd(2, 16, 64, 2, Dtype::Float32),
            &randd(2, 16, 64, 3, Dtype::Float32),
            0.125,
            AttnMask::SlidingCausal { window: 0 },
        );
        assert!(bad.is_err(), "a non-positive window is refused");
    }

    /// Unfused shapes past the tile budget run budget-sized chunks: head dim 72 GQA (8 over 2
    /// heads) against 65 536 cached keys tiles 48 rows as 42 + 6 and matches the host reference on
    /// both sides of the tile edge. (≈ 90 MiB of F32 scores per tile; 38 MiB each for K and V.)
    #[test]
    fn sdpa_unfused_budget_tiles_match_host() {
        let (heads, kv_heads, q_len, k_len, hd) = (8, 2, 48, 65_536, 72);
        let rows = unfused_tile_rows(heads, k_len);
        assert_eq!(rows, 42);
        assert_eq!(
            prefill_tiles(q_len, heads, kv_heads, hd, hd, k_len),
            Some((rows, rows))
        );
        let scale = 1.0 / (hd as f32).sqrt();
        let q = randd(heads, q_len, hd, 1, Dtype::Float32);
        let k = randd(kv_heads, k_len, hd, 2, Dtype::Float32);
        let v = randd(kv_heads, k_len, hd, 3, Dtype::Float32);
        let check = [0usize, 41, 42, 47];
        for (causal, mask) in [(true, AttnMask::Causal), (false, AttnMask::None)] {
            let out = sdpa(&q, &k, &v, scale, mask).unwrap();
            let reference = host_attn_rows(&q, &k, &v, scale, causal, &check);
            let e = rel_err_rows(&host_f32(&out), &reference);
            assert!(e < 2e-3, "unfused budget tiles causal={causal}: rel={e}");
        }
    }

    /// sc-24438: [`vector_verify_rows`] is the widest query `sdpa_route` keeps as one fused call —
    /// a verify of `rows` query rows over a longer cache is one call, `rows + 1` is split — for the
    /// shipped Qwen3.8-27B (24q/4kv/hd 256, gqa 6 → 5), Qwen3.5/3.6-35B-A3B (16q/2kv/hd 256, gqa 8
    /// → 4), a gqa-4 hd-128 Llama (8), a gqa-8 hd-128 one (4), and shapes the vector kernel does
    /// not serve (8: the masked one-call bound).
    #[test]
    fn vector_verify_rows_is_the_widest_single_fused_verify() {
        let route = |hq: i32, hkv: i32, ql: i32, hd: i32| prefill_tiles(ql, hq, hkv, hd, hd, 64);
        for (hq, hkv, hd, rows) in [
            (24, 4, 256, 5),
            (16, 2, 256, 4),
            (32, 8, 128, 8),
            (32, 4, 128, 4),
            (8, 4, 72, 8),
            (64, 1, 256, 8),
        ] {
            assert_eq!(vector_verify_rows(hq, hkv, hd, hd), rows, "{hq}/{hkv}/{hd}");
            assert_eq!(route(hq, hkv, rows, hd), None, "{hq}/{hkv}/{hd}");
            if vector_kernel_serves(hd, hd, gqa_factor(hq, hkv)) && rows < MLX_SDPA_VECTOR_MAX_QLEN
            {
                assert_eq!(
                    route(hq, hkv, rows + 1, hd),
                    Some((rows, SDPA_EVAL_GROUP_QLEN)),
                    "{hq}/{hkv}/{hd}: one row wider is split"
                );
            }
        }
    }

    /// Where [`sdpa`] tiles into vector-kernel chunks, the result still matches the host reference:
    /// head dims only that kernel serves (256, 96) and a GQA group too wide for 8 rows (a short
    /// speculative verify included, sc-24442), across causal & no-mask, square prefill and a
    /// cached-prefix offset.
    #[test]
    fn sdpa_tiled_matches_host() {
        // (n_heads, n_kv_heads, q_len, k_len, head_dim)
        let cases = [
            (8, 1, 16, 16, 256), // hd 256, gqa 8 → 4-row tiles
            (4, 4, 20, 36, 256), // hd 256 MHA, cached prefix (offset 16) → 8-row tiles
            (8, 2, 19, 19, 96),  // hd 96 → 8-row tiles
            (32, 4, 8, 64, 128), // q_len 8 × gqa 8 > 32 → 4-row tiles
            (32, 4, 5, 5, 64),   // q_len 5 × gqa 8 > 32 → 4-row tiles + a 1-row tile
            (32, 4, 5, 37, 64),  // … over a cached prefix (offset 32)
        ];
        for (nh, nkv, ql, kl, hd) in cases {
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[1, nh, ql, hd], 1);
            let k = randf(&[1, nkv, kl, hd], 2);
            let v = randf(&[1, nkv, kl, hd], 3);
            assert!(sdpa_route(&q, &k, &v).is_some());
            for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                let out = sdpa(&q, &k, &v, scale, mask).unwrap();
                assert_eq!(out.shape(), &[1, nh, ql, hd]);
                let host = host_attn_gqa(&q, &k, &v, nh / nkv, scale, causal);
                let e = rel_err(&host_f32(&out), &host);
                assert!(
                    e < 2e-3,
                    "tiled sdpa {nh}/{nkv}/{ql}/{kl}/{hd} causal={causal}: rel={e}"
                );
            }
        }
    }

    /// Whether `out` (`[B, H, L, D]`) carries the storage layout only MLX's fused full attention
    /// kernel produces: strides `[L·H·D, D, H·D, 1]`. Chunked / concatenated / unfused outputs are
    /// row-contiguous, so this proves ONE fused full-kernel call served the whole query length.
    fn is_fused_full_kernel_output(out: &Array) -> bool {
        out.eval().unwrap();
        let s = out.shape();
        let (h, l, d) = (s[1] as usize, s[2] as usize, s[3] as usize);
        out.strides() == [l * h * d, d, h * d, 1]
    }

    /// **The sc-7430 tripwire, now a positive gate (sc-24442).** At `q_len` 16, 64 and 512 ×
    /// head_dim {64, 128} × GQA/MHA × causal/none — exactly the envelope sc-7430 believed broken —
    /// [`sdpa`] runs **one fused full-kernel call** (asserted from the output's storage layout, which
    /// only that kernel produces) and matches an f64 host reference. sc-7430's "O(1)-wrong above 8
    /// rows" was the stride-blind `as_slice` readback of that layout (see
    /// `sc7430_root_cause_is_a_stride_blind_readback`), never the kernel.
    #[test]
    fn sc7430_fused_sdpa_matches_host_at_long_qlen() {
        for ql in [16, 64, 512] {
            for hd in [64, 128] {
                for (nh, nkv) in [(8, 2), (4, 4)] {
                    let scale = 1.0 / (hd as f32).sqrt();
                    let q = randf(&[1, nh, ql, hd], 1);
                    let k = randf(&[1, nkv, ql, hd], 2);
                    let v = randf(&[1, nkv, ql, hd], 3);
                    let rows = check_rows(ql as usize, &[]);
                    for (causal, mask) in [(false, AttnMask::None), (true, AttnMask::Causal)] {
                        let out = sdpa(&q, &k, &v, scale, mask).unwrap();
                        assert_eq!(out.shape(), &[1, nh, ql, hd]);
                        assert!(
                            is_fused_full_kernel_output(&out),
                            "q_len {ql} hd {hd} {nh}/{nkv} causal={causal}: not one fused call \
                             (strides {:?})",
                            out.strides()
                        );
                        let reference = host_attn_rows(&q, &k, &v, scale, causal, &rows);
                        let e = rel_err_rows(&host_f32(&out), &reference);
                        assert!(
                            e < 2e-3,
                            "fused sdpa q_len {ql} hd {hd} {nh}/{nkv} causal={causal}: rel={e}"
                        );
                    }
                }
            }
        }
    }

    /// sc-7430's root cause, pinned: the raw fused kernel's `q_len > 8` output is correct, but its
    /// storage is `[B, L, H, D]`-ordered, so a stride-blind `as_slice` returns the logical output
    /// *transposed* — the "O(1)-wrong" numbers sc-7430 saw (and why `heads == 1` looked fine).
    #[test]
    fn sc7430_root_cause_is_a_stride_blind_readback() {
        let (nh, ql, hd) = (8, 16, 64);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = randf(&[1, nh, ql, hd], 1);
        let k = randf(&[1, nh, ql, hd], 2);
        let v = randf(&[1, nh, ql, hd], 3);
        let raw = scaled_dot_product_attention(
            &q,
            &k,
            &v,
            scale,
            Some(ScaledDotProductAttentionMask::Causal),
            None,
        )
        .unwrap();
        let logical = host_f32(&raw);
        let host = host_attn_gqa(&q, &k, &v, 1, scale, true);
        assert!(rel_err(&logical, &host) < 2e-3, "kernel itself is wrong");
        let physical = raw.as_slice::<f32>().to_vec();
        assert!(
            rel_err(&physical, &host) > 0.1,
            "layout is no longer permuted"
        );
        let transposed = host_f32(&raw.transpose_axes(&[0, 2, 1, 3]).unwrap());
        assert_eq!(
            physical, transposed,
            "as_slice = the [B, L, H, D] storage order"
        );
    }

    /// An explicit **Additive** mask (the batched-prefill block-causal mask, shape `[b,1,q_len,k_len]`)
    /// matches a causal host reference on both the one-call full kernel (hd 64) and the tiled path
    /// (hd 256, which slices the mask's query axis per tile). Guards the `decode/batch.rs` prefill.
    #[test]
    fn sdpa_additive_mask_matches_host() {
        let ql = 20;
        for hd in [64, 256] {
            let nh = 8;
            let scale = 1.0 / (hd as f32).sqrt();
            let q = randf(&[1, nh, ql, hd], 1);
            let k = randf(&[1, nh, ql, hd], 2);
            let v = randf(&[1, nh, ql, hd], 3);
            // Additive causal mask [1,1,ql,ql]: 0 on/below the diagonal, -inf above.
            let mut md = vec![0f32; (ql * ql) as usize];
            for r in 0..ql {
                for j in 0..ql {
                    if j > r {
                        md[(r * ql + j) as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            let m = Array::from_slice(&md, &[1, 1, ql, ql]);
            let out = sdpa(&q, &k, &v, scale, AttnMask::Additive(&m)).unwrap();
            let host = host_attn_gqa(&q, &k, &v, 1, scale, true);
            let e = rel_err(&host_f32(&out), &host);
            assert!(e < 2e-3, "additive-mask sdpa hd {hd} wrong: rel={e}");
        }
    }

    /// `sdpa_capped` routes a mismatched query/value head dim (DeepSeek-V2 MLA: q/k=6, v=4) through the
    /// eager path and produces finite `[b, heads, s, v_head_dim]` output.
    #[test]
    fn sdpa_capped_handles_mla_head_dims() {
        let (b, h, s, qk_hd, v_hd) = (1, 2, 3, 6, 4);
        let scale = 1.0 / (qk_hd as f32).sqrt();
        let q = randf(&[b, h, s, qk_hd], 1);
        let k = randf(&[b, h, s, qk_hd], 2);
        let v = randf(&[b, h, s, v_hd], 3);
        let out = sdpa_capped(&q, &k, &v, scale, None, AttnMask::Causal).unwrap();
        assert_eq!(out.shape(), &[b, h, s, v_hd]);
        assert!(out.as_slice::<f32>().iter().all(|x| x.is_finite()));
    }

    /// A dominant soft-cap pulls extreme scores toward `±cap`, so the attention distribution over a
    /// peaked key set is flatter than the uncapped one (the Gemma-2 effect).
    #[test]
    fn softcap_flattens_attention() {
        // One query, three keys with very different alignments → uncapped attention is peaky.
        let (b, h, s) = (1, 1, 1);
        let q = Array::from_slice(&[1.0f32, 0.0], &[b, h, s, 2]);
        let k = Array::from_slice(&[10.0f32, 0.0, 0.0, 10.0, 5.0, 5.0], &[b, h, 3, 2]);
        let v = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[b, h, 3, 2]);
        let uncapped = sdpa_capped(&q, &k, &v, 1.0, None, AttnMask::None).unwrap();
        let capped = sdpa_capped(&q, &k, &v, 1.0, Some(2.0), AttnMask::None).unwrap();
        // With a tight cap the output moves toward the mean of the values (a flatter mix).
        let mean = 3.0f32; // mean of v[:,0] = (1+3+5)/3
        let u = uncapped.as_slice::<f32>()[0];
        let c = capped.as_slice::<f32>()[0];
        assert!(
            (c - mean).abs() < (u - mean).abs(),
            "capped {c} should be nearer mean {mean} than uncapped {u}"
        );
    }
}
