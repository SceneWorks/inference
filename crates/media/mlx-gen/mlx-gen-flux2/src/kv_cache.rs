//! KV-cache for the FLUX.2-klein-9b-kv edit variant (sc-2347).
//!
//! The `-kv` checkpoint is distilled from FLUX.2-klein-9b at 4 inference steps with an
//! attention-side optimisation: the reference-image K/V tensors are computed once on step 0 and
//! re-used on steps 1..N, skipping the redundant reference-token processing. This is the faithful
//! Rust analog of the fork's `Flux2KVCache`
//! (`models/flux2/model/flux2_transformer/flux2_kv_cache.py`).
//!
//! **Why plain mutable state, not `compile_with_state`.** The model forward is **not** whole-graph
//! compiled — only stateless elementwise chains (the adaLN modulate / gated residuals, sc-2963) run
//! through `mx.compile`, and the cache never participates in one — so there is no compiled graph that
//! needs a mutable-state threading mechanism. The 2.4× speedup comes entirely from the cache
//! *reducing work* on steps 1..N (only `[txt, target]` queries, and no ref K/V recompute) — exactly
//! as in the fork, which also disables compile for this path. The cache is therefore an ordinary
//! interior-mutability container the `&self` transformer forward writes on step 0 and reads thereafter.
//!
//! **Token layout** (mflux order, which the Rust transformer already matches): the joint attention
//! sequence is `[txt, target, ref]`. The reference tokens are the trailing `num_ref` slice. In
//! `Extract` mode each attention layer stores that post-RoPE trailing slice of (K, V); in `Cached`
//! mode the input carries no ref tokens (`[txt, target]`) and each layer splices the cached ref K/V
//! onto the **end** of the fresh K/V, so the `[txt, target]` queries attend over the full
//! `[txt, target, ref]` K/V.
//!
//! **Under NAG** the transformer packs the negative caption after the image stream, so the joint
//! sequence is `[positive txt, target, ref, negative txt]` and the reference span is followed by
//! `tail` negative rows. [`Flux2KvCache::apply_with_tail`] extracts the `num_ref` rows that end
//! `tail` rows before the end, and splices the cached rows back at that same place, so a cached
//! `[positive, target, negative]` step attends over keys in exactly the uncached
//! `[positive, target, ref, negative]` order. `tail == 0` is the stock path, unchanged.

use std::cell::{Cell, RefCell};

use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

use mlx_gen::{Error, Result};

/// Which denoise-step role the cache is playing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    /// Step 0: run the full `[txt, target, ref]` forward and store the trailing ref K/V per layer.
    Extract,
    /// Steps 1..N: run the `[txt, target]` forward; splice the stored ref K/V back in per layer.
    Cached,
}

/// Which transformer stack a cache slot belongs to (the two stacks are indexed independently).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Double,
    Single,
}

/// Per-layer reference K/V store for one edit generation.
///
/// Interior mutability (the transformer forward borrows it as `&self`): the per-layer slots are
/// written once in [`CacheMode::Extract`] and read in [`CacheMode::Cached`]. Build a fresh cache
/// per seed — the reference K/V depend on the step-0 target latents (which are seed-dependent).
pub struct Flux2KvCache {
    double: RefCell<Vec<Option<(Array, Array)>>>,
    single: RefCell<Vec<Option<(Array, Array)>>>,
    mode: Cell<Option<CacheMode>>,
    /// Count of trailing reference tokens to cache (the static slice). `0` disables caching.
    num_ref_tokens: Cell<i32>,
    /// Process-unique SC-20686 owner id (a counter, not an address: the cache may move).
    sc20686_owner: usize,
}

static SC20686_NEXT_OWNER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

impl Flux2KvCache {
    /// One slot per double-stream and per single-stream block.
    pub fn new(num_double_layers: usize, num_single_layers: usize) -> Self {
        Self {
            double: RefCell::new(vec![None; num_double_layers]),
            single: RefCell::new(vec![None; num_single_layers]),
            mode: Cell::new(None),
            num_ref_tokens: Cell::new(0),
            sc20686_owner: SC20686_NEXT_OWNER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Set the mode + reference-token count for the upcoming forward (the fork's
    /// `Flux2KVCache.configure`).
    pub fn configure(&self, mode: CacheMode, num_ref_tokens: usize) {
        self.mode.set(Some(mode));
        self.num_ref_tokens.set(num_ref_tokens as i32);
    }

    /// Current cache mode configured for the upcoming forward, if any.
    pub fn mode(&self) -> Option<CacheMode> {
        self.mode.get()
    }

    /// The cache hook a single attention layer calls, **after RoPE, before SDPA**, with its freshly
    /// projected `(key, value)` in `[B, H, S, D]`. Returns the `(key, value)` to attend over:
    /// - [`CacheMode::Extract`]: stores the trailing `num_ref` slice for `(stream, layer_idx)` and
    ///   returns `(key, value)` unchanged (the full `[txt, target, ref]` attention is identical to
    ///   the no-cache forward — only the side-effect of storing differs).
    /// - [`CacheMode::Cached`]: loads the stored ref K/V and concatenates them onto the **end** of
    ///   the fresh `(key, value)` along the sequence axis, reconstructing the `[txt, target, ref]`
    ///   K/V layout for the `[txt, target]` queries.
    ///
    /// A no-op (returns the inputs unchanged) when no mode is set or `num_ref == 0`.
    pub fn apply(
        &self,
        stream: Stream,
        layer_idx: usize,
        key: Array,
        value: Array,
    ) -> Result<(Array, Array)> {
        self.apply_with_tail(stream, layer_idx, key, value, 0)
    }

    /// [`Self::apply`] for a joint sequence whose reference span is followed by `tail` rows (the
    /// negative caption under NAG): extract stores the `num_ref` rows that end `tail` rows before the
    /// end of the sequence, and a cached step splices the stored rows back in front of its last `tail`
    /// rows. `tail == 0` is [`Self::apply`].
    pub fn apply_with_tail(
        &self,
        stream: Stream,
        layer_idx: usize,
        key: Array,
        value: Array,
        tail: i32,
    ) -> Result<(Array, Array)> {
        let num_ref = self.num_ref_tokens.get();
        match self.mode.get() {
            Some(CacheMode::Extract) if num_ref > 0 => {
                let ref_k = reference_span(&key, num_ref, tail)?;
                let ref_v = reference_span(&value, num_ref, tail)?;
                if mlx_gen::sc20686::active() {
                    // SC-20686 Metal lane: the stored slice is a persistent cache; re-extracting an
                    // occupied slot is recorded as a rebuild.
                    mlx_gen::sc20686::register_cache(
                        self.sc20686_key(stream, layer_idx),
                        &ref_k,
                        &ref_v,
                        SC20686_EXTRACT,
                        SC20686_REBUILD,
                    )?;
                }
                self.slots(stream).borrow_mut()[layer_idx] = Some((ref_k, ref_v));
                Ok((key, value))
            }
            Some(CacheMode::Cached) if num_ref > 0 => {
                let slots = self.slots(stream).borrow();
                let (cached_k, cached_v) = slots[layer_idx].as_ref().ok_or_else(|| {
                    Error::Msg(format!(
                        "flux2 kv-cache: {stream:?} layer {layer_idx} slot is empty — \
                         the step-0 extract pass did not run"
                    ))
                })?;
                Ok((
                    splice_before_tail(&key, cached_k, tail)?,
                    splice_before_tail(&value, cached_v, tail)?,
                ))
            }
            _ => Ok((key, value)),
        }
    }

    /// Reference rows a [`CacheMode::Cached`] forward splices into each layer's keys (`0` in any
    /// other mode): the keys of such a forward have this many more rows than its queries.
    pub fn spliced_rows(&self) -> i32 {
        match self.mode.get() {
            Some(CacheMode::Cached) => self.num_ref_tokens.get().max(0),
            _ => 0,
        }
    }

    fn slots(&self, stream: Stream) -> &RefCell<Vec<Option<(Array, Array)>>> {
        match stream {
            Stream::Double => &self.double,
            Stream::Single => &self.single,
        }
    }

    fn sc20686_key(&self, stream: Stream, layer_idx: usize) -> mlx_gen::sc20686::CacheKey {
        mlx_gen::sc20686::CacheKey {
            owner: self.sc20686_owner,
            stream: match stream {
                Stream::Double => 1,
                Stream::Single => 2,
            },
            slot: layer_idx,
        }
    }

    /// The SC-20686 cache id this layer reads on a [`CacheMode::Cached`] step (campaign mode only).
    pub fn sc20686_cached_read(&self, stream: Stream, layer_idx: usize) -> Option<u64> {
        if self.mode.get() != Some(CacheMode::Cached) || self.num_ref_tokens.get() <= 0 {
            return None;
        }
        mlx_gen::sc20686::cache_id(self.sc20686_key(stream, layer_idx))
    }

    /// Every stored slot array, in (double, single) layer order. Clones are cheap handles.
    pub fn slot_arrays(&self) -> Vec<Array> {
        [&self.double, &self.single]
            .iter()
            .flat_map(|slots| {
                slots
                    .borrow()
                    .iter()
                    .flatten()
                    .flat_map(|(k, v)| [k.clone(), v.clone()])
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// All per-layer slots are populated (both stacks) — i.e. the extract pass has run.
    pub fn is_populated(&self) -> bool {
        self.double.borrow().iter().all(Option::is_some)
            && self.single.borrow().iter().all(Option::is_some)
    }
}

/// Which classifier-free-guidance branch a forward belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgBranch {
    Positive,
    Negative,
}

/// The per-seed reference-K/V caches of one 9b-kv edit: **one cache per CFG branch**.
///
/// The joint attention is unmasked over `[txt, target, ref]`, so from the first double layer on the
/// reference K/V depend on the prompt. The positive and negative passes therefore each need their
/// own slots: sharing one cache (the mflux fork's shape) lets the negative extract overwrite the
/// positive slots at step 0, after which every positive cached step attends over negative-branch
/// reference K/V.
pub struct Flux2KvCfgCaches {
    positive: Flux2KvCache,
    negative: Option<Flux2KvCache>,
    extracted: bool,
    num_ref: usize,
}

impl Flux2KvCfgCaches {
    /// `has_negative` = the request runs a true-CFG negative pass.
    pub fn new(
        num_double_layers: usize,
        num_single_layers: usize,
        has_negative: bool,
        num_ref: usize,
    ) -> Self {
        Self {
            positive: Flux2KvCache::new(num_double_layers, num_single_layers),
            negative: has_negative.then(|| Flux2KvCache::new(num_double_layers, num_single_layers)),
            extracted: false,
            num_ref,
        }
    }

    pub fn cache(&self, branch: CfgBranch) -> Option<&Flux2KvCache> {
        match branch {
            CfgBranch::Positive => Some(&self.positive),
            CfgBranch::Negative => self.negative.as_ref(),
        }
    }

    /// One guided velocity. The first call extracts both branches' reference K/V (full
    /// `[txt, target, ref]` forwards, `include_ref = true`) and materializes every slot together
    /// with the output in a single evaluation — the lazy `take` slices would otherwise keep each
    /// layer's full post-RoPE `[txt, target, ref]` K/V alive until step 1. Later calls run the
    /// `[txt, target]` forwards, each branch splicing **its own** cached reference K/V.
    /// `run(branch, include_ref, cache)` is one transformer forward; the result is
    /// `neg + guidance·(pos − neg)` with a negative branch, else the positive velocity.
    pub fn velocity(
        &mut self,
        guidance: f32,
        mut run: impl FnMut(CfgBranch, bool, &Flux2KvCache) -> Result<Array>,
    ) -> Result<Array> {
        self.velocity_with_pag(guidance, 0.0, &[], |branch, include_ref, cache, _| {
            run(branch, include_ref, cache)
        })
    }

    /// Guided velocity with optional Perturbed-Attention Guidance (`step_pag_scale > 0`).
    ///
    /// On step 0 (`Extract`), unperturbed `Positive` (and `Negative` when CFG is active) runs
    /// FIRST with `include_ref = true` to populate the reference-K/V cache slots and materializes
    /// those slots. When `step_pag_scale > 0`, the perturbed `Positive` pass then runs with
    /// `include_ref = false` and `self.positive` configured in read-only [`CacheMode::Cached`]
    /// mode — reusing the just-extracted reference K/V without overwriting any cache slot.
    pub fn velocity_with_pag(
        &mut self,
        guidance: f32,
        step_pag_scale: f32,
        pag_layers: &[u32],
        mut run: impl FnMut(CfgBranch, bool, &Flux2KvCache, Option<&[u32]>) -> Result<Array>,
    ) -> Result<Array> {
        let extract = !self.extracted;
        let mode = if extract {
            CacheMode::Extract
        } else {
            CacheMode::Cached
        };
        self.positive.configure(mode, self.num_ref);
        if let Some(negative) = &self.negative {
            negative.configure(mode, self.num_ref);
        }
        self.extracted = true;
        let v = run(CfgBranch::Positive, extract, &self.positive, None)?;
        let out = match &self.negative {
            Some(negative) => {
                if step_pag_scale > 0.0 && !extract {
                    mlx_gen::exec_policy::materialize(&v)?;
                }
                let vn = run(CfgBranch::Negative, extract, negative, None)?;
                mlx_rs::ops::add(
                    &vn,
                    &mlx_rs::ops::multiply(
                        &mlx_rs::ops::subtract(&v, &vn)?,
                        mlx_gen::array::scalar(guidance),
                    )?,
                )?
            }
            None => v.clone(),
        };
        if extract {
            let mut to_eval = vec![out.clone()];
            if step_pag_scale > 0.0 {
                to_eval.push(v.clone());
            }
            to_eval.extend(self.positive.slot_arrays());
            if let Some(negative) = &self.negative {
                to_eval.extend(negative.slot_arrays());
            }
            mlx_gen::exec_policy::materialize_all(to_eval.iter())?;
        }
        if step_pag_scale > 0.0 {
            if !extract {
                mlx_gen::exec_policy::materialize_all([&out, &v])?;
            }
            self.positive.configure(CacheMode::Cached, self.num_ref);
            let v_pert = run(CfgBranch::Positive, false, &self.positive, Some(pag_layers))?;
            Ok(mlx_rs::ops::add(
                &out,
                &mlx_rs::ops::multiply(
                    &mlx_rs::ops::subtract(&v, &v_pert)?,
                    mlx_gen::array::scalar(step_pag_scale),
                )?,
            )?)
        } else {
            Ok(out)
        }
    }
}

/// SC-20686 operation names for the persistent reference-K/V cache lifecycle (Metal lane).
const SC20686_EXTRACT: &str = "Flux2KvCache::extract";
const SC20686_REBUILD: &str = "Flux2KvCache::extract(rebuild)";
const SC20686_DROP: &str = "Flux2KvCache::drop";

impl Drop for Flux2KvCache {
    fn drop(&mut self) {
        if mlx_gen::sc20686::active() {
            // Free the cached arrays first so the post-release remnant is sampled after them.
            self.double.borrow_mut().clear();
            self.single.borrow_mut().clear();
            mlx_gen::sc20686::release_owner(self.sc20686_owner, &[1, 2], SC20686_DROP);
        }
    }
}

/// The trailing `n` tokens of `a` along the sequence axis (axis 2 in `[B, H, S, D]`).
#[cfg(test)]
fn trailing(a: &Array, n: i32) -> Result<Array> {
    reference_span(a, n, 0)
}

/// The `n` tokens of `a` along the sequence axis (axis 2 in `[B, H, S, D]`) that end `tail` tokens
/// before its end. `tail == 0` is the trailing `n` tokens.
fn reference_span(a: &Array, n: i32, tail: i32) -> Result<Array> {
    let s = a.shape()[2];
    // n + tail > s would make `s - tail - n` negative, producing nonsense take_axis indices (a
    // misconfigured num_ref_tokens) — surface it instead of silently returning the wrong slice
    // (F-062).
    if n < 0 || tail < 0 || n > s - tail {
        return Err(Error::Msg(format!(
            "flux2 kv-cache trailing: requested {n} reference tokens before {tail} trailing \
             tokens of a {s}-token sequence"
        )));
    }
    let end = s - tail;
    let idx = Array::from_slice(&((end - n)..end).collect::<Vec<i32>>(), &[n]);
    Ok(a.take_axis(&idx, 2)?)
}

/// `fresh` with `cached` inserted along the sequence axis in front of its last `tail` tokens.
/// `tail == 0` appends `cached` (the stock splice).
fn splice_before_tail(fresh: &Array, cached: &Array, tail: i32) -> Result<Array> {
    if tail == 0 {
        return Ok(concatenate_axis(&[fresh, cached], 2)?);
    }
    let s = fresh.shape()[2];
    if tail < 0 || tail > s {
        return Err(Error::Msg(format!(
            "flux2 kv-cache splice: {tail} trailing tokens of a {s}-token sequence"
        )));
    }
    let parts = fresh.split_axis(&[s - tail], 2)?;
    Ok(concatenate_axis(&[&parts[0], cached, &parts[1]], 2)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(seq: i32, fill: f32) -> Array {
        // [B=1, H=1, S=seq, D=2], each token = (fill + token_index).
        let data: Vec<f32> = (0..seq)
            .flat_map(|i| [fill + i as f32, fill + i as f32])
            .collect();
        Array::from_slice(&data, &[1, 1, seq, 2])
    }

    #[test]
    fn extract_stores_trailing_ref_and_returns_input_unchanged() {
        let cache = Flux2KvCache::new(1, 1);
        cache.configure(CacheMode::Extract, 2); // 2 ref tokens
        let k = arr(5, 100.0); // [txt+target+ref] = 5 tokens
        let v = arr(5, 200.0);
        let (ok, ov) = cache
            .apply(Stream::Double, 0, k.clone(), v.clone())
            .unwrap();
        // Extract returns the inputs unchanged.
        assert_eq!(ok.shape(), &[1, 1, 5, 2]);
        assert!(mlx_rs::ops::array_eq(&ok, &k, false)
            .unwrap()
            .item::<bool>());
        assert!(mlx_rs::ops::array_eq(&ov, &v, false)
            .unwrap()
            .item::<bool>());
        assert!(!cache.is_populated()); // single slot still empty
    }

    #[test]
    fn cached_splices_stored_ref_onto_the_end() {
        let cache = Flux2KvCache::new(1, 1);
        // Populate via extract on a [txt,target,ref] = 5-token forward, ref=2.
        cache.configure(CacheMode::Extract, 2);
        let k_full = arr(5, 100.0);
        let v_full = arr(5, 200.0);
        cache
            .apply(Stream::Double, 0, k_full.clone(), v_full.clone())
            .unwrap();
        cache.apply(Stream::Single, 0, k_full, v_full).unwrap();
        assert!(cache.is_populated());

        // Cached: fresh input is [txt,target] = 3 tokens; expect spliced length 3 + 2 = 5.
        cache.configure(CacheMode::Cached, 2);
        let k_short = arr(3, 100.0);
        let v_short = arr(3, 200.0);
        let (ok, ov) = cache.apply(Stream::Double, 0, k_short, v_short).unwrap();
        assert_eq!(ok.shape(), &[1, 1, 5, 2]);
        assert_eq!(ov.shape(), &[1, 1, 5, 2]);
        // The spliced tail must equal the cached trailing ref slice (tokens 3,4 of the full key).
        let tail = trailing(&ok, 2).unwrap();
        let want = trailing(&arr(5, 100.0), 2).unwrap();
        assert!(mlx_rs::ops::array_eq(&tail, &want, false)
            .unwrap()
            .item::<bool>());
    }

    #[test]
    fn cached_without_extract_errors() {
        let cache = Flux2KvCache::new(1, 1);
        cache.configure(CacheMode::Cached, 2);
        let err = cache
            .apply(Stream::Double, 0, arr(3, 1.0), arr(3, 2.0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot is empty"), "got: {err}");
    }

    /// `[B=1, H=1, S, D=1]` whose token `i` is `values[i]`.
    fn tokens(values: &[f32]) -> Array {
        Array::from_slice(values, &[1, 1, values.len() as i32, 1])
    }

    fn token_values(a: &Array) -> Vec<f32> {
        a.as_slice::<f32>().to_vec()
    }

    #[test]
    fn nag_tail_extracts_the_span_before_the_negative_rows_and_splices_it_back_there() {
        let cache = Flux2KvCache::new(1, 1);
        // Extract over `[positive 0,1 | target 10,11 | ref 20,21,22 | negative 30,31]`.
        let full = tokens(&[0., 1., 10., 11., 20., 21., 22., 30., 31.]);
        cache.configure(CacheMode::Extract, 3);
        let (k, v) = cache
            .apply_with_tail(Stream::Double, 0, full.clone(), full.clone(), 2)
            .unwrap();
        assert_eq!(token_values(&k), token_values(&full));
        assert_eq!(token_values(&v), token_values(&full));
        assert_eq!(
            cache.spliced_rows(),
            0,
            "extract keys carry their own references"
        );
        let stored = cache.slots(Stream::Double).borrow()[0].clone().unwrap();
        assert_eq!(token_values(&stored.0), vec![20., 21., 22.]);
        assert_eq!(token_values(&stored.1), vec![20., 21., 22.]);

        // A cached step's `[positive | target | negative]` keys get the references back in front of
        // the negative rows: the uncached key order.
        cache.configure(CacheMode::Cached, 3);
        assert_eq!(cache.spliced_rows(), 3);
        let fresh = tokens(&[0., 1., 10., 11., 30., 31.]);
        let (k, v) = cache
            .apply_with_tail(Stream::Double, 0, fresh.clone(), fresh, 2)
            .unwrap();
        assert_eq!(token_values(&k), token_values(&full));
        assert_eq!(token_values(&v), token_values(&full));
    }

    #[test]
    fn zero_tail_is_the_stock_trailing_extract_and_end_splice() {
        let full = arr(5, 100.0);
        let short = arr(3, 100.0);
        let stock = Flux2KvCache::new(1, 1);
        let tailed = Flux2KvCache::new(1, 1);
        for (mode, input) in [(CacheMode::Extract, &full), (CacheMode::Cached, &short)] {
            stock.configure(mode, 2);
            tailed.configure(mode, 2);
            let (sk, sv) = stock
                .apply(Stream::Double, 0, input.clone(), input.clone())
                .unwrap();
            let (tk, tv) = tailed
                .apply_with_tail(Stream::Double, 0, input.clone(), input.clone(), 0)
                .unwrap();
            for (a, b) in [(&sk, &tk), (&sv, &tv)] {
                assert_eq!(a.shape(), b.shape());
                assert!(mlx_rs::ops::array_eq(a, b, false).unwrap().item::<bool>());
            }
        }
    }

    #[test]
    fn a_tail_longer_than_the_sequence_is_refused() {
        let cache = Flux2KvCache::new(1, 1);
        cache.configure(CacheMode::Extract, 2);
        let err = cache
            .apply_with_tail(Stream::Double, 0, arr(4, 1.0), arr(4, 2.0), 3)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("reference tokens before 3 trailing"),
            "got: {err}"
        );
        assert!(splice_before_tail(&arr(2, 1.0), &arr(1, 2.0), 3).is_err());
    }

    #[test]
    fn num_ref_zero_is_a_noop() {
        let cache = Flux2KvCache::new(1, 1);
        cache.configure(CacheMode::Extract, 0);
        let k = arr(4, 1.0);
        let (ok, _) = cache
            .apply(Stream::Double, 0, k.clone(), arr(4, 2.0))
            .unwrap();
        assert!(mlx_rs::ops::array_eq(&ok, &k, false)
            .unwrap()
            .item::<bool>());
        // Nothing stored.
        assert!(cache.slots(Stream::Double).borrow()[0].is_none());
    }

    #[test]
    fn velocity_with_pag_reuses_step0_extracted_kv_read_only_without_corruption() {
        let mut caches = Flux2KvCfgCaches::new(1, 1, true, 2);
        type CallRecord = (CfgBranch, bool, Option<CacheMode>, Option<Vec<u32>>);
        let mut calls: Vec<CallRecord> = Vec::new();

        // Step 0: Extract + CFG + PAG active.
        let step0 = caches
            .velocity_with_pag(2.0, 1.5, &[20], |branch, include_ref, cache, pag_layers| {
                calls.push((
                    branch,
                    include_ref,
                    cache.mode.get(),
                    pag_layers.map(|l| l.to_vec()),
                ));
                match (branch, pag_layers) {
                    (CfgBranch::Positive, None) => {
                        assert!(include_ref);
                        assert_eq!(cache.mode.get(), Some(CacheMode::Extract));
                        cache
                            .apply(Stream::Double, 0, arr(5, 100.0), arr(5, 200.0))
                            .unwrap();
                        cache
                            .apply(Stream::Single, 0, arr(5, 300.0), arr(5, 400.0))
                            .unwrap();
                        Ok(Array::from_slice(&[10.0f32], &[1]))
                    }
                    (CfgBranch::Negative, None) => {
                        assert!(include_ref);
                        assert_eq!(cache.mode.get(), Some(CacheMode::Extract));
                        cache
                            .apply(Stream::Double, 0, arr(5, 500.0), arr(5, 600.0))
                            .unwrap();
                        cache
                            .apply(Stream::Single, 0, arr(5, 700.0), arr(5, 800.0))
                            .unwrap();
                        Ok(Array::from_slice(&[4.0f32], &[1]))
                    }
                    (CfgBranch::Positive, Some(layers)) => {
                        // Perturbed pass on step 0 MUST run in read-only Cached mode with
                        // include_ref = false and read the step-0 positive slots (103, 104).
                        assert!(!include_ref);
                        assert_eq!(cache.mode.get(), Some(CacheMode::Cached));
                        assert_eq!(layers, &[20]);
                        let (ok, _) = cache
                            .apply(Stream::Double, 0, arr(3, 999.0), arr(3, 999.0))
                            .unwrap();
                        assert_eq!(ok.shape(), &[1, 1, 5, 2]);
                        let tail = trailing(&ok, 2).unwrap();
                        let want = trailing(&arr(5, 100.0), 2).unwrap();
                        assert!(mlx_rs::ops::array_eq(&tail, &want, false)
                            .unwrap()
                            .item::<bool>());
                        Ok(Array::from_slice(&[8.0f32], &[1]))
                    }
                    other => panic!("unexpected call {other:?}"),
                }
            })
            .unwrap();
        // cfg = 4 + 2*(10 - 4) = 16; pag = 16 + 1.5*(10 - 8) = 19.
        assert!((step0.item::<f32>() - 19.0).abs() < 1e-5);
        assert_eq!(
            calls,
            vec![
                (CfgBranch::Positive, true, Some(CacheMode::Extract), None),
                (CfgBranch::Negative, true, Some(CacheMode::Extract), None),
                (
                    CfgBranch::Positive,
                    false,
                    Some(CacheMode::Cached),
                    Some(vec![20])
                ),
            ]
        );

        // Step 1: Cached + CFG + PAG active — positive and negative slots remain uncorrupted!
        let step1 = caches
            .velocity_with_pag(2.0, 1.5, &[20], |branch, include_ref, cache, pag_layers| {
                assert!(!include_ref);
                assert_eq!(cache.mode.get(), Some(CacheMode::Cached));
                let (ok, _) = cache
                    .apply(Stream::Double, 0, arr(3, 1.0), arr(3, 2.0))
                    .unwrap();
                let tail = trailing(&ok, 2).unwrap();
                let expected_fill = match branch {
                    CfgBranch::Positive => 100.0,
                    CfgBranch::Negative => 500.0,
                };
                let want = trailing(&arr(5, expected_fill), 2).unwrap();
                assert!(mlx_rs::ops::array_eq(&tail, &want, false)
                    .unwrap()
                    .item::<bool>());
                Ok(Array::from_slice(
                    &[if pag_layers.is_some() { 5.0 } else { 7.0 }],
                    &[1],
                ))
            })
            .unwrap();
        // cfg = 7 + 2*(7 - 7) = 7; pag = 7 + 1.5*(7 - 5) = 10.
        assert!((step1.item::<f32>() - 10.0).abs() < 1e-5);
    }
}
