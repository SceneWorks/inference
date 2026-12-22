//! Token sampling.
//!
//! The Candle port of `mlx-llm`'s sampler (the union of the mlx-gen samplers): temperature + top-p +
//! top-k + repetition/presence penalties, with greedy as the default.
//!
//! The host reference keeps `mlx-llm`'s math — the same weights, heap nucleus (mass accumulated in
//! f64 on both backends since sc-24133) and inverse-CDF draw — with one deliberate difference: a
//! degenerate stochastic row (a NaN logit, a `+inf` maximum, everything masked) still consumes one
//! draw of the [`TokenRng`] before falling back to the argmax, so the host and device paths advance
//! a seeded stream identically (`mlx-llm` returns the argmax without drawing). A temperature whose
//! reciprocal is not a finite, non-zero scale (subnormal, `+inf`, NaN) never reaches the device
//! kernel: it is routed to the host with [`HostSampleReason::DegenerateTemperature`].
//!
//! **Two implementations, one distribution** (epic sc-24128, story sc-24133):
//!
//! * the **host reference** ([`sample_host`]) — a stabilised, **unnormalised**
//!   `exp((logit - max)/T)` weight per token, heap-based nucleus selection, and a categorical
//!   inverse-CDF draw from the pluggable [`TokenRng`]. It pulls the whole logits row to the host.
//! * the **device sampler** ([`sample_device`], CUDA) — the same weights, with top-k and top-p
//!   found as radix-selected thresholds on the device (no vocabulary sort) and the categorical
//!   draw made on the device from a counter-based SplitMix64 stream bit-identical to the host one.
//!   Only the chosen token id crosses to the host.
//!
//! [`sample`] routes each draw through [`sampler_path`]: greedy is the on-device argmax
//! (unchanged); temperature / top-k / top-p go to the device sampler when the device has one; a
//! constraint mask or a repetition/presence penalty (the backend-neutral policy,
//! [`core_llm::Sampling::sampler_path`]) and a device without the kernel take the host reference.
//! Every decision is counted per thread ([`super::host_sync`]) so the request's
//! [`DecodeRecord`](crate::decode::DecodeRecord) names the path and why — never a silent downgrade.

use std::borrow::Cow;
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use candle_core::{DType, Device, Tensor};

pub use core_llm::{HostSampleReason, SamplerPath};

use super::host_sync::{note_host_sync, note_logits_to_host, note_sampler_path};
use crate::error::{Error, Result};

/// A pluggable random source for the categorical draw. Greedy decoding never touches it, so an
/// unused RNG produces bit-identical (deterministic) output.
pub trait TokenRng {
    /// The next sample in `[0, 1)`.
    fn next_f32(&mut self) -> f32;

    /// Reserve the next `n` draws of a **counter-based** stream so an accelerator can compute them
    /// itself, returning the stream state *before* the reservation: draw `i` (0-based) is
    /// SplitMix64's output function of `state + (i + 1) * SplitMix64::INCREMENT`. The generator
    /// advances past the reserved draws. `None` (the default) for a generator that is not
    /// counter-based — the device sampler then draws its uniform here and passes it to the kernel.
    fn reserve_counter_draws(&mut self, n: u64) -> Option<u64> {
        let _ = n;
        None
    }
}

/// SplitMix64 — the deterministic, seedable PRNG the mlx-gen stacks use. Reproduced verbatim (same
/// constants, same `next_f32` 24-bit mantissa) so seeded runs match the reference engines.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// The golden-ratio increment.
    pub const INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Seed the generator.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The current state (the value the next draw advances from).
    pub fn state(&self) -> u64 {
        self.0
    }

    /// The next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(Self::INCREMENT);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl TokenRng for SplitMix64 {
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// SplitMix64 is counter-based: its state after `n` draws is `state + n * INCREMENT` and each
    /// output is a pure function of that state, so a device can generate the identical stream.
    fn reserve_counter_draws(&mut self, n: u64) -> Option<u64> {
        let base = self.0;
        self.0 = self.0.wrapping_add(n.wrapping_mul(Self::INCREMENT));
        Some(base)
    }
}

/// Sampling knobs. [`Default`] is greedy (deterministic argmax).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature. `<= 0` ⇒ greedy argmax.
    pub temperature: f32,
    /// Nucleus threshold in `(0, 1]`. `>= 1` disables top-p.
    pub top_p: f32,
    /// Keep only the `top_k` highest-logit tokens before nucleus selection. `0` disables top-k.
    pub top_k: usize,
    /// CTRL/HF repetition penalty. `1.0` disables it. Applied **once per distinct id** in the
    /// window (Hugging Face `RepetitionPenaltyLogitsProcessor` gathers and scatters, so a repeated
    /// id is divided / multiplied once, never compounded by its count).
    pub repetition_penalty: f32,
    /// How many recent history tokens the repetition penalty looks back over.
    pub repetition_context: usize,
    /// Additive penalty subtracted once from every token present anywhere in the history.
    pub presence_penalty: f32,
    /// Penalize only generated tokens (vLLM semantics), not prompt ids.
    pub presence_penalty_generated_only: bool,
    /// Request-local prompt boundary, reset by the decode engine after prefill.
    pub presence_penalty_prompt_len: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        }
    }
}

impl SamplingParams {
    /// Reset the generated-only presence boundary for an independently admitted batch lane.
    pub fn for_prompt(mut self, prompt_len: usize) -> Self {
        self.presence_penalty_prompt_len = prompt_len;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        self
    }

    /// True when this configuration is pure greedy with no penalty and (caller-checked) no
    /// constraint mask — eligible for the on-device argmax fast path (and, in the speculative
    /// engine, for device-resident drafts).
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.repetition_penalty == 1.0 && self.presence_penalty == 0.0
    }

    /// The backend-neutral view of these knobs, for the shared routing policy.
    pub fn to_core(&self) -> core_llm::Sampling {
        core_llm::Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            presence_penalty: self.presence_penalty,
            presence_penalty_generated_only: self.presence_penalty_generated_only,
            repetition_penalty: self.repetition_penalty,
            repetition_context: self.repetition_context,
        }
    }
}

/// The contract's sampling knobs as the sampler's — the one mapping every provider uses
/// (sc-27398), the inverse of [`SamplingParams::to_core`]. `presence_penalty_prompt_len` starts at
/// `0`: it is request-local and the decode engine resets it after prefill.
impl From<&core_llm::Sampling> for SamplingParams {
    fn from(s: &core_llm::Sampling) -> Self {
        Self {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            presence_penalty: s.presence_penalty,
            presence_penalty_generated_only: s.presence_penalty_generated_only,
            presence_penalty_prompt_len: 0,
            repetition_penalty: s.repetition_penalty,
            repetition_context: s.repetition_context,
        }
    }
}

/// The largest vocabulary the device sampler serves: its fixed-point weight sums (`w * 2^40`) stay
/// below `2^63` up to `2^23` tokens.
pub const DEVICE_SAMPLER_MAX_VOCAB: usize = 1 << 23;

thread_local! {
    static REFERENCE_SAMPLER: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` with this thread's stochastic draws forced onto the host reference sampler — the
/// pre-sc-24133 behaviour, kept for parity checks and device-vs-host benchmarks. Greedy is
/// unaffected (it was, and stays, the device argmax). Draws made inside report
/// `host` / [`HostSampleReason::Reference`]. Restored on exit, including by unwinding.
pub fn with_reference_sampler<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            REFERENCE_SAMPLER.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(REFERENCE_SAMPLER.with(|c| c.replace(true)));
    f()
}

/// Whether `device` has the device sampler for a `vocab`-wide row: a CUDA device in a
/// `cuda`-feature build whose sampler kernel compiled (NVRTC) and loaded. CPU and Metal answer
/// `false` and use the host reference; so does a CUDA device whose kernel failed to compile or
/// load — reported once with `tracing::warn!` and on every such draw as
/// [`HostSampleReason::DeviceUnavailable`], never a hard error.
pub fn device_sampler_available(device: &Device, vocab: usize) -> bool {
    device_sampler_available_for(device, vocab, false, false)
}

fn device_sampler_available_for(
    device: &Device,
    vocab: usize,
    constrained: bool,
    has_penalty: bool,
) -> bool {
    let max_vocab = if constrained || has_penalty {
        candle_quant_kernels::SPEC_MAX_VOCAB.min(DEVICE_SAMPLER_MAX_VOCAB)
    } else {
        DEVICE_SAMPLER_MAX_VOCAB
    };
    if !device.is_cuda() || !(1..=max_vocab).contains(&vocab) || !kernel_available(device) {
        return false;
    }
    if constrained || has_penalty {
        return candle_quant_kernels::speculative_verify_available(device).is_ok();
    }
    true
}

#[cfg(feature = "cuda")]
fn kernel_available(device: &Device) -> bool {
    cuda::kernel_available(device)
}

#[cfg(not(feature = "cuda"))]
fn kernel_available(_: &Device) -> bool {
    false
}

/// Whether a positive `temperature` has no usable finite, non-zero reciprocal: subnormal (`1/T`
/// overflows to `+inf`), `+inf` (`1/T == 0`, and `(-inf) * 0` is NaN), or NaN. The device kernel
/// cannot shape weights from such a scale (it does not handle NaN weights), so these requests take
/// the host reference, which degenerates to the argmax (or, for `+inf`, the uniform draw over the
/// finite logits) exactly as it always has.
fn degenerate_temperature(temperature: f32) -> bool {
    if temperature <= 0.0 {
        return false; // greedy
    }
    let inv_t = 1.0 / temperature;
    !inv_t.is_finite() || inv_t == 0.0
}

/// Where [`sample`] draws for `params` on `device` over a `vocab`-wide row, with or without a
/// constraint mask. Plain unconstrained greedy runs on device everywhere; CUDA additionally serves
/// constrained and repetition/presence-penalized rows (greedy and stochastic) on device via
/// packed bitmasks and history kernels.
pub fn sampler_path(
    device: &Device,
    vocab: usize,
    params: &SamplingParams,
    constrained: bool,
) -> SamplerPath {
    let has_penalty = params.repetition_penalty != 1.0 || params.presence_penalty != 0.0;
    if params.temperature <= 0.0 && !constrained && !has_penalty {
        return SamplerPath::Device; // plain greedy: the on-device argmax, on every device
    }
    if degenerate_temperature(params.temperature) {
        return SamplerPath::Host(HostSampleReason::DegenerateTemperature);
    }
    // The defaults table's row for a CUDA device (E5) can turn the device sampler off; the other
    // rows have no device sampler, which the availability check below reports.
    if REFERENCE_SAMPLER.with(Cell::get)
        || (device.is_cuda() && !crate::device::decode_defaults(device).device_sampler)
    {
        return SamplerPath::Host(HostSampleReason::Reference);
    }
    if device_sampler_available_for(device, vocab, constrained, has_penalty) {
        SamplerPath::Device
    } else if constrained {
        SamplerPath::Host(HostSampleReason::Constraint)
    } else if has_penalty {
        SamplerPath::Host(HostSampleReason::Penalty)
    } else {
        SamplerPath::Host(HostSampleReason::DeviceUnavailable)
    }
}

/// Borrowed or cached LSB-first `u32` packed allow bitset for one decode step.
#[derive(Clone)]
pub struct PackedMaskSlice<'a> {
    pub words: Cow<'a, [u32]>,
    pub cache_id: Option<u64>,
    pub any_allowed: bool,
}

/// Draft proposal distribution descriptor for on-device speculative verification.
pub enum DeviceDraftDist<'a> {
    PointMass,
    DeviceLogits(&'a Tensor),
    Sparse(&'a [(i32, f32)]),
    DenseHost(&'a [(i32, f32)]),
}

/// Sample the next token id from `logits`.
///
/// * `logits` — `[vocab]` or `[1, vocab]` for the current (last) position.
/// * `history` — token ids already in the sequence (prompt + generated), for penalties.
/// * `allowed` — an optional per-vocab mask (e.g. a JSON-constraint grammar); `false` (or
///   out-of-range) entries are forced to `-inf`.
///
/// Routed by [`sampler_path`]: the device path transfers one token id (one host sync) and never
/// the logits; the host path is [`sample_host`].
pub fn sample(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<i32> {
    let vocab = logits.elem_count();
    let path = sampler_path(logits.device(), vocab, params, allowed.is_some());
    match path {
        SamplerPath::Device if params.is_plain_greedy() && allowed.is_none() => {
            note_sampler_path(path);
            let chosen = argmax_device(logits)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            proof_rows::observe(logits, history, chosen)?;
            Ok(chosen)
        }
        SamplerPath::Device
            if allowed.is_none()
                && params.repetition_penalty == 1.0
                && params.presence_penalty == 0.0 =>
        {
            let row = logits.flatten_all()?.unsqueeze(0)?;
            let id = sample_device(&row, params, rng)?; // notes the device draw
            Ok(read_token_id(&id.get(0)?)? as i32) // the chosen id: the one host sync
        }
        SamplerPath::Device => {
            let packed = allowed.map(|a| {
                let len = vocab.min(a.len());
                let mut words = core_llm::pack_allow_mask(&a[..len]);
                let need = vocab.div_ceil(32);
                if words.len() < need {
                    words.resize(need, 0);
                }
                let any = core_llm::mask_has_any_allowed(&words, vocab);
                PackedMaskSlice {
                    words: Cow::Owned(words),
                    cache_id: None,
                    any_allowed: any,
                }
            });
            sample_with_packed_mask(logits, history, params, rng, packed)
        }
        SamplerPath::Host(_) => {
            note_sampler_path(path);
            sample_host(logits, history, params, rng, allowed)
        }
    }
}

/// Like [`sample`], accepting a pre-packed `u32` constraint bitset (with optional cached GPU mask
/// identifier) so constrained steps avoid allocating/packing full boolean vocab arrays and avoid
/// redundant HtoD uploads when cached.
pub fn sample_with_packed_mask(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    mask: Option<PackedMaskSlice<'_>>,
) -> Result<i32> {
    let vocab = logits.elem_count();
    let path = sampler_path(logits.device(), vocab, params, mask.is_some());
    if path == SamplerPath::Device && params.is_plain_greedy() && mask.is_none() {
        note_sampler_path(path);
        return argmax_device(logits);
    }
    #[cfg(feature = "cuda")]
    if path == SamplerPath::Device && logits.device().is_cuda() {
        let row = logits.flatten_all()?.unsqueeze(0)?;
        let id = cuda::sample_single_row_masked_penalized(&row, history, params, rng, mask)?;
        note_sampler_path(SamplerPath::Device);
        return Ok(id);
    }
    let bool_mask = mask.map(|m| unpack_allow_mask(&m.words, vocab));
    note_sampler_path(path);
    sample_host(logits, history, params, rng, bool_mask.as_deref())
}

/// Draw one token and its exact post-filter processed log-probability (`ln P_processed(id)`)
/// from `logits` using the shared [`core_llm::training::sample_processed_with_logprob`] math
/// (`SW-7298`).
///
/// Called only when `TextLlmRequest::capture_policy_trace` is enabled so ordinary serving keeps
/// its zero-extra-sync device / CUDA-graph fast path untouched. Uses the counted
/// `read_logits_rows` seam so host-sync accounting stays accurate on both CPU and CUDA.
pub fn sample_with_processed_logprob(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<(i32, f32)> {
    let raw: Vec<f32> = read_logits_rows(&logits.flatten_all()?.unsqueeze(0)?)?
        .pop()
        .unwrap_or_default();
    if let Some(mask) = allowed {
        if !mask.iter().take(raw.len()).any(|&a| a) {
            return Err(Error::Msg(format!(
                "constraint mask allows zero tokens in vocabulary of size {}",
                raw.len()
            )));
        }
    }
    let (token, logprob) = core_llm::training::sample_processed_with_logprob(
        &raw,
        history,
        &params.to_core(),
        params.presence_penalty_prompt_len,
        allowed,
        || rng.next_f32(),
    )
    .map_err(|e| Error::Msg(e.to_string()))?;
    Ok((token as i32, logprob))
}

fn unpack_allow_mask(words: &[u32], vocab: usize) -> Vec<bool> {
    (0..vocab)
        .map(|i| {
            let w = words.get(i >> 5).copied().unwrap_or(0);
            ((w >> (i & 31)) & 1) != 0
        })
        .collect()
}

/// On-device masked and/or repetition/presence-penalized greedy argmax over `[rows, vocab]`
/// logits (`<= 64` syncs via one `[rows]` transfer of `u32` IDs, zero logits copies).
pub fn argmax_masked_rows_device(
    logits: &Tensor,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<Vec<i32>> {
    #[cfg(feature = "cuda")]
    {
        cuda::argmax_masked_rows_device(logits, base_history, extra_histories, params, masks)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (logits, base_history, extra_histories, params, masks);
        Err(Error::Msg(
            "argmax_masked_rows_device requires a CUDA device".into(),
        ))
    }
}

/// Run exact Leviathan/Chen linear speculative verification on CUDA over target `logits: [k+1, vocab]`,
/// transferring only `[k + 3]` `u32` scalars back to the host.
#[allow(clippy::too_many_arguments)]
pub fn verify_linear_device(
    logits: &Tensor,
    draft_ids: &[i32],
    draft_dists: &[DeviceDraftDist<'_>],
    base_history: &[i32],
    params: &SamplingParams,
    stop_tokens: &[i32],
    rng: &mut impl TokenRng,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<(Vec<i32>, usize)> {
    #[cfg(feature = "cuda")]
    {
        cuda::verify_linear_device(
            logits,
            draft_ids,
            draft_dists,
            base_history,
            params,
            stop_tokens,
            rng,
            masks,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            logits,
            draft_ids,
            draft_dists,
            base_history,
            params,
            stop_tokens,
            rng,
            masks,
        );
        Err(Error::Msg(
            "verify_linear_device requires a CUDA device".into(),
        ))
    }
}

/// Run exact SpecInfer recursive rejection-sampling tree verification on CUDA over `logits: [rows, vocab]`,
/// transferring only `[3 + 2 * rows]` `u32` scalars back to the host.
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_device(
    logits: &Tensor,
    tree: &core_llm::DraftTree,
    extra_histories: &[Vec<i32>],
    base_history: &[i32],
    params: &SamplingParams,
    stop_tokens: &[i32],
    rng: &mut impl TokenRng,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<core_llm::TreeWalk> {
    #[cfg(feature = "cuda")]
    {
        cuda::verify_tree_device(
            logits,
            tree,
            extra_histories,
            base_history,
            params,
            stop_tokens,
            rng,
            masks,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            logits,
            tree,
            extra_histories,
            base_history,
            params,
            stop_tokens,
            rng,
            masks,
        );
        Err(Error::Msg(
            "verify_tree_device requires a CUDA device".into(),
        ))
    }
}

/// Draw one token per row of `logits` (`[rows, vocab]`, or `[vocab]` for one row) **without
/// copying the logits to the host**: the result is a `u32` `[rows]` tensor of token ids on the
/// logits' device, and nothing is synchronized — the caller decides when (and whether) to read
/// it. This is the seam speculative decoding samples through.
///
/// Temperature, top-k and top-p only: penalties and constraint masks are host-path features
/// ([`sampler_path`] routes them there). `temperature <= 0` is the per-row argmax and consumes no
/// randomness. Otherwise row `r` uses the `r`-th next draw of `rng`; with a counter-based
/// generator ([`SplitMix64`]) the device computes that uniform itself, bit-identical to
/// [`TokenRng::next_f32`], so a seed reproduces its draws.
///
/// On a device without the kernel ([`device_sampler_available`] is `false`) the same selection
/// rule runs on the host — the rows are copied, and the copy and the host path are counted
/// ([`HostSampleReason::DeviceUnavailable`]). A degenerate temperature (see [`sampler_path`]) takes
/// that host rule on every device ([`HostSampleReason::DegenerateTemperature`]).
///
/// Every stochastic row consumes exactly one draw of `rng` on every path, including rows that
/// degenerate to the argmax (a NaN logit, a `+inf` maximum, all `-inf`), so a seeded stream stays
/// aligned whichever path each token took.
pub fn sample_device(
    logits: &Tensor,
    params: &SamplingParams,
    rng: &mut impl TokenRng,
) -> Result<Tensor> {
    let rows = match logits.rank() {
        1 => logits.unsqueeze(0)?,
        2 => logits.clone(),
        r => {
            return Err(Error::Msg(format!(
                "sample_device: logits must be [vocab] or [rows, vocab], got rank {r}"
            )))
        }
    };
    let (n_rows, vocab) = rows.dims2()?;
    let device = rows.device().clone();
    if params.temperature <= 0.0 {
        for _ in 0..n_rows {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok(rows.argmax(1)?);
    }
    let reason = if degenerate_temperature(params.temperature) {
        HostSampleReason::DegenerateTemperature
    } else {
        HostSampleReason::DeviceUnavailable
    };
    #[cfg(feature = "cuda")]
    if reason == HostSampleReason::DeviceUnavailable && device_sampler_available(&device, vocab) {
        let x = rows.to_dtype(DType::F32)?.contiguous()?;
        let ids = match rng.reserve_counter_draws(n_rows as u64) {
            Some(state) => cuda::sample_rows(&x, params, state, None)?,
            None => {
                let mut out = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let u = rng.next_f32();
                    out.push(cuda::sample_rows(
                        &x.narrow(0, r, 1)?.contiguous()?,
                        params,
                        0,
                        Some(u),
                    )?);
                }
                Tensor::cat(&out, 0)?
            }
        };
        for _ in 0..n_rows {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok(ids);
    }

    // No device kernel (or a degenerate temperature): the same index-order rule on the host.
    let _ = vocab;
    let host = read_logits_rows(&rows)?;
    let mut ids = Vec::with_capacity(n_rows);
    for row in &host {
        note_sampler_path(SamplerPath::Host(reason));
        ids.push(select_in_index_order(row, params, rng.next_f32()) as u32);
    }
    Ok(Tensor::from_vec(ids, n_rows, &device)?)
}

/// `n` uniforms in `[0, 1)` as an f32 `[n]` tensor on `device`, bit-identical to `n` successive
/// [`TokenRng::next_f32`] calls on `rng` (which advances past them). On CUDA with a counter-based
/// generator they are generated on the device — no transfer. The uniform source for a
/// speculative acceptance test run on the device.
pub fn uniform_device(rng: &mut impl TokenRng, n: usize, device: &Device) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        if let Some(state) = rng.reserve_counter_draws(n as u64) {
            return cuda::uniform(state, n, device);
        }
    }
    let host: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
    Ok(Tensor::from_vec(host, n, device)?)
}

/// The device sampler's selection rule on the host: the reference's shaped weights, walked in
/// **index order** for the inverse-CDF draw (the same distribution as [`sample_host`]'s walk;
/// the device kernel walks in index order too, so a seeded draw lands on the same token up to
/// rounding). Any NaN, or nothing left, falls back to the argmax as the reference does.
fn select_in_index_order(v: &[f32], params: &SamplingParams, u: f32) -> i32 {
    if v.iter().any(|x| x.is_nan()) {
        return argmax_host(v);
    }
    let mut weights = nucleus_weights(v, params);
    if weights.is_empty() {
        return argmax_host(v);
    }
    weights.sort_unstable_by_key(|x| x.0);
    let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
    let target = f64::from(u) * total;
    let mut cum = 0.0f64;
    for (i, w) in &weights {
        cum += f64::from(*w);
        if *w > 0.0 && cum > target {
            return *i as i32;
        }
    }
    argmax_host(v)
}

/// The host reference sampler: pull the logits row to host f32, apply the constraint mask and the
/// penalties, then temperature + top-k + top-p and a categorical inverse-CDF draw from `rng` — the
/// distribution [`sample_device`] reproduces. Plain greedy (no penalty, no mask) still takes the
/// on-device argmax.
pub fn sample_host(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<i32> {
    // Fast path: pure greedy, no penalty, no constraint -> on-device argmax (1-element transfer).
    if params.is_plain_greedy() && allowed.is_none() {
        return argmax_device(logits);
    }

    let v = penalized_logits(logits, history, params, allowed)?;

    // Greedy after mask/penalty have been applied to the host logits.
    if params.temperature <= 0.0 {
        return Ok(argmax_host(&v));
    }

    let weights = nucleus_weights(&v, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        // Everything masked / -inf, a NaN, or a +inf maximum: the deterministic argmax fallback.
        // It still consumes this token's draw, as the device sampler does (which reserves one
        // draw per row before it sees the row), so a seeded stream stays aligned across paths.
        let _ = rng.next_f32();
        return Ok(argmax_host(&v));
    }

    // Categorical inverse-CDF draw over the (unnormalised) weights.
    let mut target = rng.next_f32() * total;
    for (i, w) in &weights {
        target -= *w;
        if target <= 0.0 {
            return Ok(*i as i32);
        }
    }
    Ok(weights.last().map(|x| x.0).unwrap_or(0) as i32)
}

/// The shaped candidate distribution [`sample`] would draw from for a **stochastic**
/// (positive-`temperature`) configuration: `(token_id, unnormalised_weight)` after the constraint
/// mask, repetition penalty, temperature, top-k, and top-p — the distribution speculative decoding
/// (stories 7259 / 7260) feeds to the backend-neutral acceptance sampler. Empty when all masked out.
///
/// A host read of the whole row: counted as a host sampling decision with
/// [`HostSampleReason::SpeculativeDistribution`].
pub fn shaped_candidates(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Result<Vec<(i32, f32)>> {
    note_sampler_path(SamplerPath::Host(HostSampleReason::SpeculativeDistribution));
    let v = penalized_logits(logits, history, params, allowed)?;
    Ok(nucleus_weights(&v, params)
        .into_iter()
        .map(|(i, w)| (i as i32, w))
        .collect())
}

/// Pull `logits` to host f32 and apply the constraint mask plus repetition and presence penalties
/// (the position-shaping shared by [`sample`] and [`shaped_candidates`]). Repetition is applied
/// first, then presence, matching the MLX backend's combined-penalty order.
fn penalized_logits(
    logits: &Tensor,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Result<Vec<f32>> {
    let mut v: Vec<f32> = read_logits_rows(&logits.flatten_all()?.unsqueeze(0)?)?
        .pop()
        .unwrap_or_default();
    penalize_host(&mut v, history, params, allowed);
    Ok(v)
}

/// Pull every row of an all-positions logits tensor `[1, n, vocab]` (or `[n, vocab]`) to host f32
/// in **one** device->host transfer — the speculative engine's verify decision (sc-24130): the
/// `n = K + 1` rows come over together, then each row is shaped on host with
/// [`sample_row_host`] / [`acceptance_target_host`], so a verify step costs one sync however wide it
/// is (the per-row [`sample`] would cost `K + 1`).
pub fn logits_rows_host(logits: &Tensor) -> Result<Vec<Vec<f32>>> {
    let (n, vocab) = match logits.dims() {
        [1, n, vocab] | [n, vocab] => (*n, *vocab),
        dims => {
            return Err(crate::error::Error::Msg(format!(
                "logits_rows_host: expected [1, n, vocab] or [n, vocab], got {dims:?}"
            )))
        }
    };
    // One n x vocab transfer (one counted sync), n counted logits-row copies.
    read_logits_rows(&logits.reshape((n, vocab))?)
}

/// On-device argmax of every row of `[1, n, vocab]` (or `[n, vocab]`) logits, brought to host as
/// **one** `n`-element transfer — the greedy verify decision's whole device->host traffic. Each row
/// is reduced by the same candle `argmax` as [`argmax_device`], so an exact tie resolves the way
/// that path's does on the same device: to the lowest index on the CPU, to an index the parallel
/// reduction does not specify on CUDA (see [`argmax_device`]).
pub fn argmax_rows_device(logits: &Tensor) -> Result<Vec<i32>> {
    let rows = argmax_rows_tensor(logits)?;
    Ok(read_token_ids(&rows)? // one n-element transfer
        .into_iter()
        .map(|t| t as i32)
        .collect())
}

/// On-device argmax of every row of `[1, n, vocab]` (or `[n, vocab]`) logits as a `[n]` `u32`
/// tensor that **stays on the device** — no host transfer. A greedy proposer keeps its draft
/// tokens here and feeds them back as device ids, so drafting issues no sync; the tokens reach the
/// host later inside the verify decision's single transfer.
pub fn argmax_rows_tensor(logits: &Tensor) -> Result<Tensor> {
    let (n, vocab) = match logits.dims() {
        [1, n, vocab] | [n, vocab] => (*n, *vocab),
        [vocab] => (1, *vocab),
        dims => {
            return Err(crate::error::Error::Msg(format!(
                "argmax_rows_tensor: expected [1, n, vocab], [n, vocab] or [vocab], got {dims:?}"
            )))
        }
    };
    Ok(logits.reshape((n, vocab))?.argmax(1)?)
}

/// [`sample`] over a logits row already on the host (from [`logits_rows_host`]): identical
/// shaping and draw, no device transfer. `row` is consumed (penalties are applied in place).
/// Counted as a host draw — the row came over for the speculative decision, or because a
/// constraint or a penalty shapes it on the host.
pub fn sample_row_host(
    mut row: Vec<f32>,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> i32 {
    note_sampler_path(SamplerPath::Host(host_row_reason(
        params,
        allowed.is_some(),
    )));
    penalize_host(&mut row, history, params, allowed);
    if params.temperature <= 0.0 {
        return argmax_host(&row);
    }
    let weights = nucleus_weights(&row, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        let _ = rng.next_f32();
        return argmax_host(&row);
    }
    let mut target = rng.next_f32() * total;
    for (i, w) in &weights {
        target -= *w;
        if target <= 0.0 {
            return *i as i32;
        }
    }
    weights.last().map(|x| x.0).unwrap_or(0) as i32
}

/// Why a decision over a logits row already on the host (from [`logits_rows_host`]) was made on
/// the host: the constraint mask or the penalty that shapes it there, else the speculative
/// decision the row came over for. The reason [`sample_row_host`] records, and the one a caller
/// records for a host acceptance draw ([`acceptance_target_host`]).
pub fn host_row_reason(params: &SamplingParams, constrained: bool) -> HostSampleReason {
    if constrained {
        HostSampleReason::Constraint
    } else if params.repetition_penalty != 1.0 || params.presence_penalty != 0.0 {
        HostSampleReason::Penalty
    } else {
        HostSampleReason::SpeculativeDistribution
    }
}

/// The target distribution a speculative acceptance draw
/// ([`core_llm::speculative::accept_token`]) tests a draft against, over a logits row already on
/// the host (from [`logits_rows_host`]): the shaped candidates ([`shaped_candidates`] over the
/// host row) or —
/// when nothing survives the shaping (every logit masked, a NaN, a `+inf` maximum) — the point
/// mass on the row's argmax, the token every sampling path ([`sample_host`], [`sample_device`],
/// [`sample_row_host`]) commits for such a row. Never empty, so a degenerate row can never commit
/// a fallback id the row itself did not choose.
pub fn acceptance_target_host(
    mut row: Vec<f32>,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Vec<(i32, f32)> {
    penalize_host(&mut row, history, params, allowed);
    let weights = nucleus_weights(&row, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        return vec![(argmax_host(&row), 1.0)];
    }
    weights.into_iter().map(|(i, w)| (i as i32, w)).collect()
}

/// The constraint mask plus repetition and presence penalties over host logits, in place (the
/// position-shaping shared by every sampling entry point). Repetition is applied first, then
/// presence, matching the MLX backend's combined-penalty order.
fn penalize_host(
    v: &mut [f32],
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) {
    // Constraint mask: forbid disallowed ids.
    if let Some(mask) = allowed {
        for (i, val) in v.iter_mut().enumerate() {
            if i >= mask.len() || !mask[i] {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    // Repetition penalty (Keskar et al. 2019 / HF CTRL formulation) over the recent window,
    // once per distinct id: HF gathers each id's logit and scatters the transformed value back,
    // so an id repeated in the window is penalised exactly once.
    if params.repetition_penalty != 1.0 && params.repetition_context > 0 {
        let start = history.len().saturating_sub(params.repetition_context);
        let mut penalized = HashSet::with_capacity(history.len() - start);
        for &tok in history[start..].iter().filter(|&&t| penalized.insert(t)) {
            if let Some(slot) = usize::try_from(tok).ok().and_then(|i| v.get_mut(i)) {
                *slot = if *slot < 0.0 {
                    *slot * params.repetition_penalty
                } else {
                    *slot / params.repetition_penalty
                };
            }
        }
    }

    // Presence penalty is additive and count-independent. It covers the full prompt + generated
    // history, unlike the independently windowed CTRL repetition penalty. Invalid token ids are
    // ignored, and a repeated id is adjusted exactly once.
    if params.presence_penalty != 0.0 {
        let mut seen = HashSet::with_capacity(history.len());
        let start = if params.presence_penalty_generated_only {
            params.presence_penalty_prompt_len.min(history.len())
        } else {
            0
        };
        for &tok in &history[start..] {
            if seen.insert(tok) {
                if let Some(slot) = usize::try_from(tok).ok().and_then(|i| v.get_mut(i)) {
                    *slot -= params.presence_penalty;
                }
            }
        }
    }
}

/// Temperature + top-k + top-p shaping into `(index, unnormalised_weight)` candidates. Assumes
/// `params.temperature > 0`; returns empty when all logits are masked (`-inf`).
fn nucleus_weights(v: &[f32], params: &SamplingParams) -> Vec<(usize, f32)> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Vec::new();
    }
    let inv_t = 1.0 / params.temperature;
    let mut weights: Vec<(usize, f32)> = v
        .iter()
        .enumerate()
        .map(|(i, &x)| (i, ((x - max) * inv_t).exp()))
        .collect();

    // top-k: keep the k highest-weight tokens (descending weight, ties to lower index).
    if params.top_k > 0 && params.top_k < weights.len() {
        weights.select_nth_unstable_by(params.top_k - 1, |a, b| weight_desc_index_asc(*a, *b));
        weights.truncate(params.top_k);
    }

    // top-p nucleus.
    if params.top_p < 1.0 {
        weights = nucleus_select(&weights, params.top_p);
    }
    weights
}

/// The nucleus weights (temperature, then top-k, then top-p) with a min-p filter between top-k
/// and top-p: the order ComfyUI and Hugging Face use. Min-p drops every candidate whose
/// probability is below `min_p` times the most likely candidate's; weights are relative to the
/// row maximum, so that is a weight below `min_p * max_weight`. `min_p <= 0` gives the plain
/// nucleus weights.
pub fn min_p_weights(v: &[f32], params: &SamplingParams, min_p: f32) -> Vec<(usize, f32)> {
    if min_p <= 0.0 {
        return nucleus_weights(v, params);
    }
    let mut weights = nucleus_weights(
        v,
        &SamplingParams {
            top_p: 1.0,
            ..*params
        },
    );
    let max_weight = weights.iter().map(|x| x.1).fold(0.0f32, f32::max);
    let cutoff = min_p * max_weight;
    weights.retain(|x| x.1 >= cutoff);
    if params.top_p < 1.0 {
        weights = nucleus_select(&weights, params.top_p);
    }
    weights
}

/// A seeded host sampler with a min-p filter, for the engine's token-at-a-time loop
/// ([`generate_with_sampler`](crate::decode::generate_with_sampler)). The device sampler has no
/// min-p threshold, so every stochastic draw reads its logits row on the host
/// ([`HostSampleReason::MinP`]); greedy (`temperature <= 0`) after the penalties stays the argmax.
/// The draw is [`sample_host`]'s inverse-CDF walk over [`min_p_weights`].
#[derive(Clone, Debug)]
pub struct MinPSampler {
    params: SamplingParams,
    min_p: f32,
    rng: SplitMix64,
}

impl MinPSampler {
    /// `params` shape the row as everywhere else; `min_p` in `[0, 1]` filters after top-k.
    pub fn new(params: SamplingParams, min_p: f32, seed: u64) -> Result<Self> {
        if !(0.0..=1.0).contains(&min_p) {
            return Err(Error::Msg(format!("min_p {min_p} is outside [0, 1]")));
        }
        Ok(Self {
            params,
            min_p,
            rng: SplitMix64::new(seed),
        })
    }

    /// Draw one token from a `[vocab]`, `[1, vocab]` or `[1, 1, vocab]` logits row.
    pub fn draw(&mut self, logits: &Tensor, history: &[i32]) -> Result<i32> {
        let mut v = read_logits_rows(&logits.flatten_all()?.unsqueeze(0)?)?
            .pop()
            .unwrap_or_default();
        penalize_host(&mut v, history, &self.params, None);
        if self.params.temperature <= 0.0 {
            return Ok(argmax_host(&v));
        }
        let weights = min_p_weights(&v, &self.params, self.min_p);
        let total: f32 = weights.iter().map(|x| x.1).sum();
        if total <= 0.0 || !total.is_finite() {
            let _ = self.rng.next_f32();
            return Ok(argmax_host(&v));
        }
        let mut target = self.rng.next_f32() * total;
        for (i, w) in &weights {
            target -= *w;
            if target <= 0.0 {
                return Ok(*i as i32);
            }
        }
        Ok(weights.last().map(|x| x.0).unwrap_or(0) as i32)
    }
}

impl crate::decode::TokenSampler for MinPSampler {
    fn begin_generation(&mut self, prompt_len: usize, generated_only: bool) -> Result<()> {
        self.params.presence_penalty_prompt_len = prompt_len;
        self.params.presence_penalty_generated_only = generated_only;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        Ok(())
    }

    fn sample(
        &mut self,
        logits: &Tensor,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<(i32, SamplerPath)> {
        if allowed.is_some() {
            return Err(Error::Msg(
                "MinPSampler does not take a constraint mask".into(),
            ));
        }
        let path = if self.params.temperature <= 0.0 {
            SamplerPath::Host(host_row_reason(&self.params, false))
        } else {
            SamplerPath::Host(HostSampleReason::MinP)
        };
        Ok((self.draw(logits, history)?, path))
    }
}

fn sparse_penalized_candidates(
    candidates: &[i32],
    scores: &[f32],
    width: usize,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Vec<(usize, f32)> {
    let mut entries: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
    let mut id_to_slots: HashMap<i32, Vec<usize>> = HashMap::with_capacity(candidates.len());
    for (&tok, &score) in candidates.iter().zip(scores) {
        let Ok(u) = usize::try_from(tok) else {
            continue;
        };
        if u >= width {
            continue;
        }
        if let Some(mask) = allowed {
            if !mask.get(u).copied().unwrap_or(false) {
                continue;
            }
        }
        let idx = entries.len();
        entries.push((u, score));
        id_to_slots.entry(tok).or_default().push(idx);
    }
    if entries.is_empty() {
        return entries;
    }

    if params.repetition_penalty != 1.0 && params.repetition_context > 0 {
        let rep_start = history.len().saturating_sub(params.repetition_context);
        let mut seen = HashSet::with_capacity(entries.len());
        for &tok in &history[rep_start..] {
            if let Some(slots) = id_to_slots.get(&tok) {
                if seen.insert(tok) {
                    for &slot_idx in slots {
                        let slot = &mut entries[slot_idx].1;
                        *slot = if *slot < 0.0 {
                            *slot * params.repetition_penalty
                        } else {
                            *slot / params.repetition_penalty
                        };
                    }
                }
            }
        }
    }

    if params.presence_penalty != 0.0 {
        let pres_start = if params.presence_penalty_generated_only {
            params.presence_penalty_prompt_len.min(history.len())
        } else {
            0
        };
        let mut seen = HashSet::with_capacity(entries.len());
        for &tok in &history[pres_start..] {
            if let Some(slots) = id_to_slots.get(&tok) {
                if seen.insert(tok) {
                    for &slot_idx in slots {
                        entries[slot_idx].1 -= params.presence_penalty;
                    }
                }
            }
        }
    }

    entries.sort_unstable_by_key(|&(u, _)| u);
    entries
}

fn sparse_argmax(entries: &[(usize, f32)]) -> i32 {
    let Some(&(mut best_u, mut best_s)) = entries.first() else {
        return 0;
    };
    for &(u, s) in &entries[1..] {
        if !s.is_nan() && (best_s.is_nan() || s > best_s || (s == best_s && u < best_u)) {
            best_s = s;
            best_u = u;
        } else if s.is_nan() && best_s.is_nan() && u < best_u {
            best_u = u;
        }
    }
    best_u as i32
}

fn sparse_nucleus_weights(entries: &[(usize, f32)], params: &SamplingParams) -> Vec<(i32, f32)> {
    let max = entries
        .iter()
        .map(|x| x.1)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Vec::new();
    }
    let inv_t = 1.0 / params.temperature;
    let mut weights: Vec<(usize, f32)> = entries
        .iter()
        .filter_map(|&(u, s)| {
            let w = ((s - max) * inv_t).exp();
            (w > 0.0).then_some((u, w))
        })
        .collect();
    if weights.is_empty() {
        return Vec::new();
    }
    if params.top_k > 0 && params.top_k < weights.len() {
        weights.select_nth_unstable_by(params.top_k - 1, |a, b| weight_desc_index_asc(*a, *b));
        weights.truncate(params.top_k);
    }
    if params.top_p < 1.0 {
        weights = nucleus_select(&weights, params.top_p);
    }
    weights.into_iter().map(|(u, w)| (u as i32, w)).collect()
}

/// Sparse equivalent of [`shaped_candidates`] over `candidates` / `scores` without allocating a
/// full `width`-wide dense logits row on the host.
pub fn shape_sparse_candidates(
    candidates: &[i32],
    scores: &[f32],
    width: usize,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Vec<(i32, f32)> {
    let entries = sparse_penalized_candidates(candidates, scores, width, history, params, allowed);
    sparse_nucleus_weights(&entries, params)
}

type SparseSampleResult = (i32, Option<Vec<(i32, f32)>>);

/// Sparse equivalent of sampling from `candidates` / `scores` without allocating a `width`-wide
/// dense logits row or pulling logits from device. Returns `(chosen, dist_opt)`.
pub fn sample_sparse_candidates(
    candidates: &[i32],
    scores: &[f32],
    width: usize,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Option<SparseSampleResult> {
    let entries = sparse_penalized_candidates(candidates, scores, width, history, params, allowed);
    if entries.is_empty() {
        return None;
    }
    if params.temperature <= 0.0 {
        let mut best: Option<(usize, f32)> = None;
        for &(u, s) in &entries {
            best = match best {
                Some((bu, bs)) if s < bs || (s == bs && u > bu) || s.is_nan() => Some((bu, bs)),
                _ => Some((u, s)),
            };
        }
        return best.map(|(u, _)| (u as i32, None));
    }
    if degenerate_temperature(params.temperature) || entries.iter().any(|x| x.1.is_nan()) {
        let _ = rng.next_f32();
        let top = sparse_argmax(&entries);
        return Some((top, Some(vec![(top, 1.0)])));
    }
    let weights = sparse_nucleus_weights(&entries, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() {
        let _ = rng.next_f32();
        return Some((sparse_argmax(&entries), Some(Vec::new())));
    }
    let mut target = rng.next_f32() * total;
    for &(i, w) in &weights {
        target -= w;
        if target <= 0.0 {
            return Some((i, Some(weights)));
        }
    }
    let chosen = weights.last().map(|x| x.0).unwrap_or(0);
    Some((chosen, Some(weights)))
}

/// On-device argmax of a `[vocab]` / `[1, vocab]` logits row. Greedy fast path — avoids pulling the
/// full vocabulary to the host.
///
/// **Exact ties are device-dependent.** On the CPU, candle's `argmax` keeps the first maximum, so a
/// tie breaks to the lowest index exactly as the host scan ([`argmax_host`]) does. On CUDA (and
/// Metal) it is a parallel tree reduction that does **not** guarantee which of several equal
/// maxima it returns, so a row whose top logits are exactly equal can resolve to a different index
/// than the host scan. Greedy decoding is therefore path-independent only up to exact ties; a
/// parity check over device argmaxes must excuse an exact (or within-one-ULP) tie rather than
/// assume the lowest index.
pub fn argmax_device(logits: &Tensor) -> Result<i32> {
    Ok(read_token_id(&single_row_argmax(logits)?)? as i32)
}

fn single_row_argmax(logits: &Tensor) -> Result<Tensor> {
    Ok(logits.flatten_all()?.argmax(0)?)
}

/// Keep the ordinary CUDA tie choice for every provisional position. IDs stay on the
/// device until the engine reads its normal combined target/draft decision buffer.
pub(crate) fn ordinary_target_argmaxes(logits: &Tensor) -> Result<Tensor> {
    let rows = logits.squeeze(0)?;
    let chosen = (0..rows.dim(0)?)
        .map(|i| single_row_argmax(&rows.get(i)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::stack(&chosen, 0)?)
}

// Every device->host read in this module goes through the three counted helpers below, so the
// per-request counters (`host_syncs`, `logits_to_host`) cannot miss a transfer made here. The
// `host_reads_go_through_the_counted_helpers` test scans this file and fails on a raw
// `to_vec*` / `to_scalar` call anywhere else.

/// Read one token id (a scalar `u32` tensor) to the host: one counted host sync.
fn read_token_id(id: &Tensor) -> Result<u32> {
    note_host_sync();
    Ok(id.to_scalar::<u32>()?)
}

/// Read a `[n]` tensor of token ids to the host: one counted host sync (an `n`-element copy,
/// never the logits — no logits-row copy is counted).
pub(crate) fn read_token_ids(ids: &Tensor) -> Result<Vec<u32>> {
    note_host_sync();
    Ok(ids.to_vec1::<u32>()?)
}

/// Read a `[rows, vocab]` logits tensor to host f32: one counted host sync, and one counted
/// logits-row copy per row.
fn read_logits_rows(rows: &Tensor) -> Result<Vec<Vec<f32>>> {
    note_host_sync();
    let host = rows.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    for _ in &host {
        note_logits_to_host();
    }
    Ok(host)
}

/// Host-side argmax over an f32 slice; first maximum wins (ties → lowest index).
pub fn argmax_host(v: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_val {
            best_val = x;
            best = i;
        }
    }
    best as i32
}

/// Descending by weight, ascending by index on ties — a total order so selection is deterministic.
fn weight_desc_index_asc(a: (usize, f32), b: (usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// Heap-ordered nucleus: pop highest-weight tokens until the cumulative weight reaches
/// `top_p * total`, always keeping at least one. Ties break to lower index. The mass is accumulated
/// in f64 (sc-24133): an f32 running sum over a wide vocabulary drifts by more than a tail token's
/// weight, which moved the nucleus boundary by rounding alone (on a 5000-token row the f32 sum
/// crossed the threshold one token early, 5e-6 of the mass before the exact crossing). `mlx-llm`'s
/// `nucleus_select` accumulates in f64 the same way.
///
/// **Device divergence at the boundary (documented tolerance).** The device sampler finds the same
/// threshold from its own `expf` weights truncated to fixed point (`floor(w * 2^40)`, so its mass
/// is short by at most `vocab * 2^-40`) and a `ceil` over the tie run; this function sums the f32
/// weights in f64. When the descending prefix mass lands within that rounding gap (plus an `expf`
/// ulp per weight) of `top_p * total`, the two kept-sets can differ by the tokens inside the gap:
/// one token whenever the boundary tokens weigh more than the gap (every realistic row, where the
/// gap is ~1e-7 of the mass or less), and none when the boundary is exact in both arithmetics
/// (e.g. equal weights of `1.0` with `top_p * count` an integer). The CUDA test
/// `nucleus_boundary_divergence_is_at_most_one_token` pins exactly that: equal kept-set sizes on
/// exact boundaries, `|device - host| <= 1` on boundaries placed at the rounding edge.
fn nucleus_select(weights: &[(usize, f32)], top_p: f32) -> Vec<(usize, f32)> {
    let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
    let threshold = f64::from(top_p.max(0.0)) * total;
    // Fast path, same result: the kept set is a prefix of the (weight desc, index asc) order, so
    // when the candidates weighing at least `cutoff` already reach the threshold, sorting just
    // them gives exactly the prefix the full heap would pop — every omitted token weighs less
    // than every candidate and comes after all of them, and the f64 running sum adds the same
    // weights in the same order. Shaped weights are relative to the row maximum (1.0), so a
    // sharp row has a handful of candidates above 1e-3 instead of the whole vocabulary.
    let max_weight = weights.iter().map(|x| x.1).fold(0.0f32, f32::max);
    for cutoff in [1e-3f32, 1e-6] {
        let cutoff = cutoff * max_weight;
        let mut candidates: Vec<(usize, f32)> =
            weights.iter().copied().filter(|x| x.1 >= cutoff).collect();
        if candidates.len() * 4 > weights.len() {
            break; // Not selective: the heap below is as cheap.
        }
        candidates.sort_unstable_by(|a, b| weight_desc_index_asc(*a, *b));
        let mut cum = 0.0f64;
        for (n, &(_, w)) in candidates.iter().enumerate() {
            cum += f64::from(w);
            if cum >= threshold {
                candidates.truncate(n + 1);
                return candidates;
            }
        }
    }
    let mut heap: BinaryHeap<ByWeight> = weights.iter().map(|&(i, w)| ByWeight(i, w)).collect();
    let mut kept = Vec::new();
    let mut cum = 0.0f64;
    while let Some(ByWeight(i, w)) = heap.pop() {
        kept.push((i, w));
        cum += f64::from(w);
        if cum >= threshold {
            break;
        }
    }
    kept
}

/// Max-heap ordering by weight; ties resolve so the *lower* index is popped first (deterministic).
struct ByWeight(usize, f32);

impl PartialEq for ByWeight {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for ByWeight {}
impl PartialOrd for ByWeight {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ByWeight {
    fn cmp(&self, other: &Self) -> Ordering {
        // Larger weight is "greater" (popped first). On equal weight, the lower index is "greater"
        // so it pops first — reverse the index comparison.
        self.1
            .total_cmp(&other.1)
            .then_with(|| other.0.cmp(&self.0))
    }
}

/// The CUDA device sampler: NVRTC-compiled kernels (`sampler_cuda.cu`), one block per row.
/// Why a kernel: at the pinned Candle rev, `arg_sort_last_dim` sorts a row inside one block's
/// shared memory (a 248k vocabulary does not fit) and `cumsum` is a triangular matmul
/// (quadratic in the vocabulary), so top-k / top-p cannot be expressed with Candle ops.
/// The device sampler's kernels, compiled through the shared nvrtc compile-once seam (sc-24137 /
/// sc-23990): once per device, failure cached, no build.rs. Listed in
/// [`NVRTC_SOURCES`](super::NVRTC_SOURCES).
pub(crate) const SAMPLER_SRC: candle_quant_kernels::KernelSource =
    candle_quant_kernels::KernelSource {
        name: "candle_llm_sampler_v1",
        src: include_str!("sampler_cuda.cu"),
        cc_floor: (7, 0),
    };

#[cfg(feature = "cuda")]
// Every `unsafe` block here carries the invariant it relies on (sc-27399, sc-27400).
#[warn(clippy::undocumented_unsafe_blocks)]
mod cuda {
    use super::SamplingParams;
    use crate::error::Result;
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::CudaFunction;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::WrapErr;
    use candle_core::op::BackpropOp;
    use candle_core::{CpuStorage, CudaStorage, CustomOp1, Device, Layout, Shape, Storage, Tensor};
    use candle_quant_kernels::KernelSource;

    /// Must equal `SAMPLER_THREADS` in the kernel source (block reductions assume 32 full warps).
    const THREADS: u32 = 1024;

    #[cfg(test)]
    thread_local! {
        /// Test hook: resolve this thread's sampler kernels from another [`KernelSource`] (a
        /// deliberately broken one exercises the seam's cached-failure path).
        pub(super) static SOURCE_OVERRIDE: std::cell::Cell<Option<KernelSource>> =
            const { std::cell::Cell::new(None) };
    }

    fn source() -> KernelSource {
        #[cfg(test)]
        if let Some(src) = SOURCE_OVERRIDE.with(std::cell::Cell::get) {
            return src;
        }
        super::SAMPLER_SRC
    }

    /// The sampler function `name` on `dev`, from the seam's per-device cache.
    fn function(dev: &candle_core::CudaDevice, name: &str) -> candle_core::Result<CudaFunction> {
        source()
            .compiled(dev)
            .and_then(|kernel| kernel.function(name))
            .map_err(|e| candle_core::Error::Msg(format!("sampler CUDA kernel: {e}")))
    }

    /// Whether the sampler kernel is compiled and loaded on `device`. The seam caches the compile
    /// outcome per device — success or failure — so after the first call this is a cache lookup.
    /// A failure is logged once (`tracing::warn!`) and the caller routes to the host with
    /// [`super::HostSampleReason::DeviceUnavailable`].
    pub(super) fn kernel_available(device: &Device) -> bool {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let loaded = (|| -> candle_core::Result<()> {
            function(device.as_cuda_device()?, "candle_llm_sample_rows_f32")?;
            Ok(())
        })();
        match loaded {
            Ok(()) => true,
            Err(error) => {
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(
                        %error,
                        "candle-llm device sampler kernel unavailable; temperature/top-k/top-p \
                         requests fall back to the host reference (host:device_unavailable)"
                    );
                }
                false
            }
        }
    }

    struct SampleRows {
        inv_t: f32,
        top_k: u32,
        top_p: f32,
        state: u64,
        /// `>= 0` replaces the counter-derived uniform (single-row, non-counter RNG).
        u_override: f32,
    }

    impl CustomOp1 for SampleRows {
        fn name(&self) -> &'static str {
            "candle-llm-sample-rows"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
            candle_core::bail!("device sampler invoked on CPU")
        }

        fn cuda_fwd(
            &self,
            storage: &CudaStorage,
            layout: &Layout,
        ) -> candle_core::Result<(CudaStorage, Shape)> {
            let dev = storage.device().clone();
            let (rows, vocab) = layout.shape().dims2()?;
            let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
                candle_core::Error::Msg("device sampler input must be contiguous".into())
            })?;
            let x = storage.as_cuda_slice::<f32>()?.slice(start..end);
            // SAFETY: one block per row, whose thread 0 writes that row's id, so the
            // uninitialised buffer is fully overwritten before it is read.
            let mut out = unsafe { dev.alloc::<u32>(rows) }?;
            let function = function(&dev, "candle_llm_sample_rows_f32")?;
            let vocab = crate::primitives::launch_u32(vocab, "sampler vocab")?;
            let config = LaunchConfig {
                grid_dim: (
                    crate::primitives::launch_grid_x(rows, "sampler rows")?,
                    1,
                    1,
                ),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let stream = dev.cuda_stream();
            let mut builder = stream.launch_builder(&function);
            builder
                .arg(&x)
                .arg(&vocab)
                .arg(&self.inv_t)
                .arg(&self.top_k);
            builder
                .arg(&self.top_p)
                .arg(&self.state)
                .arg(&self.u_override)
                .arg(&mut out);
            // SAFETY: the arguments match `candle_llm_sample_rows_f32` in `sampler_cuda.cu` in
            // order and type; `x` is the contiguous `[rows, vocab]` input and `out` holds `rows`
            // ids, one per block.
            unsafe { builder.launch(config) }.w()?;
            Ok((CudaStorage::wrap_cuda_slice(out, dev), Shape::from(rows)))
        }
    }

    /// Token ids `u32 [rows]` for contiguous f32 `x: [rows, vocab]` on a CUDA device. The caller
    /// has routed degenerate temperatures (`1/T` not finite and non-zero) to the host.
    pub(super) fn sample_rows(
        x: &Tensor,
        params: &SamplingParams,
        state: u64,
        u_override: Option<f32>,
    ) -> Result<Tensor> {
        let inv_t = 1.0 / params.temperature;
        debug_assert!(inv_t.is_finite() && inv_t > 0.0, "degenerate temperature");
        let op = SampleRows {
            inv_t,
            top_k: u32::try_from(params.top_k).unwrap_or(u32::MAX),
            top_p: params.top_p,
            state,
            u_override: u_override.unwrap_or(-1.0),
        };
        Ok(x.apply_op1_no_bwd(&op)?)
    }

    /// `n` SplitMix64 uniforms from `state`, generated on `device`.
    pub(super) fn uniform(state: u64, n: usize, device: &Device) -> Result<Tensor> {
        let dev = device.as_cuda_device()?.clone();
        // SAFETY: one thread per element writes it (`i < n`), so the uninitialised buffer is
        // fully overwritten before it is read; an empty buffer is never read.
        let mut out = unsafe { dev.alloc::<f32>(n) }?;
        if n > 0 {
            let function = function(&dev, "candle_llm_splitmix_uniform_f32")?;
            let count = crate::primitives::launch_u32(n, "uniform count")?;
            let stream = dev.cuda_stream();
            let mut builder = stream.launch_builder(&function);
            builder.arg(&state).arg(&count).arg(&mut out);
            // SAFETY: the arguments match `candle_llm_splitmix_uniform_f32(u64, u32, float*)` in
            // `sampler_cuda.cu`, and `out` holds the `count` elements the bounded threads write.
            unsafe { builder.launch(LaunchConfig::for_num_elems(count)) }.w()?;
        }
        let storage = Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev));
        Ok(Tensor::from_storage(storage, n, BackpropOp::none(), false))
    }

    const MASK_CACHE_CAP: usize = 64;

    struct MaskGpuCache {
        entries: std::collections::VecDeque<((u64, usize), Tensor)>,
    }

    impl Default for MaskGpuCache {
        fn default() -> Self {
            Self {
                entries: std::collections::VecDeque::with_capacity(MASK_CACHE_CAP),
            }
        }
    }

    thread_local! {
        static MASK_GPU_CACHE: std::cell::RefCell<MaskGpuCache> =
            std::cell::RefCell::new(MaskGpuCache::default());
    }

    fn upload_or_cached_mask(
        mask: &super::PackedMaskSlice<'_>,
        vocab: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let need_words = vocab.div_ceil(32);
        if let Some(cache_id) = mask.cache_id {
            if let Some(hit) = MASK_GPU_CACHE.with(|c| {
                let mut cache = c.borrow_mut();
                let pos = cache.entries.iter().position(|(k, t)| {
                    *k == (cache_id, vocab)
                        && t.device().same_device(device)
                        && t.elem_count() >= need_words
                })?;
                let (k, t) = cache.entries.remove(pos)?;
                let out = t.clone();
                cache.entries.push_back((k, t));
                Some(out)
            }) {
                return Ok(hit);
            }
            let uploaded = upload_mask_words(&mask.words, need_words, device)?;
            MASK_GPU_CACHE.with(|c| {
                let mut cache = c.borrow_mut();
                if cache.entries.len() >= MASK_CACHE_CAP {
                    cache.entries.pop_front();
                }
                cache
                    .entries
                    .push_back(((cache_id, vocab), uploaded.clone()));
            });
            return Ok(uploaded);
        }
        upload_mask_words(&mask.words, need_words, device)
    }

    fn upload_mask_words(words: &[u32], need_words: usize, device: &Device) -> Result<Tensor> {
        if words.len() == need_words {
            Ok(Tensor::from_slice(words, need_words, device)?)
        } else if words.len() > need_words {
            Ok(Tensor::from_slice(
                &words[..need_words],
                need_words,
                device,
            )?)
        } else {
            let mut padded = Vec::with_capacity(need_words);
            padded.extend_from_slice(words);
            padded.resize(need_words, 0);
            Ok(Tensor::from_vec(padded, need_words, device)?)
        }
    }

    fn prepare_batch_masks(
        row_masks: &[Option<super::PackedMaskSlice<'_>>],
        vocab: usize,
        device: &Device,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut unique: Vec<(Option<u64>, Tensor)> = Vec::new();
        let mut row_idx = Vec::with_capacity(row_masks.len());
        for opt in row_masks {
            match opt {
                None => row_idx.push(candle_quant_kernels::SPEC_NO_INDEX),
                Some(mask) => {
                    let existing = mask
                        .cache_id
                        .and_then(|cid| unique.iter().position(|(id, _)| *id == Some(cid)));
                    let slot = if let Some(pos) = existing {
                        pos
                    } else {
                        let t = upload_or_cached_mask(mask, vocab, device)?;
                        unique.push((mask.cache_id, t));
                        unique.len() - 1
                    };
                    row_idx.push(slot as u32);
                }
            }
        }
        if unique.is_empty() {
            return Ok((None, None));
        }
        let masks_2d = if unique.len() == 1 {
            unique[0].1.unsqueeze(0)?
        } else {
            let refs: Vec<&Tensor> = unique.iter().map(|(_, t)| t).collect();
            Tensor::stack(&refs, 0)?
        };
        let rmi_t = Tensor::from_vec(row_idx, row_masks.len(), device)?;
        Ok((Some(masks_2d), Some(rmi_t)))
    }

    struct BatchPenaltyTensors {
        pres_bitset: Option<Tensor>,
        extra_pres_ids: Option<Tensor>,
        extra_pres_offsets: Option<Tensor>,
        rep_ids: Option<Tensor>,
        rep_offsets: Option<Tensor>,
    }

    fn build_batch_penalties(
        base_history: &[i32],
        extra_histories: &[&[i32]],
        params: &SamplingParams,
        vocab: usize,
        device: &Device,
    ) -> Result<BatchPenaltyTensors> {
        let rows = extra_histories.len();
        let mut pres_bitset = None;
        let mut extra_pres_ids = None;
        let mut extra_pres_offsets = None;
        if params.presence_penalty != 0.0 {
            let words_len = vocab.div_ceil(32);
            let mut bitset = vec![0u32; words_len];
            let pres_boundary = if params.presence_penalty_generated_only {
                params.presence_penalty_prompt_len
            } else {
                0
            };
            let base_start = pres_boundary.min(base_history.len());
            let mut any_base = false;
            for &tok in &base_history[base_start..] {
                if let Ok(u) = usize::try_from(tok) {
                    if u < vocab {
                        bitset[u >> 5] |= 1u32 << (u & 31);
                        any_base = true;
                    }
                }
            }
            let mut ep_ids = Vec::new();
            let mut ep_offs = Vec::with_capacity(rows + 1);
            ep_offs.push(0u32);
            for extra in extra_histories {
                for (offset_in_extra, &tok) in extra.iter().enumerate() {
                    if base_history.len() + offset_in_extra < pres_boundary {
                        continue;
                    }
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab && ((bitset[u >> 5] >> (u & 31)) & 1) == 0 {
                            ep_ids.push(u as u32);
                        }
                    }
                }
                ep_offs.push(ep_ids.len() as u32);
            }
            if any_base {
                pres_bitset = Some(Tensor::from_vec(bitset, words_len, device)?);
            }
            if !ep_ids.is_empty() {
                let n = ep_ids.len();
                extra_pres_ids = Some(Tensor::from_vec(ep_ids, n, device)?);
                extra_pres_offsets = Some(Tensor::from_vec(ep_offs, rows + 1, device)?);
            }
        }

        let mut rep_ids = None;
        let mut rep_offsets = None;
        if params.repetition_penalty != 1.0 && params.repetition_context > 0 {
            let mut all_ids = Vec::new();
            let mut offs = Vec::with_capacity(rows + 1);
            offs.push(0u32);
            let mut seen = super::HashSet::with_capacity(
                params.repetition_context.min(base_history.len() + 32),
            );
            for extra in extra_histories {
                seen.clear();
                let total_len = base_history.len() + extra.len();
                let tail_start = total_len.saturating_sub(params.repetition_context);
                let base_start = tail_start.min(base_history.len());
                for &tok in &base_history[base_start..] {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab && seen.insert(u as u32) {
                            all_ids.push(u as u32);
                        }
                    }
                }
                let extra_start = tail_start.saturating_sub(base_history.len());
                for &tok in &extra[extra_start..] {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab && seen.insert(u as u32) {
                            all_ids.push(u as u32);
                        }
                    }
                }
                offs.push(all_ids.len() as u32);
            }
            if !all_ids.is_empty() {
                let n = all_ids.len();
                rep_ids = Some(Tensor::from_vec(all_ids, n, device)?);
                rep_offsets = Some(Tensor::from_vec(offs, rows + 1, device)?);
            }
        }

        Ok(BatchPenaltyTensors {
            pres_bitset,
            extra_pres_ids,
            extra_pres_offsets,
            rep_ids,
            rep_offsets,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_and_shape_with_state(
        logits: &Tensor,
        masks: Option<&Tensor>,
        rmi: Option<&Tensor>,
        penalties: &BatchPenaltyTensors,
        params: &SamplingParams,
        rng_state: u64,
        u_override: f32,
        want_probs: bool,
        want_ids: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let logits_f32 = logits.to_dtype(candle_core::DType::F32)?.contiguous()?;
        let needs_prepare = penalties.rep_ids.is_some()
            || penalties.pres_bitset.is_some()
            || penalties.extra_pres_ids.is_some();
        let shaped_input = if needs_prepare {
            candle_quant_kernels::prepare_masked_penalized_f32(
                &logits_f32,
                masks,
                rmi,
                penalties.pres_bitset.as_ref(),
                penalties.extra_pres_ids.as_ref(),
                penalties.extra_pres_offsets.as_ref(),
                params.presence_penalty,
                penalties.rep_ids.as_ref(),
                penalties.rep_offsets.as_ref(),
                params.repetition_penalty,
            )?
        } else {
            logits_f32
        };
        let inv_t = if params.temperature <= 0.0 {
            0.0
        } else {
            1.0 / params.temperature
        };
        let top_k = u32::try_from(params.top_k).unwrap_or(u32::MAX);
        Ok(candle_quant_kernels::shape_and_sample_f32(
            &shaped_input,
            masks,
            rmi,
            inv_t,
            top_k,
            params.top_p,
            rng_state,
            u_override,
            want_probs,
            want_ids,
        )?)
    }

    pub(super) fn sample_single_row_masked_penalized(
        logits: &Tensor,
        history: &[i32],
        params: &SamplingParams,
        rng: &mut impl super::TokenRng,
        mask: Option<super::PackedMaskSlice<'_>>,
    ) -> Result<i32> {
        let (_rows, vocab) = logits.dims2()?;
        let dev = logits.device();
        let (masks_t, rmi_t) = prepare_batch_masks(&[mask], vocab, dev)?;
        let penalties = build_batch_penalties(history, &[&[]], params, vocab, dev)?;
        let (rng_state, u_override) = if params.temperature <= 0.0 {
            (0, -1.0)
        } else if let Some(state) = rng.reserve_counter_draws(1) {
            (state, -1.0)
        } else {
            (0, rng.next_f32())
        };
        let (_, ids_opt) = prepare_and_shape_with_state(
            logits,
            masks_t.as_ref(),
            rmi_t.as_ref(),
            &penalties,
            params,
            rng_state,
            u_override,
            false,
            true,
        )?;
        let ids = ids_opt.ok_or_else(|| {
            crate::error::Error::Msg("sample_single_row_masked_penalized missing ids output".into())
        })?;
        Ok(super::read_token_id(&ids.get(0)?)? as i32)
    }

    pub(super) fn argmax_masked_rows_device(
        logits: &Tensor,
        base_history: &[i32],
        extra_histories: &[&[i32]],
        params: &SamplingParams,
        masks: &[Option<super::PackedMaskSlice<'_>>],
    ) -> Result<Vec<i32>> {
        let (rows, vocab) = match logits.dims() {
            [1, n, v] | [n, v] => (*n, *v),
            dims => {
                return Err(crate::error::Error::Msg(format!(
                    "argmax_masked_rows_device: expected [1, n, v] or [n, v], got {dims:?}"
                )))
            }
        };
        let rows_2d = logits.reshape((rows, vocab))?;
        let dev = rows_2d.device();
        let (masks_t, rmi_t) = prepare_batch_masks(masks, vocab, dev)?;
        let penalties = build_batch_penalties(base_history, extra_histories, params, vocab, dev)?;
        let mut greedy_params = *params;
        greedy_params.temperature = 0.0;
        let (_, ids_opt) = prepare_and_shape_with_state(
            &rows_2d,
            masks_t.as_ref(),
            rmi_t.as_ref(),
            &penalties,
            &greedy_params,
            0,
            -1.0,
            false,
            true,
        )?;
        let ids = ids_opt.ok_or_else(|| {
            crate::error::Error::Msg("argmax_masked_rows_device missing ids output".into())
        })?;
        Ok(super::read_token_ids(&ids)?
            .into_iter()
            .map(|id| id as i32)
            .collect())
    }

    fn stop_tokens_tensor(stop_tokens: &[i32], device: &Device) -> Result<Option<Tensor>> {
        let valid: Vec<u32> = stop_tokens
            .iter()
            .filter_map(|&t| u32::try_from(t).ok())
            .collect();
        if valid.is_empty() {
            Ok(None)
        } else {
            let n = valid.len();
            Ok(Some(Tensor::from_vec(valid, n, device)?))
        }
    }

    fn reserve_verify_draws(
        rng: &mut impl super::TokenRng,
        draws_needed: usize,
        device: &Device,
    ) -> Result<(u64, Option<Tensor>)> {
        if let Some(state) = rng.reserve_counter_draws(draws_needed as u64) {
            Ok((state, None))
        } else {
            let u: Vec<f32> = (0..draws_needed).map(|_| rng.next_f32()).collect();
            Ok((0, Some(Tensor::from_vec(u, draws_needed, device)?)))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_linear_device(
        logits: &Tensor,
        draft_ids: &[i32],
        draft_dists: &[super::DeviceDraftDist<'_>],
        base_history: &[i32],
        params: &SamplingParams,
        stop_tokens: &[i32],
        rng: &mut impl super::TokenRng,
        masks: &[Option<super::PackedMaskSlice<'_>>],
    ) -> Result<(Vec<i32>, usize)> {
        let (rows, vocab) = match logits.dims() {
            [1, n, v] | [n, v] => (*n, *v),
            dims => {
                return Err(crate::error::Error::Msg(format!(
                    "verify_linear_device: expected [1, n, v] or [n, v], got {dims:?}"
                )))
            }
        };
        let k = draft_ids.len();
        if rows != k + 1 {
            return Err(crate::error::Error::Msg(format!(
                "verify_linear_device: expected {} rows, got {rows}",
                k + 1
            )));
        }
        let rows_2d = logits.reshape((rows, vocab))?;
        let dev = rows_2d.device();
        let mut extra_slices: Vec<&[i32]> = Vec::with_capacity(rows);
        for r in 0..rows {
            extra_slices.push(&draft_ids[..r.min(k)]);
        }
        let (masks_t, rmi_t) = prepare_batch_masks(masks, vocab, dev)?;
        let penalties = build_batch_penalties(base_history, &extra_slices, params, vocab, dev)?;
        let (probs_opt, _) = prepare_and_shape_with_state(
            &rows_2d,
            masks_t.as_ref(),
            rmi_t.as_ref(),
            &penalties,
            params,
            0,
            -1.0,
            true,
            false,
        )?;
        let p_probs = probs_opt.ok_or_else(|| {
            crate::error::Error::Msg("verify_linear_device missing target probs".into())
        })?;

        let mut q_modes = vec![0u32; k];
        let mut sparse_rows: Vec<(usize, &[(i32, f32)])> = Vec::new();
        let mut device_logits_rows: Vec<Option<Tensor>> = vec![None; k];
        let mut any_dense_logits = false;
        let mut any_host_dense = false;
        for (i, ddist) in draft_dists.iter().enumerate() {
            match ddist {
                super::DeviceDraftDist::PointMass => q_modes[i] = 0,
                super::DeviceDraftDist::DeviceLogits(t) => {
                    q_modes[i] = 1;
                    device_logits_rows[i] = Some((*t).reshape((1, vocab))?);
                    any_dense_logits = true;
                }
                super::DeviceDraftDist::Sparse(s) if s.len() <= 1 => {
                    if s.first().is_some_and(|&(t, _)| t == draft_ids[i]) {
                        q_modes[i] = 0;
                    } else {
                        q_modes[i] = 2;
                        sparse_rows.push((i, *s));
                    }
                }
                super::DeviceDraftDist::Sparse(s) if s.len() <= 64 => {
                    q_modes[i] = 2;
                    sparse_rows.push((i, *s));
                }
                super::DeviceDraftDist::Sparse(s) | super::DeviceDraftDist::DenseHost(s) => {
                    if s.len() <= 64 {
                        q_modes[i] = 2;
                        sparse_rows.push((i, *s));
                    } else {
                        q_modes[i] = 1;
                        any_host_dense = true;
                    }
                }
            }
        }

        let q_dense_from_logits = if any_dense_logits {
            let zero_row = Tensor::zeros((1, vocab), candle_core::DType::F32, dev)?;
            let stacked_refs: Vec<Tensor> = device_logits_rows
                .into_iter()
                .map(|opt| match opt {
                    Some(t) => t.to_dtype(candle_core::DType::F32),
                    None => Ok(zero_row.clone()),
                })
                .collect::<candle_core::Result<Vec<_>>>()?;
            let refs: Vec<&Tensor> = stacked_refs.iter().collect();
            let q_raw = Tensor::cat(&refs, 0)?;
            let rmi_k = rmi_t.as_ref().map(|r| r.narrow(0, 0, k)).transpose()?;
            let ep_offs_k = penalties
                .extra_pres_offsets
                .as_ref()
                .map(|o| o.narrow(0, 0, k + 1))
                .transpose()?;
            let rep_offs_k = penalties
                .rep_offsets
                .as_ref()
                .map(|o| o.narrow(0, 0, k + 1))
                .transpose()?;
            let q_pen = BatchPenaltyTensors {
                pres_bitset: penalties.pres_bitset.clone(),
                extra_pres_ids: penalties.extra_pres_ids.clone(),
                extra_pres_offsets: ep_offs_k,
                rep_ids: penalties.rep_ids.clone(),
                rep_offsets: rep_offs_k,
            };
            let (q_probs_opt, _) = prepare_and_shape_with_state(
                &q_raw,
                masks_t.as_ref(),
                rmi_k.as_ref(),
                &q_pen,
                params,
                0,
                -1.0,
                true,
                false,
            )?;
            q_probs_opt
        } else {
            None
        };

        let q_dense = if any_host_dense {
            let mut rows_out: Vec<Tensor> = Vec::with_capacity(k);
            for (i, ddist) in draft_dists.iter().enumerate() {
                if q_modes[i] == 1 {
                    match ddist {
                        super::DeviceDraftDist::DeviceLogits(_) => {
                            rows_out.push(
                                q_dense_from_logits
                                    .as_ref()
                                    .ok_or_else(|| {
                                        crate::error::Error::Msg(
                                            "verify_linear_device missing q_dense_from_logits"
                                                .into(),
                                        )
                                    })?
                                    .narrow(0, i, 1)?,
                            );
                        }
                        super::DeviceDraftDist::Sparse(s)
                        | super::DeviceDraftDist::DenseHost(s) => {
                            let mut row_v = vec![0.0f32; vocab];
                            let mut sum = 0.0f32;
                            for &(tok, w) in *s {
                                if let Ok(u) = usize::try_from(tok) {
                                    if u < vocab && w > 0.0 {
                                        row_v[u] += w;
                                        sum += w;
                                    }
                                }
                            }
                            if sum > 0.0 {
                                for v in &mut row_v {
                                    *v /= sum;
                                }
                            }
                            rows_out.push(Tensor::from_vec(row_v, (1, vocab), dev)?);
                        }
                        super::DeviceDraftDist::PointMass => {
                            rows_out.push(Tensor::zeros((1, vocab), candle_core::DType::F32, dev)?);
                        }
                    }
                } else {
                    rows_out.push(Tensor::zeros((1, vocab), candle_core::DType::F32, dev)?);
                }
            }
            let refs: Vec<&Tensor> = rows_out.iter().collect();
            Some(Tensor::cat(&refs, 0)?)
        } else {
            q_dense_from_logits
        };

        let (q_sparse_ids, q_sparse_probs) = if !sparse_rows.is_empty() {
            let max_stride = sparse_rows
                .iter()
                .map(|(_, s)| s.len())
                .max()
                .unwrap_or(1)
                .max(1);
            let mut s_ids = vec![candle_quant_kernels::SPEC_NO_INDEX; k * max_stride];
            let mut s_probs = vec![0.0f32; k * max_stride];
            for (row, items) in sparse_rows {
                for (j, &(tok, w)) in items.iter().enumerate() {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab && w > 0.0 {
                            s_ids[row * max_stride + j] = u as u32;
                            s_probs[row * max_stride + j] = w;
                        }
                    }
                }
            }
            (
                Some(Tensor::from_vec(s_ids, (k, max_stride), dev)?),
                Some(Tensor::from_vec(s_probs, (k, max_stride), dev)?),
            )
        } else {
            (None, None)
        };

        let draft_u32: Vec<u32> = draft_ids.iter().map(|&d| d as u32).collect();
        let draft_t = Tensor::from_vec(draft_u32, k, dev)?;
        let q_mode_t = Tensor::from_vec(q_modes, k, dev)?;
        let stop_t = stop_tokens_tensor(stop_tokens, dev)?;
        let (rng_state, u_buf_t) = reserve_verify_draws(rng, 2 * k + 1, dev)?;

        let out_t = candle_quant_kernels::verify_linear_f32(
            &p_probs,
            &draft_t,
            Some(&q_mode_t),
            q_dense.as_ref(),
            q_sparse_ids.as_ref(),
            q_sparse_probs.as_ref(),
            stop_t.as_ref(),
            rng_state,
            u_buf_t.as_ref(),
        )?;
        let out = super::read_token_ids(&out_t)?;
        let accepted = (out[0] as usize).min(k);
        let clen = (out[1] as usize).min(k + 1);
        let committed: Vec<i32> = out[2..2 + clen].iter().map(|&t| t as i32).collect();
        Ok((committed, accepted))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_tree_device(
        logits: &Tensor,
        tree: &core_llm::DraftTree,
        extra_histories: &[Vec<i32>],
        base_history: &[i32],
        params: &SamplingParams,
        stop_tokens: &[i32],
        rng: &mut impl super::TokenRng,
        masks: &[Option<super::PackedMaskSlice<'_>>],
    ) -> Result<core_llm::TreeWalk> {
        let (rows, vocab) = match logits.dims() {
            [1, n, v] | [n, v] => (*n, *v),
            dims => {
                return Err(crate::error::Error::Msg(format!(
                    "verify_tree_device: expected [1, n, v] or [n, v], got {dims:?}"
                )))
            }
        };
        if rows != tree.rows() || rows > candle_quant_kernels::SPEC_MAX_TREE_ROWS {
            return Err(crate::error::Error::Msg(format!(
                "verify_tree_device: invalid rows {rows} (tree={})",
                tree.rows()
            )));
        }
        let rows_2d = logits.reshape((rows, vocab))?;
        let dev = rows_2d.device();
        let extra_slices: Vec<&[i32]> = extra_histories.iter().map(Vec::as_slice).collect();
        let (masks_t, rmi_t) = prepare_batch_masks(masks, vocab, dev)?;
        let penalties = build_batch_penalties(base_history, &extra_slices, params, vocab, dev)?;
        let (probs_opt, _) = prepare_and_shape_with_state(
            &rows_2d,
            masks_t.as_ref(),
            rmi_t.as_ref(),
            &penalties,
            params,
            0,
            -1.0,
            true,
            false,
        )?;
        let p_probs = probs_opt.ok_or_else(|| {
            crate::error::Error::Msg("verify_tree_device missing target probs".into())
        })?;

        let mut child_counts = Vec::with_capacity(rows);
        let mut child_offsets = Vec::with_capacity(rows);
        let mut children_flat = Vec::new();
        for r in 0..rows {
            child_offsets.push(children_flat.len() as u32);
            let ch = tree.children(r);
            child_counts.push(ch.len() as u32);
            for c in ch {
                children_flat.push(c as u32);
            }
        }
        let mut node_tokens = vec![0u32; rows];
        let mut q_mode = vec![0u32; rows];
        let mut q_dense_idx = vec![candle_quant_kernels::SPEC_NO_INDEX; rows];
        let mut q_sparse_idx = vec![candle_quant_kernels::SPEC_NO_INDEX; rows];
        let mut dense_vecs: Vec<Vec<f32>> = Vec::new();
        let mut sparse_rows: Vec<&[(i32, f32)]> = Vec::new();

        for (i, node) in tree.nodes().iter().enumerate() {
            let r = i + 1;
            node_tokens[r] = node.token as u32;
            match node.dist.as_deref() {
                None => q_mode[r] = 0,
                Some(d) if d.len() <= 1 => {
                    if d.first().is_some_and(|&(t, _)| t == node.token) {
                        q_mode[r] = 0;
                    } else {
                        q_mode[r] = 2;
                        q_sparse_idx[r] = sparse_rows.len() as u32;
                        sparse_rows.push(d);
                    }
                }
                Some(d) if d.len() <= 64 => {
                    q_mode[r] = 2;
                    q_sparse_idx[r] = sparse_rows.len() as u32;
                    sparse_rows.push(d);
                }
                Some(d) => {
                    q_mode[r] = 1;
                    q_dense_idx[r] = dense_vecs.len() as u32;
                    let mut row_v = vec![0.0f32; vocab];
                    let mut sum = 0.0f32;
                    for &(tok, w) in d {
                        if let Ok(u) = usize::try_from(tok) {
                            if u < vocab && w > 0.0 {
                                row_v[u] += w;
                                sum += w;
                            }
                        }
                    }
                    if sum > 0.0 {
                        for x in &mut row_v {
                            *x /= sum;
                        }
                    }
                    dense_vecs.push(row_v);
                }
            }
        }

        let cc_t = Tensor::from_vec(child_counts, rows, dev)?;
        let co_t = Tensor::from_vec(child_offsets, rows, dev)?;
        let cf_t = if children_flat.is_empty() {
            Tensor::from_vec(vec![0u32], 1, dev)?
        } else {
            let n = children_flat.len();
            Tensor::from_vec(children_flat, n, dev)?
        };
        let nt_t = Tensor::from_vec(node_tokens, rows, dev)?;
        let q_mode_t = Tensor::from_vec(q_mode, rows, dev)?;
        let q_dense_idx_t = if dense_vecs.is_empty() {
            None
        } else {
            Some(Tensor::from_vec(q_dense_idx, rows, dev)?)
        };
        let q_dense_t = if dense_vecs.is_empty() {
            None
        } else {
            let n_d = dense_vecs.len();
            let flat: Vec<f32> = dense_vecs.into_iter().flatten().collect();
            Some(Tensor::from_vec(flat, (n_d, vocab), dev)?)
        };
        let (q_sparse_idx_t, q_sparse_ids_t, q_sparse_probs_t) = if !sparse_rows.is_empty() {
            let max_stride = sparse_rows
                .iter()
                .map(|s| s.len())
                .max()
                .unwrap_or(1)
                .max(1);
            let n_s = sparse_rows.len();
            let mut s_ids = vec![candle_quant_kernels::SPEC_NO_INDEX; n_s * max_stride];
            let mut s_probs = vec![0.0f32; n_s * max_stride];
            for (r, items) in sparse_rows.into_iter().enumerate() {
                for (j, &(tok, w)) in items.iter().enumerate() {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab && w > 0.0 {
                            s_ids[r * max_stride + j] = u as u32;
                            s_probs[r * max_stride + j] = w;
                        }
                    }
                }
            }
            (
                Some(Tensor::from_vec(q_sparse_idx, rows, dev)?),
                Some(Tensor::from_vec(s_ids, (n_s, max_stride), dev)?),
                Some(Tensor::from_vec(s_probs, (n_s, max_stride), dev)?),
            )
        } else {
            (None, None, None)
        };
        let stop_t = stop_tokens_tensor(stop_tokens, dev)?;
        let (rng_state, u_buf_t) = reserve_verify_draws(rng, rows, dev)?;

        let out_t = candle_quant_kernels::verify_tree_f32(
            &p_probs,
            &cc_t,
            &co_t,
            &cf_t,
            &nt_t,
            Some(&q_mode_t),
            q_dense_idx_t.as_ref(),
            q_dense_t.as_ref(),
            q_sparse_idx_t.as_ref(),
            q_sparse_ids_t.as_ref(),
            q_sparse_probs_t.as_ref(),
            stop_t.as_ref(),
            rng_state,
            u_buf_t.as_ref(),
        )?;
        let out = super::read_token_ids(&out_t)?;
        let accepted = (out[0] as usize).min(rows.saturating_sub(1));
        let plen = (out[1] as usize).min(rows);
        let clen = (out[2] as usize).min(rows);
        let path: Vec<usize> = out[3..3 + plen].iter().map(|&r| r as usize).collect();
        let committed: Vec<i32> = out[3 + rows..3 + rows + clen]
            .iter()
            .map(|&t| t as i32)
            .collect();
        Ok(core_llm::TreeWalk {
            path,
            committed,
            accepted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn logits(v: &[f32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1, v.len()), &Device::Cpu).unwrap()
    }

    /// SplitMix64's output function on an already-advanced state — what the device kernel computes.
    fn splitmix_output(mut z: u64) -> f32 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn plain(temperature: f32, top_p: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_p,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_context: 64,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        }
    }

    fn kept(weights: &[(usize, f32)]) -> Vec<usize> {
        let mut ids: Vec<usize> = weights.iter().map(|w| w.0).collect();
        ids.sort_unstable();
        ids
    }

    /// ComfyUI's order: temperature, top-k, then min-p relative to the most likely token, then
    /// top-p over what min-p kept.
    #[test]
    fn min_p_filters_relative_to_the_top_token_before_top_p() {
        // Relative probabilities 1, e^-1, e^-3, e^-8.
        let v = [3.0f32, 2.0, 0.0, -5.0];
        assert_eq!(
            min_p_weights(&v, &plain(1.0, 1.0), 0.0),
            nucleus_weights(&v, &plain(1.0, 1.0))
        );
        assert_eq!(kept(&min_p_weights(&v, &plain(1.0, 1.0), 0.1)), vec![0, 1]);
        assert_eq!(
            kept(&min_p_weights(&v, &plain(1.0, 1.0), 0.04)),
            vec![0, 1, 2]
        );
        // Of the three min-p kept, the top token alone holds ~70.5% >= 0.7.
        assert_eq!(kept(&min_p_weights(&v, &plain(1.0, 0.7), 0.04)), vec![0]);
        // Top-k runs first: with k = 1 min-p has nothing left to filter.
        let top1 = SamplingParams {
            top_k: 1,
            ..plain(1.0, 1.0)
        };
        assert_eq!(kept(&min_p_weights(&v, &top1, 0.0001)), vec![0]);
    }

    #[test]
    fn min_p_sampler_is_seeded_greedy_at_zero_and_stays_in_the_kept_set() {
        let row = logits(&[3.0, 2.0, 0.0, -5.0]);
        assert!(MinPSampler::new(plain(1.0, 1.0), 1.5, 0).is_err());
        assert!(MinPSampler::new(plain(1.0, 1.0), -0.1, 0).is_err());
        let mut greedy = MinPSampler::new(plain(0.0, 1.0), 0.05, 1).unwrap();
        assert_eq!(greedy.draw(&row, &[]).unwrap(), 0);
        let draws = |seed| {
            let mut sampler = MinPSampler::new(plain(1.0, 1.0), 0.1, seed).unwrap();
            (0..200)
                .map(|_| sampler.draw(&row, &[]).unwrap())
                .collect::<Vec<_>>()
        };
        let first = draws(7);
        assert_eq!(first, draws(7), "one seed, one stream");
        assert!(first.iter().all(|&t| t == 0 || t == 1));
        assert!(first.contains(&1), "the second token survives min-p 0.1");
    }

    /// sc-27398: the contract mapping is the exact inverse of `to_core` for a prompt-free lane.
    #[test]
    fn contract_sampling_round_trips() {
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.1,
            repetition_context: 64,
            presence_penalty: 1.5,
            presence_penalty_generated_only: true,
            presence_penalty_prompt_len: 0,
        };
        assert_eq!(SamplingParams::from(&params.to_core()), params);
        assert_eq!(
            SamplingParams::from(&params.for_prompt(9).to_core()).presence_penalty_prompt_len,
            0
        );
    }

    #[test]
    fn reserved_counter_draws_are_the_next_f32_stream() {
        let mut reserved = SplitMix64::new(77);
        let mut stepped = SplitMix64::new(77);
        let base = reserved.reserve_counter_draws(5).unwrap();
        for i in 0..5u64 {
            let device_side =
                splitmix_output(base.wrapping_add((i + 1).wrapping_mul(SplitMix64::INCREMENT)));
            assert_eq!(device_side, stepped.next_f32(), "draw {i}");
        }
        assert_eq!(
            reserved.state(),
            stepped.state(),
            "advanced past the reservation"
        );
        assert_eq!(reserved.next_f32(), stepped.next_f32());
    }

    #[test]
    fn plain_greedy_is_one_device_draw_and_one_sync() {
        let span_syncs = crate::primitives::host_sync_count();
        let before = crate::primitives::sampler_counters();
        let mut rng = SplitMix64::new(0);
        let l = logits(&[0.1, 5.0, 0.2]);
        assert_eq!(
            sample(&l, &[], &SamplingParams::default(), &mut rng, None).unwrap(),
            1
        );
        let after = crate::primitives::sampler_counters();
        assert_eq!(crate::primitives::host_sync_count() - span_syncs, 1);
        assert_eq!(after.device_draws - before.device_draws, 1);
        assert_eq!(after.logits_to_host, before.logits_to_host);
        assert_eq!(rng.state(), 0, "greedy consumes no randomness");
    }

    #[test]
    fn sample_device_greedy_is_the_row_argmax_without_randomness() {
        let rows =
            Tensor::from_vec(vec![0.0f32, 3.0, 1.0, 9.0, 2.0, 2.0], (2, 3), &Device::Cpu).unwrap();
        let mut rng = SplitMix64::new(4);
        let ids = sample_device(&rows, &SamplingParams::default(), &mut rng).unwrap();
        assert_eq!(ids.to_vec1::<u32>().unwrap(), vec![1, 0]);
        assert_eq!(rng.state(), 4);
    }

    #[test]
    fn reference_override_is_scoped_and_labelled() {
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            ..Default::default()
        };
        let path = with_reference_sampler(|| sampler_path(&Device::Cpu, 8, &params, false));
        assert_eq!(path, SamplerPath::Host(HostSampleReason::Reference));
        assert_eq!(
            sampler_path(&Device::Cpu, 8, &params, false),
            SamplerPath::Host(HostSampleReason::DeviceUnavailable),
            "restored after the scope"
        );
        let greedy = with_reference_sampler(|| {
            sampler_path(&Device::Cpu, 8, &SamplingParams::default(), false)
        });
        assert_eq!(greedy, SamplerPath::Device, "greedy is unaffected");
    }

    #[test]
    fn degenerate_temperatures_route_to_the_host_with_a_named_reason() {
        let degenerate = [1e-39_f32, f32::INFINITY, f32::NAN];
        for temperature in degenerate {
            let params = SamplingParams {
                temperature,
                top_p: 0.9,
                ..Default::default()
            };
            assert_eq!(
                sampler_path(&Device::Cpu, 8, &params, false),
                SamplerPath::Host(HostSampleReason::DegenerateTemperature),
                "T = {temperature:e}"
            );
        }
        for temperature in [0.7_f32, 1e-30, 1e30] {
            assert!(!degenerate_temperature(temperature), "T = {temperature:e}");
        }
        // A subnormal temperature is the T -> 0 limit: the argmax, on both host entry points,
        // reported as the degenerate-temperature host path, one draw consumed per token.
        let tiny = SamplingParams {
            temperature: 1e-39,
            ..Default::default()
        };
        let l = logits(&[0.1, 5.0, 0.2, -1.0]);
        let mut rng = SplitMix64::new(9);
        assert_eq!(sample(&l, &[], &tiny, &mut rng, None).unwrap(), 1);
        assert_eq!(
            crate::primitives::last_host_reason(),
            Some(HostSampleReason::DegenerateTemperature)
        );
        assert_eq!(rng.state(), 9u64.wrapping_add(SplitMix64::INCREMENT));
        let ids = sample_device(&l, &tiny, &mut rng).unwrap();
        assert_eq!(ids.to_vec1::<u32>().unwrap(), vec![1]);
        assert_eq!(
            crate::primitives::last_host_reason(),
            Some(HostSampleReason::DegenerateTemperature)
        );
        // T = +inf: the uniform limit over the finite logits (never a NaN-driven pick).
        let huge = SamplingParams {
            temperature: f32::INFINITY,
            ..Default::default()
        };
        for _ in 0..50 {
            let id = sample(&l, &[], &huge, &mut rng, None).unwrap();
            assert!((0..4).contains(&id), "{id}");
        }
    }

    #[test]
    fn degenerate_rows_consume_one_draw_on_every_host_path() {
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.9,
            ..Default::default()
        };
        let rows: [&[f32]; 3] = [
            &[0.0, 3.0, f32::NAN, 1.0],
            &[0.0, f32::INFINITY, 1.0, 2.0],
            &[f32::NEG_INFINITY; 4],
        ];
        for row in rows {
            let l = logits(row);
            let mut host = SplitMix64::new(21);
            let mut portable = SplitMix64::new(21);
            let a = sample_host(&l, &[], &params, &mut host, None).unwrap();
            let b = sample_device(&l, &params, &mut portable).unwrap();
            assert_eq!(a, argmax_host(row), "{row:?}");
            assert_eq!(b.to_vec1::<u32>().unwrap(), vec![a as u32], "{row:?}");
            let one_draw = 21u64.wrapping_add(SplitMix64::INCREMENT);
            assert_eq!(host.state(), one_draw, "sample_host drew once: {row:?}");
            assert_eq!(
                portable.state(),
                one_draw,
                "sample_device drew once: {row:?}"
            );
            // The speculative engine's host-row sampler takes the same argmax fallback and
            // consumes the same one draw, so the host samplers stay draw-aligned.
            let mut row_host = SplitMix64::new(21);
            let c = sample_row_host(row.to_vec(), &[], &params, &mut row_host, None);
            assert_eq!(c, argmax_host(row), "sample_row_host: {row:?}");
            assert_eq!(
                row_host.state(),
                one_draw,
                "sample_row_host drew once: {row:?}"
            );
        }
    }

    /// The AC2 counters only see transfers made through `read_token_id` / `read_token_ids` /
    /// `read_logits_rows`, so this module must not read a tensor to the host any other way.
    #[test]
    fn host_reads_go_through_the_counted_helpers() {
        const HELPERS: [&str; 3] = ["read_token_id", "read_token_ids", "read_logits_rows"];
        const RAW_READS: [&str; 5] = [".to_vec0", ".to_vec1", ".to_vec2", ".to_vec3", ".to_scalar"];
        let source = include_str!("sampler.rs");
        let tests_at = source
            .find("#[cfg(test)]\nmod tests {")
            .or_else(|| source.find("#[cfg(test)]\r\nmod tests {"))
            .expect("the tests module marker");
        let code = &source[..tests_at];
        let mut current_fn = String::new();
        let mut raw = Vec::new();
        for (n, line) in code.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if let Some(at) = trimmed.find("fn ") {
                let head = &trimmed[..at];
                if head.is_empty() || head.ends_with("pub ") || head.ends_with(") ") {
                    current_fn = trimmed[at + 3..]
                        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                        .next()
                        .unwrap_or_default()
                        .to_string();
                }
            }
            if RAW_READS.iter().any(|r| line.contains(r)) && !HELPERS.contains(&current_fn.as_str())
            {
                raw.push(format!(
                    "line {}: in fn {current_fn}: {}",
                    n + 1,
                    line.trim()
                ));
            }
        }
        assert!(
            raw.is_empty(),
            "raw host reads bypass the counters:\n{}",
            raw.join("\n")
        );
        let body = |name: &str| {
            let start = code.find(&format!("fn {name}(")).expect(name);
            let rest = &code[start..];
            let end = rest.find("\n}").expect("fn end");
            &rest[..end]
        };
        assert!(body("read_token_id").contains("note_host_sync();"));
        assert!(body("read_token_ids").contains("note_host_sync();"));
        let rows = body("read_logits_rows");
        assert!(rows.contains("note_host_sync();"));
        assert!(rows.contains("note_logits_to_host();"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_failed_kernel_routes_to_the_host_as_device_unavailable() {
        let gpu = crate::device::new_cuda_for_test().expect("the cuda lane runs on a CUDA device");
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            ..Default::default()
        };
        assert_eq!(sampler_path(&gpu, 64, &params, false), SamplerPath::Device);
        // A source nvrtc cannot compile: the seam caches the failure and serves it again.
        const BROKEN: candle_quant_kernels::KernelSource = candle_quant_kernels::KernelSource {
            name: "candle_llm_sampler_test_broken",
            src: "this is not CUDA",
            cc_floor: (7, 0),
        };
        let cuda_dev = gpu.as_cuda_device().unwrap();
        let first = BROKEN.compiled(cuda_dev).unwrap_err();
        assert_eq!(first.label(), "nvrtc");
        assert_eq!(
            BROKEN.compiled(cuda_dev).unwrap_err(),
            first,
            "failure is cached"
        );
        cuda::SOURCE_OVERRIDE.with(|c| c.set(Some(BROKEN)));
        let path = sampler_path(&gpu, 64, &params, false);
        let before = crate::primitives::sampler_counters();
        let l = Tensor::from_vec(vec![0.5f32; 64], (1, 64), &gpu).unwrap();
        let mut rng = SplitMix64::new(3);
        let drawn = sample(&l, &[], &params, &mut rng, None);
        let batched = sample_device(&l, &params, &mut rng);
        cuda::SOURCE_OVERRIDE.with(|c| c.set(None));
        assert_eq!(path, SamplerPath::Host(HostSampleReason::DeviceUnavailable));
        assert!((0..64).contains(&drawn.unwrap()), "the host path answered");
        assert_eq!(batched.unwrap().dims(), &[1]);
        let after = crate::primitives::sampler_counters();
        assert_eq!(after.device_draws, before.device_draws);
        assert_eq!(after.host_draws - before.host_draws, 2);
        assert_eq!(after.logits_to_host - before.logits_to_host, 2);
        assert_eq!(
            crate::primitives::last_host_reason(),
            Some(HostSampleReason::DeviceUnavailable)
        );
    }

    #[test]
    fn splitmix64_matches_known_sequence() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220A8397B1DCDAF);
        assert_eq!(rng.next_u64(), 0x6E789E6AA1B965F4);
    }

    #[test]
    fn next_f32_is_in_unit_interval() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..1000 {
            let x = rng.next_f32();
            assert!((0.0..1.0).contains(&x), "{x}");
        }
    }

    /// The selective fast path of `nucleus_select` keeps exactly the set (and order) the full heap
    /// pops: sharp and flat rows, exact ties at the boundary, top-p near 0 and 1, zero weights.
    #[test]
    fn nucleus_fast_path_matches_the_heap() {
        fn heap(weights: &[(usize, f32)], top_p: f32) -> Vec<(usize, f32)> {
            let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
            let threshold = f64::from(top_p.max(0.0)) * total;
            let mut heap: BinaryHeap<ByWeight> =
                weights.iter().map(|&(i, w)| ByWeight(i, w)).collect();
            let (mut kept, mut cum) = (Vec::new(), 0.0f64);
            while let Some(ByWeight(i, w)) = heap.pop() {
                kept.push((i, w));
                cum += f64::from(w);
                if cum >= threshold {
                    break;
                }
            }
            kept
        }
        let mut rng = SplitMix64::new(11);
        for case in 0..400 {
            let n = 1 + (rng.next_u64() % 5000) as usize;
            let spread = [0.5f32, 4.0, 20.0, 60.0][case % 4];
            let row: Vec<f32> = (0..n)
                .map(|_| {
                    // Coarse grid so exact ties are common.
                    let x = rng.next_f32();
                    (x * spread * 8.0).round() / 8.0
                })
                .collect();
            let params = SamplingParams {
                temperature: [0.2f32, 0.4, 1.0][case % 3],
                ..SamplingParams::default()
            };
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &x)| (i, ((x - max) / params.temperature).exp()))
                .collect();
            for top_p in [0.0f32, 0.1, 0.5, 0.9, 0.95, 0.999, 1.0] {
                let fast = nucleus_select(&weights, top_p);
                let reference = heap(&weights, top_p);
                assert_eq!(
                    fast.iter().map(|x| x.0).collect::<Vec<_>>(),
                    reference.iter().map(|x| x.0).collect::<Vec<_>>(),
                    "case {case} n {n} top_p {top_p}"
                );
            }
        }
    }

    #[test]
    fn greedy_picks_argmax() {
        let mut rng = SplitMix64::new(0);
        let l = logits(&[0.1, 5.0, 0.2, -1.0]);
        let t = sample(&l, &[], &SamplingParams::default(), &mut rng, None).unwrap();
        assert_eq!(t, 1);
    }

    #[test]
    fn argmax_device_matches_host() {
        let l = logits(&[0.1, 5.0, 0.2, 9.9, 3.0]);
        assert_eq!(argmax_device(&l).unwrap(), 3);
        assert_eq!(argmax_host(&[0.1, 5.0, 0.2, 9.9, 3.0]), 3);
    }

    #[test]
    fn host_row_entry_points_match_the_tensor_ones_with_one_transfer() {
        let rows = Tensor::from_vec(
            vec![0.1f32, 5.0, 0.2, 9.9, 3.0, 2.0, 1.0, 4.0, 0.5, 4.0],
            (1, 2, 5),
            &Device::Cpu,
        )
        .unwrap();
        let before = crate::primitives::host_sync_count();
        let host = logits_rows_host(&rows).unwrap();
        assert_eq!(crate::primitives::host_sync_count() - before, 1);
        assert_eq!(host.len(), 2);
        assert_eq!(host[0], vec![0.1, 5.0, 0.2, 9.9, 3.0]);
        let before = crate::primitives::host_sync_count();
        // The CPU's argmax keeps the first maximum: ties -> lowest index (not guaranteed on CUDA).
        assert_eq!(argmax_rows_device(&rows).unwrap(), vec![3, 2]);
        assert_eq!(crate::primitives::host_sync_count() - before, 1);
        let before = crate::primitives::host_sync_count();
        let kept = argmax_rows_tensor(&rows).unwrap();
        assert_eq!(crate::primitives::host_sync_count() - before, 0);
        assert_eq!(kept.to_vec1::<u32>().unwrap(), vec![3, 2]);

        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 3,
            repetition_penalty: 1.3,
            repetition_context: 4,
            presence_penalty: 0.2,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        };
        let row = logits(&[1.0, 2.0, 3.0, 0.5, -1.0, 4.0]);
        let history = [1, 5, 5];
        let mask = [true, true, true, true, false, true];
        let mut a = SplitMix64::new(9);
        let mut b = SplitMix64::new(9);
        for _ in 0..16 {
            let via_tensor = sample(&row, &history, &params, &mut a, Some(&mask)).unwrap();
            let host_row = logits_rows_host(&row).unwrap().remove(0);
            let via_host = sample_row_host(host_row, &history, &params, &mut b, Some(&mask));
            assert_eq!(via_tensor, via_host);
        }
        assert_eq!(
            shaped_candidates(&row, &history, &params, Some(&mask)).unwrap(),
            acceptance_target_host(
                logits_rows_host(&row).unwrap().remove(0),
                &history,
                &params,
                Some(&mask)
            )
        );
        // A row nothing survives the shaping of (a `+inf` maximum at id 3): every path commits the
        // row's argmax, and the acceptance target is the point mass on it — never id 0, and never
        // an empty set a caller must invent a token for (sc-24140).
        let degenerate = logits(&[1.0, 2.0, 0.5, f32::INFINITY, -1.0, 0.0]);
        let target = acceptance_target_host(
            logits_rows_host(&degenerate).unwrap().remove(0),
            &[],
            &params,
            None,
        );
        assert_eq!(target, vec![(3, 1.0)]);
        let mut rng = SplitMix64::new(4);
        assert_eq!(
            sample(&degenerate, &[], &params, &mut rng, None).unwrap(),
            3
        );
        let host_row = logits_rows_host(&degenerate).unwrap().remove(0);
        assert_eq!(
            sample_row_host(host_row, &[], &params, &mut SplitMix64::new(4), None),
            3
        );
        assert_eq!(
            host_row_reason(&params, false),
            HostSampleReason::Penalty,
            "a penalized row is shaped on the host for its penalty"
        );
        assert_eq!(host_row_reason(&params, true), HostSampleReason::Constraint);
        assert_eq!(
            host_row_reason(&SamplingParams::default(), false),
            HostSampleReason::SpeculativeDistribution
        );
        // Greedy on host with a penalty is the penalized argmax, like the tensor path.
        let greedy = SamplingParams {
            repetition_penalty: 5.0,
            repetition_context: 8,
            ..Default::default()
        };
        let l = logits(&[2.0, 1.5, 0.5]);
        assert_eq!(
            sample_row_host(
                logits_rows_host(&l).unwrap().remove(0),
                &[0, 0, 0],
                &greedy,
                &mut SplitMix64::new(0),
                None
            ),
            1
        );
        let bad = Tensor::zeros((2, 2, 2), DType::F32, &Device::Cpu).unwrap();
        assert!(logits_rows_host(&bad).is_err());
    }

    #[test]
    fn argmax_ties_break_to_lowest_index() {
        assert_eq!(argmax_host(&[1.0, 5.0, 5.0, 2.0]), 1);
    }

    #[test]
    fn sampling_is_deterministic_for_fixed_seed() {
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            ..Default::default()
        };
        let l = logits(&[1.0, 2.0, 3.0, 0.5, -1.0, 4.0]);
        let mut a = SplitMix64::new(123);
        let mut b = SplitMix64::new(123);
        let ta: Vec<i32> = (0..20)
            .map(|_| sample(&l, &[], &params, &mut a, None).unwrap())
            .collect();
        let tb: Vec<i32> = (0..20)
            .map(|_| sample(&l, &[], &params, &mut b, None).unwrap())
            .collect();
        assert_eq!(ta, tb);
    }

    #[test]
    fn different_seeds_can_diverge() {
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            ..Default::default()
        };
        let l = logits(&[1.0, 1.1, 0.9, 1.05, 0.95, 1.2]);
        let mut a = SplitMix64::new(1);
        let mut b = SplitMix64::new(0x9E37_79B9);
        let ta: Vec<i32> = (0..40)
            .map(|_| sample(&l, &[], &params, &mut a, None).unwrap())
            .collect();
        let tb: Vec<i32> = (0..40)
            .map(|_| sample(&l, &[], &params, &mut b, None).unwrap())
            .collect();
        assert_ne!(ta, tb);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 1,
            ..Default::default()
        };
        let l = logits(&[0.0, 1.0, 5.0, 2.0]);
        let mut rng = SplitMix64::new(3);
        for _ in 0..30 {
            assert_eq!(sample(&l, &[], &params, &mut rng, None).unwrap(), 2);
        }
    }

    #[test]
    fn constraint_mask_forces_allowed_token() {
        // argmax is index 2, but the mask only allows index 0.
        let params = SamplingParams::default();
        let l = logits(&[0.1, 0.2, 9.0, 0.3]);
        let mask = [true, false, false, false];
        let mut rng = SplitMix64::new(0);
        assert_eq!(sample(&l, &[], &params, &mut rng, Some(&mask)).unwrap(), 0);
    }

    #[test]
    fn repetition_penalty_suppresses_recent_token() {
        // Token 0 has the top logit but is heavily penalised by recent history -> token 1 wins.
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 5.0,
            repetition_context: 8,
            ..Default::default()
        };
        let l = logits(&[2.0, 1.5, 0.5]);
        let history = [0, 0, 0];
        let mut rng = SplitMix64::new(0);
        let t = sample(&l, &history, &params, &mut rng, Some(&[true, true, true])).unwrap();
        assert_eq!(t, 1);
    }

    #[test]
    fn repetition_penalty_is_applied_once_per_distinct_id() {
        // Hugging Face `RepetitionPenaltyLogitsProcessor` gathers each id's logit and scatters the
        // transformed value back: an id repeated in the window is penalised once, not per count.
        let params = SamplingParams {
            repetition_penalty: 2.0,
            repetition_context: 8,
            ..Default::default()
        };
        let mut row = vec![4.0, -2.0, 3.0];
        penalize_host(&mut row, &[0, 0, 0, 1, 1], &params, None);
        assert_eq!(row, vec![2.0, -4.0, 3.0]);
        let l = logits(&[4.0, -2.0, 3.0]);
        let adjusted = penalized_logits(&l, &[1, 0, 1, 0, 0], &params, None).unwrap();
        assert_eq!(adjusted, vec![2.0, -4.0, 3.0]);
    }

    #[test]
    fn presence_penalty_is_additive_once_per_seen_token() {
        let params = SamplingParams {
            presence_penalty: 0.75,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..Default::default()
        };
        let l = logits(&[2.0, 1.5, 0.5]);
        let adjusted = penalized_logits(&l, &[0, 0, 0, 2, -1, 99], &params, None).unwrap();
        assert_eq!(adjusted, vec![1.25, 1.5, -0.25]);

        // Token 0 began as the argmax. A single presence subtraction makes token 1 win even
        // though token 0 appears three times; its count does not multiply the penalty.
        let mut rng = SplitMix64::new(0);
        assert_eq!(sample(&l, &[0, 0, 0], &params, &mut rng, None).unwrap(), 1);
    }

    #[test]
    fn generated_only_presence_excludes_prompt_but_not_emitted_repeats() {
        let mut params = SamplingParams {
            presence_penalty: 1.5,
            presence_penalty_generated_only: true,
            presence_penalty_prompt_len: 3,
            ..Default::default()
        };
        let shape = |history: &[i32], params: &SamplingParams| {
            let mut row = vec![4.0, 3.0, 2.0];
            penalize_host(&mut row, history, params, None);
            row
        };
        assert_eq!(shape(&[0, 0, 1], &params), vec![4.0, 3.0, 2.0]);
        assert_eq!(shape(&[0, 0, 1, 0, 0, 2], &params), vec![2.5, 3.0, 0.5]);
        params.repetition_penalty = 2.0;
        params.repetition_context = 8;
        assert_eq!(
            shape(&[0, 0, 1], &params),
            vec![2.0, 1.5, 2.0],
            "repetition still includes prompt"
        );
        params.repetition_penalty = 1.0;
        params.presence_penalty_generated_only = false;
        assert_eq!(
            shape(&[0, 0, 1], &params),
            vec![2.5, 1.5, 2.0],
            "legacy policy ignores boundary"
        );
        params.presence_penalty_generated_only = true;
        let lane = params.for_prompt(1);
        assert_eq!(
            shape(&[0, 1], &lane),
            vec![4.0, 1.5, 2.0],
            "each batch lane resets its own boundary"
        );
        assert_eq!(
            params.presence_penalty_prompt_len, 3,
            "lane construction does not mutate shared knobs"
        );
        assert!(!SamplingParams::default().presence_penalty_generated_only);
    }

    #[test]
    fn presence_and_repetition_use_backend_parity_order() {
        let params = SamplingParams {
            repetition_penalty: 2.0,
            repetition_context: 8,
            presence_penalty: 0.5,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..Default::default()
        };
        let l = logits(&[4.0, -2.0]);
        let adjusted = penalized_logits(&l, &[0, 1], &params, None).unwrap();
        // CTRL transform first: [4 / 2, -2 * 2], then additive presence: [-.5, -.5].
        assert_eq!(adjusted, vec![1.5, -4.5]);
    }

    #[test]
    fn sample_with_processed_logprob_matches_reference_across_filters_penalties_and_masks() {
        let raw = vec![1.4f32, -0.8, 2.9, 0.2, 2.1, -1.5, 0.7, 2.5, -0.3, 1.1];
        let l = logits(&raw);
        let history = vec![2i32, 7, 2, 0];

        // Greedy: deterministic argmax and exact 0.0 logprob without consuming RNG.
        let greedy = SamplingParams::default();
        let mut rng = SplitMix64::new(0x5a5a);
        let before = rng.state();
        let (tok, lp) = sample_with_processed_logprob(&l, &[], &greedy, &mut rng, None).unwrap();
        assert_eq!(tok, 2);
        assert_eq!(lp, 0.0);
        assert_eq!(rng.state(), before);

        let configs = vec![
            (
                "temperature_only",
                SamplingParams {
                    temperature: 0.85,
                    top_p: 1.0,
                    top_k: 0,
                    ..Default::default()
                },
                None,
            ),
            (
                "top_k_top_p",
                SamplingParams {
                    temperature: 0.7,
                    top_p: 0.85,
                    top_k: 5,
                    ..Default::default()
                },
                None,
            ),
            (
                "penalized_filtered",
                SamplingParams {
                    temperature: 0.75,
                    top_p: 0.9,
                    top_k: 6,
                    presence_penalty: 0.5,
                    presence_penalty_generated_only: true,
                    presence_penalty_prompt_len: 2,
                    repetition_penalty: 1.25,
                    repetition_context: 4,
                },
                None,
            ),
            (
                "constrained_penalized_filtered",
                SamplingParams {
                    temperature: 0.65,
                    top_p: 0.9,
                    top_k: 4,
                    presence_penalty: 0.4,
                    presence_penalty_generated_only: false,
                    presence_penalty_prompt_len: 0,
                    repetition_penalty: 1.2,
                    repetition_context: 4,
                },
                Some(vec![
                    true, false, true, true, false, true, true, false, true, false,
                ]),
            ),
        ];

        for (label, params, allowed) in configs {
            let mut rng = SplitMix64::new(0x7298_0001);
            for draw in 0..16 {
                let (tok, lp) = sample_with_processed_logprob(
                    &l,
                    &history,
                    &params,
                    &mut rng,
                    allowed.as_deref(),
                )
                .unwrap();
                let ref_lp = core_llm::processed_token_logprob_f64(
                    &raw,
                    tok as u32,
                    &history,
                    &params.to_core(),
                    params.presence_penalty_prompt_len,
                    allowed.as_deref(),
                )
                .unwrap();
                assert!(
                    lp.is_finite() && lp <= 0.0,
                    "{label} draw {draw}: invalid logprob {lp}"
                );
                assert!(
                    (f64::from(lp) - ref_lp).abs() < 1e-5,
                    "{label} draw {draw}: tok={tok} lp={lp} ref={ref_lp}"
                );
                if let Some(mask) = &allowed {
                    assert!(mask[tok as usize], "{label}: sampled forbidden token {tok}");
                }
            }
        }

        // Empty constraint mask is strictly refused.
        let mut rng = SplitMix64::new(1);
        assert!(sample_with_processed_logprob(
            &l,
            &history,
            &SamplingParams {
                temperature: 0.7,
                ..Default::default()
            },
            &mut rng,
            Some(&[false; 10]),
        )
        .is_err());
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
#[path = "sampler_proof_rows.rs"]
pub(crate) mod proof_rows;
