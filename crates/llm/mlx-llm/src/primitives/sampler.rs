//! Token sampling.
//!
//! This is the union of the three hand-rolled mlx-gen samplers (prompt-refine: temperature + top-p;
//! JoyCaption: + repetition penalty; sensenova: + top-k + on-device greedy argmax), unified so each
//! reference reduces to a special case:
//!
//! * prompt-refine parity: `top_k = 0`, `repetition_penalty = 1.0` → temperature + top-p.
//! * JoyCaption parity: `top_k = 0`, `repetition_penalty = 1.05` → penalty + temperature + top-p.
//! * sensenova parity: `repetition_penalty = 1.0`, `top_k > 0` → temperature + top-k + top-p.
//!
//! The math matches the references (except the nucleus mass, accumulated in f64 — see
//! `nucleus_select`): a stabilised, **unnormalised** `exp((logit - max)/T)` weight per token
//! (equivalent to softmax for nucleus selection and for the inverse-CDF draw, since both scale by
//! the total), heap-based nucleus selection (verified against a full sort), and a categorical
//! inverse-CDF draw from the pluggable [`TokenRng`]. Greedy (`temperature <= 0`) with
//! no penalty and no constraint takes the on-device argmax fast path (a single-element host
//! transfer) like sensenova's `decode_argmax`; otherwise [`sample`] pulls the logits to host f32.
//! [`sample`] is the **host reference** and stays so: the mlx-gen stacks' seeded parity rides it.
//!
//! **The shared decode sampler** (epic sc-24432, story sc-24439) is [`sample_with_path`]: every MLX
//! decode loop (the speculative engine, the plain / prefix-cached loop, the batch and continuous
//! lanes) draws through it. It routes each draw by [`sampler_path`] — the backend-neutral
//! [`core_llm::Sampling::sampler_path`] policy plus the degenerate-temperature guard Candle applies:
//!
//! * **device** — plain greedy (the on-device argmax) and temperature / top-k / top-p
//!   ([`sample_device`]): the draw is a lazy one-element array ([`SampledToken::Device`]); only the
//!   chosen id ever crosses to the host, and only when a caller resolves it. The device rule is
//!   Candle's: the same weights, top-k and top-p as weight thresholds, and an **index-order**
//!   inverse-CDF draw from one host uniform of the seeded [`TokenRng`] — the host reference's
//!   distribution, not its per-seed draws (the reference walks the nucleus in heap order), so
//!   seeded non-greedy output differs from the pre-sc-24439 host sampler.
//! * **host** — a constraint mask or a repetition / presence penalty (both read host state: the
//!   grammar and the history window) and a temperature whose reciprocal is not a finite, non-zero
//!   scale copy the row to the host, and the path says why. The host path shapes the row as
//!   [`sample`] does but draws by the device rule (index order, one uniform), so a seed lands on
//!   the same token either way; only the [`sample`] reference keeps the heap-order walk.
//!
//! Every device-to-host read the sampling seam makes is counted per thread ([`host_transfers`]), so
//! "one token id per step" is asserted, not assumed.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_layers::KernelLaunch;
use mlx_rs::fast::MetalKernel;
use mlx_rs::ops::indexing::{argmax, argmax_axis, IndexOp};
use mlx_rs::ops::{
    concatenate_axis, cumsum, exp, maximum, minimum, sort, sort_axis, sum, sum_axis,
};
use mlx_rs::{Array, Dtype, Stream};

use core_llm::speculative::tree::{walk_tree, TreeStep};
use core_llm::speculative::{accept_token, greedy_commit, sample_weighted};
use core_llm::{DraftTree, HostSampleReason, SamplerPath, TreeWalk};

use crate::error::{Error, Result};
use crate::primitives::nn::{contiguous, input_ids};
use crate::primitives::stream_is_gpu;

// ---------------------------------------------------------------------------------------------
// Host-transfer accounting.
// ---------------------------------------------------------------------------------------------

/// Device-to-host reads the sampling seam made on the current thread: how many reads, and how many
/// elements they carried. A device draw read back costs one read of one element; a host draw
/// copies the whole logits row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostTransfers {
    /// Reads (host synchronizations on a sampled value or a logits row).
    pub reads: u64,
    /// Elements those reads carried.
    pub elements: u64,
}

impl HostTransfers {
    /// The reads made since `earlier` (a previous [`host_transfers`] snapshot on this thread).
    pub fn since(self, earlier: HostTransfers) -> HostTransfers {
        HostTransfers {
            reads: self.reads - earlier.reads,
            elements: self.elements - earlier.elements,
        }
    }
}

thread_local! {
    static HOST_TRANSFERS: Cell<HostTransfers> = const {
        Cell::new(HostTransfers { reads: 0, elements: 0 })
    };
}

/// This thread's running [`HostTransfers`] total. Take a snapshot before and after a run and
/// subtract ([`HostTransfers::since`]).
pub fn host_transfers() -> HostTransfers {
    HOST_TRANSFERS.with(Cell::get)
}

/// `a` read back to the host as `f32` in its stored order, counted like every other decode host
/// read ([`host_transfers`]) — the campaign observer's product logits (epic sc-20669), the one read
/// outside the sampling seam.
pub(crate) fn counted_host_f32(a: &Array) -> Result<Vec<f32>> {
    let values = a.as_dtype(Dtype::Float32)?.as_slice::<f32>().to_vec();
    note_host_read(values.len());
    Ok(values)
}

pub(crate) fn note_host_read(elements: usize) {
    HOST_TRANSFERS.with(|t| {
        let mut v = t.get();
        v.reads += 1;
        v.elements += elements as u64;
        t.set(v);
    });
}

// ---------------------------------------------------------------------------------------------
// A drawn token.
// ---------------------------------------------------------------------------------------------

/// One drawn token: already on the host, or still device-resident — a single-element integer
/// array the next forward can consume before it is ever read back. A decode loop resolves a device
/// token to the host only where it must (the stop-token check, the history / penalty window, the
/// constraint, the emitted event) and feeds the next step's forward from the array itself, so a
/// pipelined loop can enqueue step `t + 1` before step `t`'s id is read.
#[derive(Clone, Debug)]
pub enum SampledToken {
    /// The id, on the host.
    Host(i32),
    /// A one-element integer array holding the id, on the device (int32 for the shared sampler's
    /// draws, so reading it back queues no op).
    Device(Array),
}

impl SampledToken {
    /// The id on the host. A device token is evaluated and read back — one counted
    /// [`host_transfers`] read of one element.
    pub fn resolve(&self) -> Result<i32> {
        match self {
            SampledToken::Host(id) => Ok(*id),
            SampledToken::Device(id) => {
                // Read the drawn array itself: a cast or reshape here would be a new op queued on
                // the stream *behind* any step already enqueued after this draw, and the read
                // would wait for that whole step — undoing the pipelining.
                let value = if id.dtype() == Dtype::Int32 {
                    id.item::<i32>()
                } else {
                    id.as_dtype(Dtype::Int32)?.item::<i32>()
                };
                note_host_read(1);
                Ok(value)
            }
        }
    }

    /// The `[1, 1]` int32 input ids of the forward that consumes this token — built from the
    /// device array without reading it back.
    pub fn input(&self) -> Result<Array> {
        match self {
            SampledToken::Host(id) => Ok(input_ids(&[*id])),
            SampledToken::Device(id) => Ok(id.as_dtype(Dtype::Int32)?.reshape(&[1, 1])?),
        }
    }

    /// Whether the id is still on the device.
    pub fn is_device(&self) -> bool {
        matches!(self, SampledToken::Device(_))
    }
}

/// A pluggable random source for the categorical draw. Greedy decoding never touches it, so an
/// unused RNG produces bit-identical (deterministic) output.
pub trait TokenRng {
    /// The next sample in `[0, 1)`.
    fn next_f32(&mut self) -> f32;
}

/// SplitMix64 — the deterministic, seedable PRNG the mlx-gen stacks use. Reproduced verbatim
/// (same constants, same `next_f32` 24-bit mantissa) so seeded runs match the reference engines.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// The golden-ratio increment.
    pub const INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Seed the generator.
    pub fn new(seed: u64) -> Self {
        Self(seed)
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
    /// Additive once-per-seen-token presence penalty over the full prompt + generated history.
    pub presence_penalty: f32,
    /// Penalize only generated tokens (vLLM semantics), not prompt ids.
    pub presence_penalty_generated_only: bool,
    /// Request-local prompt boundary, reset by the decode engine after prefill.
    pub presence_penalty_prompt_len: usize,
    /// CTRL/HF repetition penalty. `1.0` disables it. Applied **once per distinct id** in the
    /// window (Hugging Face `RepetitionPenaltyLogitsProcessor` gathers and scatters, so a repeated
    /// id is divided / multiplied once, never compounded by its count).
    pub repetition_penalty: f32,
    /// How many recent history tokens the repetition penalty looks back over.
    pub repetition_context: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            repetition_penalty: 1.0,
            repetition_context: 0,
        }
    }
}

impl SamplingParams {
    /// Exact backend-neutral controls consumed by this sampler.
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

    /// Reset the generated-only presence boundary for an independently admitted batch lane.
    pub fn for_prompt(mut self, prompt_len: usize) -> Self {
        self.presence_penalty_prompt_len = prompt_len;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        self
    }

    /// True when this configuration is pure greedy with no penalty and (caller-checked) no
    /// constraint mask — eligible for the on-device argmax fast path.
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.is_penalized()
    }

    /// True when a repetition or presence penalty reads the history window — a host-path draw.
    pub fn is_penalized(&self) -> bool {
        self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }
}

/// The contract's sampling knobs as the sampler's — the one mapping every provider uses
/// (sc-27398). `presence_penalty_prompt_len` starts at `0`: it is request-local and the decode
/// engine resets it after prefill.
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

/// Sample the next token id from `logits` on the **host reference** (see the module docs; the
/// decode loops draw through [`sample_with_path`]).
///
/// This is the heap-order reference kept for the mlx-gen media pipelines' seeded parity with their
/// upstream references; mlx-llm decode loops must draw through [`draw_token`] /
/// [`sample_with_path`] instead.
///
/// * `logits` — `[vocab]` or `[1, vocab]` for the current (last) position.
/// * `history` — token ids already in the sequence (prompt + generated), for the repetition
///   penalty. Pass an empty slice when the penalty is disabled.
/// * `allowed` — an optional per-vocab mask (e.g. from a JSON-constraint grammar); `false` (or
///   out-of-range) entries are forced to `-inf`.
pub fn sample(
    logits: &Array,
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
        return Ok(argmax_host(&v)); // a NaN / -inf row; deterministic fallback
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

/// Draw one token on the **shared decode sampler**, returning the draw and where it happened
/// ([`sampler_path`]): the device path returns the lazy on-device argmax (plain greedy) or
/// [`sample_device`]'s draw (temperature / top-k / top-p) as [`SampledToken::Device`] — nothing is
/// read back until the caller resolves it; the host path copies the row, applies the mask and
/// penalties, and draws by the same rule (see the module docs). The path is
/// the branch that ran, never re-derived from the request later, so a decode report measures it
/// (epic sc-24432, stories sc-24434 / sc-24439).
///
/// A stochastic device draw consumes exactly one [`TokenRng::next_f32`], as a non-degenerate host
/// draw does, and greedy none. A constrained row whose mask allows no token is
/// [`Error::NoAllowedToken`] — never a silent draw of a forbidden id.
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
    DeviceLogits(&'a Array),
    Sparse(&'a [(i32, f32)]),
    DenseHost(&'a [(i32, f32)]),
}

pub fn sample_with_path(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<(SampledToken, SamplerPath)> {
    let vocab = *logits.shape().last().unwrap_or(&0) as usize;
    let path = sampler_path(params, allowed.is_some());
    match path {
        SamplerPath::Device if allowed.is_none() && !params.is_penalized() => {
            let token = if params.temperature <= 0.0 {
                SampledToken::Device(argmax(logits.reshape(&[-1])?, None)?.as_dtype(Dtype::Int32)?)
            } else {
                SampledToken::Device(sample_device(logits, params, rng.next_f32())?)
            };
            Ok((token, path))
        }
        SamplerPath::Device => {
            let packed = if let Some(a) = allowed {
                let len = vocab.min(a.len());
                let mut words = core_llm::pack_allow_mask(&a[..len]);
                let need = vocab.div_ceil(32);
                if words.len() < need {
                    words.resize(need, 0);
                }
                let any = core_llm::mask_has_any_allowed(&words, vocab);
                if !any {
                    return Err(Error::NoAllowedToken { vocab });
                }
                Some(PackedMaskSlice {
                    words: Cow::Owned(words),
                    cache_id: None,
                    any_allowed: any,
                })
            } else {
                None
            };
            sample_with_packed_mask(logits, history, params, rng, packed)
        }
        SamplerPath::Host(_) => Ok((
            SampledToken::Host(sample_host_index_order(
                logits, history, params, rng, allowed,
            )?),
            path,
        )),
    }
}

/// Like [`sample_with_path`], accepting a pre-packed `u32` constraint bitset (with optional cached
/// GPU mask identifier) so constrained steps avoid allocating/packing full boolean vocab arrays
/// and avoid redundant uploads when cached.
pub fn sample_with_packed_mask(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    mask: Option<PackedMaskSlice<'_>>,
) -> Result<(SampledToken, SamplerPath)> {
    let vocab = *logits.shape().last().unwrap_or(&0) as usize;
    if let Some(m) = &mask {
        if !m.any_allowed || !core_llm::mask_has_any_allowed(&m.words, vocab) {
            return Err(Error::NoAllowedToken { vocab });
        }
    }
    let path = sampler_path(params, mask.is_some());
    if path == SamplerPath::Device {
        if mask.is_none() && !params.is_penalized() {
            let token = if params.temperature <= 0.0 {
                SampledToken::Device(argmax(logits.reshape(&[-1])?, None)?.as_dtype(Dtype::Int32)?)
            } else {
                SampledToken::Device(sample_device(logits, params, rng.next_f32())?)
            };
            return Ok((token, path));
        }
        let row = logits.reshape(&[1, vocab as i32])?;
        if stream_is_gpu(&Stream::task_local_or_default()) {
            let prepared = apply_mask_rep_pres_device(&row, history, &[&[]], params, &[mask])?;
            let token = if params.temperature <= 0.0 {
                SampledToken::Device(
                    argmax(&prepared.reshape(&[-1])?, None)?.as_dtype(Dtype::Int32)?,
                )
            } else {
                SampledToken::Device(sample_device(&prepared, params, rng.next_f32())?)
            };
            return Ok((token, path));
        }
        let prepared = apply_mask_rep_pres_cpu(&row, history, &[&[]], params, &[mask])?;
        let token = if params.temperature <= 0.0 {
            SampledToken::Device(argmax(&prepared.reshape(&[-1])?, None)?.as_dtype(Dtype::Int32)?)
        } else {
            SampledToken::Device(sample_device(&prepared, params, rng.next_f32())?)
        };
        return Ok((token, path));
    }
    let bool_mask = mask.map(|m| unpack_allow_mask(&m.words, vocab));
    Ok((
        SampledToken::Host(sample_host_index_order(
            logits,
            history,
            params,
            rng,
            bool_mask.as_deref(),
        )?),
        path,
    ))
}

fn unpack_allow_mask(words: &[u32], vocab: usize) -> Vec<bool> {
    (0..vocab)
        .map(|i| {
            let w = words.get(i >> 5).copied().unwrap_or(0);
            ((w >> (i & 31)) & 1) != 0
        })
        .collect()
}

/// The shared sampler's host path: the reference's mask, penalties and shaped weights, drawn by
/// [`sample_device`]'s rule — an index-order inverse CDF over the kept weights from one uniform, the
/// uniform consumed by every stochastic row (degenerate ones too). A seed therefore draws the same
/// token on the host and on the device (rounding knife-edges and threshold ties aside), so a
/// permissive constraint or a zero-strength penalty never changes a seeded run.
fn sample_host_index_order(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<i32> {
    let v = penalized_logits(logits, history, params, allowed)?;
    if params.temperature <= 0.0 {
        return Ok(argmax_host(&v));
    }
    let u = rng.next_f32();
    if degenerate_temperature(params.temperature) || v.iter().any(|x| x.is_nan()) {
        return Ok(argmax_host(&v));
    }
    let mut weights = nucleus_weights(&v, params);
    weights.sort_unstable_by_key(|x| x.0);
    let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
    if weights.is_empty() || !(total > 0.0 && total.is_finite()) {
        return Ok(argmax_host(&v));
    }
    let target = f64::from(u) * total;
    let mut running = 0.0f64;
    for &(i, w) in &weights {
        running += f64::from(w);
        if w > 0.0 && running > target {
            return Ok(i as i32);
        }
    }
    Ok(weights.last().map_or(0, |x| x.0) as i32)
}

/// [`sample_with_path`], read back: the shared decode sampler for a loop that needs every id on the
/// host before its next step (the plain, batch and continuous loops). A device draw costs one
/// one-element read.
pub fn draw_token(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<i32> {
    sample_with_path(logits, history, params, rng, allowed)?
        .0
        .resolve()
}

/// Draw one token and its exact post-filter processed log-probability (`ln P_processed(id)`)
/// from `logits` using the shared [`core_llm::training::sample_processed_with_logprob`] math
/// (`SW-7298`).
///
/// Called only when `TextLlmRequest::capture_policy_trace` is enabled so ordinary serving keeps
/// its zero-overhead device sampler path completely untouched.
pub fn sample_with_processed_logprob(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    rng: &mut impl TokenRng,
    allowed: Option<&[bool]>,
) -> Result<(i32, f32)> {
    let flat = logits.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
    MlxExecPolicy::new().materialize(&flat)?;
    let raw = flat.as_slice::<f32>();
    note_host_read(raw.len());
    if let Some(mask) = allowed {
        if !mask.iter().take(raw.len()).any(|&a| a) {
            return Err(Error::NoAllowedToken { vocab: raw.len() });
        }
    }
    let (token, logprob) = core_llm::training::sample_processed_with_logprob(
        raw,
        history,
        &params.to_core(),
        params.presence_penalty_prompt_len,
        allowed,
        || rng.next_f32(),
    )
    .map_err(|e| Error::Msg(e.to_string()))?;
    Ok((token as i32, logprob))
}

/// Where [`sample_with_path`] draws for `params`: a positive (or NaN) temperature whose
/// reciprocal is not a finite, non-zero scale cannot shape device weights and takes the host
/// reference ([`HostSampleReason::DegenerateTemperature`]). Everything else — including constrained
/// (packed bitmasks) and repetition/presence-penalized draws — runs on the device, unless the
/// device sampler is switched off ([`DEVICE_SAMPLER`](crate::switches::DEVICE_SAMPLER)), when it
/// takes the host reference ([`HostSampleReason::Reference`]).
pub fn sampler_path(params: &SamplingParams, _constrained: bool) -> SamplerPath {
    if degenerate_temperature(params.temperature) {
        SamplerPath::Host(HostSampleReason::DegenerateTemperature)
    } else if !crate::switches::DEVICE_SAMPLER.enabled() {
        SamplerPath::Host(HostSampleReason::Reference)
    } else {
        SamplerPath::Device
    }
}

/// A positive (or NaN) temperature whose reciprocal is not a usable finite, non-zero scale.
fn degenerate_temperature(temperature: f32) -> bool {
    if temperature <= 0.0 {
        return false; // greedy
    }
    let inv_t = 1.0 / temperature;
    !inv_t.is_finite() || inv_t == 0.0
}

/// Draw one token from a `[vocab]` / `[1, vocab]` logits row **on the device**, given the uniform
/// `u` in `[0, 1)`: temperature, top-k and top-p with no penalty and no mask (the host reference
/// handles those). Returns a lazy scalar int32 array holding the id; nothing is synchronized.
///
/// The rule is Candle's device sampler's (`candle-llm` `sample_device`): the reference's stabilised
/// weights `exp((logit - max) / T)`; top-k and top-p applied as **weight thresholds** (the `k`-th
/// largest weight, and the lightest weight of the heaviest-first prefix whose mass reaches
/// `top_p` of the top-k mass — found from one ascending sort); then an inverse-CDF draw over the
/// kept weights walked in **vocabulary order**. The kept set is the reference's except at an exact
/// weight tie on a threshold, where every tied token is kept (the reference keeps the lower index);
/// the walk order differs from the reference's heap order, so the distribution matches while
/// per-seed draws do not. A row whose weights degenerate (a NaN, a `+inf` maximum) falls back to
/// its argmax, as the reference does.
pub fn sample_device(logits: &Array, params: &SamplingParams, u: f32) -> Result<Array> {
    let x = logits.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
    let vocab = x.shape()[0];
    let max = x.max(None)?;
    let inv_t = Array::from_f32(1.0 / params.temperature);
    let w = exp(x.subtract(&max)?.multiply(&inv_t)?)?;
    let zero = Array::from_f32(0.0);

    // The weight floor top-k and top-p impose, from one ascending sort of the weights.
    let top_k = params.top_k > 0 && params.top_k < vocab as usize;
    let top_p = params.top_p < 1.0;
    let floor = if top_k || top_p {
        let asc = sort(&w)?;
        let mut floor = None;
        let mut kept = asc.clone();
        if top_k {
            let kth = asc.index(vocab - params.top_k as i32);
            kept = mlx_rs::ops::r#where(&asc.ge(&kth)?, &asc, &zero)?;
            floor = Some(kth);
        }
        if top_p {
            // Heaviest-first: an entry is in the nucleus while the mass strictly heavier than it is
            // still below `top_p` of the total; the heaviest entry is always kept.
            let heavier_or_equal = cumsum(&kept, 0, true, true)?;
            let heavier = heavier_or_equal.subtract(&kept)?;
            let threshold = sum(&kept, None)?.multiply(Array::from_f32(params.top_p.max(0.0)))?;
            let in_nucleus = heavier.lt(&threshold)?;
            // The heaviest entry bounds the floor from above, built on the device: no per-draw
            // vocab-length host mask.
            let lightest = minimum(
                mlx_rs::ops::r#where(&in_nucleus, &asc, Array::from_f32(f32::INFINITY))?
                    .min(None)?,
                asc.index(vocab - 1),
            )?;
            floor = Some(match floor {
                Some(kth) => maximum(&kth, &lightest)?,
                None => lightest,
            });
        }
        floor
    } else {
        None
    };
    let kept = match floor {
        Some(floor) => mlx_rs::ops::r#where(&w.ge(&floor)?, &w, &zero)?,
        None => w,
    };

    // Index-order inverse CDF: the first id whose running mass exceeds `u` of the total. The target
    // is held strictly below the total so rounding can never walk past the last kept id.
    let running = cumsum(&kept, 0, None, None)?;
    let total = running.index(vocab - 1);
    let below_total = total.multiply(Array::from_f32(1.0 - f32::EPSILON))?;
    let target = minimum(total.multiply(Array::from_f32(u))?, &below_total)?;
    let drawn = sum(running.le(&target)?, None)?.as_dtype(Dtype::Int32)?;
    let usable = total.is_finite()?.logical_and(&total.gt(&zero)?)?;
    let fallback = argmax(&x, None)?.as_dtype(Dtype::Int32)?;
    Ok(mlx_rs::ops::r#where(&usable, &drawn, &fallback)?)
}

/// The shaped candidate distribution `sample` would draw from for a **stochastic** (`temperature >
/// 0`) configuration: `(token_id, unnormalised_weight)` after the constraint mask, repetition
/// penalty, temperature, top-k, and top-p — the distribution speculative decoding (stories 7171 /
/// 7172) feeds to the backend-neutral acceptance sampler. Empty when everything is masked out.
pub fn shaped_candidates(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Result<Vec<(i32, f32)>> {
    let v = penalized_logits(logits, history, params, allowed)?;
    Ok(nucleus_weights(&v, params)
        .into_iter()
        .map(|(i, w)| (i as i32, w))
        .collect())
}

/// Pull `logits` to host f32 and apply the constraint mask + repetition penalty (the position-shaping
/// shared by `sample` and [`shaped_candidates`]). A mask that allows no id of the row is
/// [`Error::NoAllowedToken`].
pub(crate) fn penalized_logits(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Result<Vec<f32>> {
    let lf = logits.as_dtype(Dtype::Float32)?;
    let mut v: Vec<f32> = lf.as_slice::<f32>().to_vec();
    note_host_read(v.len());
    if let Some(mask) = allowed {
        if !mask.iter().take(v.len()).any(|&a| a) {
            return Err(Error::NoAllowedToken { vocab: v.len() });
        }
    }
    penalize_host(&mut v, history, params, allowed);
    Ok(v)
}

/// The constraint mask plus repetition and presence penalties over host logits, in place (the
/// position-shaping [`penalized_logits`] applies after the device read).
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
        let mut penalized = std::collections::HashSet::with_capacity(history.len() - start);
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
    // Presence penalty is additive and count-independent: every id seen anywhere in the prompt or
    // generated history is adjusted exactly once, even when it occurs repeatedly.
    if params.presence_penalty != 0.0 {
        let mut seen = std::collections::HashSet::with_capacity(history.len());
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

/// On-device argmax of a `[vocab]` / `[1, vocab]` logits row. Greedy fast path — avoids pulling
/// the full vocabulary to the host. Ties break to the lowest index (matching MLX and the host
/// scan), so greedy decoding is bit-identical whichever path is taken.
pub fn argmax_device(logits: &Array) -> Result<i32> {
    let flat = logits.reshape(&[-1])?;
    let idx = argmax(&flat, None)?;
    let id = idx.item::<u32>() as i32;
    note_host_read(1);
    Ok(id)
}

/// On-device argmax of **every** row of a `[.., n, vocab]` logits block as a lazy `Int32` array
/// `[n]`, keeping selection in the MLX graph until combined read-back (SW-7353 AC1).
pub fn argmax_rows_array(logits: &Array) -> Result<Array> {
    let vocab = logits.shape().last().copied().unwrap_or(0);
    let rows = logits.reshape(&[-1, vocab])?;
    Ok(argmax_axis(&rows, -1, None)?.as_dtype(Dtype::Int32)?)
}

/// On-device argmax of **every** row of a `[.., n, vocab]` logits block, brought to the host in one
/// transfer — the speculative verify step's greedy decision (epic sc-24432, story sc-24434), where
/// the per-row [`argmax_device`] would pay `n` transfers. Ties break to the lowest index, exactly as
/// [`argmax_device`] does per row, so the chosen ids are identical.
pub fn argmax_rows_device(logits: &Array) -> Result<Vec<i32>> {
    let vocab = logits.shape().last().copied().unwrap_or(0);
    let rows = logits.reshape(&[-1, vocab])?;
    let idx = argmax_axis(&rows, -1, None)?;
    let ids: Vec<i32> = idx.as_slice::<u32>().iter().map(|&t| t as i32).collect();
    note_host_read(ids.len());
    Ok(ids)
}

fn flatten_i32(a: &Array) -> Result<Array> {
    if a.dtype() == Dtype::Int32 {
        Ok(a.reshape(&[-1])?)
    } else {
        Ok(a.reshape(&[-1])?.as_dtype(Dtype::Int32)?)
    }
}

/// Materialize an `Int32`-castable array and copy it into a host `Vec<i32>` through the counted
/// host-read seam (SW-7353).
pub(crate) fn read_i32_array(a: &Array) -> Result<Vec<i32>> {
    let flat = flatten_i32(a)?;
    MlxExecPolicy::new().materialize(&flat)?;
    let ids = flat.as_slice::<i32>().to_vec();
    note_host_read(ids.len());
    Ok(ids)
}

/// Evaluate and read back `[argmax, flat_drafts]` (`Int32`) in **one** combined host transfer
/// (counting as one [`host_transfers`] read), avoiding a host sync bubble between drafting and
/// target verification (SW-7353 AC1).
pub(crate) fn materialize_argmax_and_drafts(
    argmax: &Array,
    drafts: &Array,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let n = argmax.size();
    let arg_flat = flatten_i32(argmax)?;
    let drafts_flat = flatten_i32(drafts)?;
    let both = concatenate_axis(&[&arg_flat, &drafts_flat], 0)?;
    MlxExecPolicy::new().materialize(&both)?;
    let vals = both.as_slice::<i32>();
    note_host_read(vals.len());
    let (a, d) = vals.split_at(n);
    Ok((a.to_vec(), d.to_vec()))
}

/// The target distribution a speculative acceptance test ([`core_llm::speculative::accept_token`])
/// checks a draft against: [`shaped_candidates`], or — when nothing survives the shaping (a NaN or
/// `+inf` maximum) — the point mass on the penalized row's argmax, which is the token [`sample`]
/// itself commits for such a row. Never empty, so a degenerate row can never accept a draft (or
/// commit a fallback id) the row did not choose. A constrained row whose mask allows no token is
/// [`Error::NoAllowedToken`], exactly as in [`sample`].
pub fn acceptance_target(
    logits: &Array,
    history: &[i32],
    params: &SamplingParams,
    allowed: Option<&[bool]>,
) -> Result<Vec<(i32, f32)>> {
    let v = penalized_logits(logits, history, params, allowed)?;
    let weights = nucleus_weights(&v, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if weights.is_empty() || total <= 0.0 || !total.is_finite() {
        return Ok(vec![(argmax_host(&v), 1.0)]);
    }
    Ok(weights.into_iter().map(|(i, w)| (i as i32, w)).collect())
}

// ---------------------------------------------------------------------------------------------
// On-device packed-mask, penalties, distribution shaping, and speculative verification (SW-7356).
// ---------------------------------------------------------------------------------------------

const MLX_MASK_CACHE_CAP: usize = 64;
const MLX_SPEC_NO_INDEX: u32 = u32::MAX;

struct MlxMaskCache {
    entries: VecDeque<((u64, usize), Array)>,
}

impl MlxMaskCache {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
        }
    }
}

thread_local! {
    static MLX_MASK_CACHE: RefCell<MlxMaskCache> = const { RefCell::new(MlxMaskCache::new()) };
}

fn upload_mask_words(words: &[u32], need_words: usize) -> Array {
    if words.len() == need_words {
        Array::from_slice(words, &[need_words as i32])
    } else if words.len() > need_words {
        Array::from_slice(&words[..need_words], &[need_words as i32])
    } else {
        let mut padded = Vec::with_capacity(need_words);
        padded.extend_from_slice(words);
        padded.resize(need_words, 0);
        Array::from_slice(&padded, &[need_words as i32])
    }
}

fn upload_or_cached_mask_words(mask: &PackedMaskSlice<'_>, vocab: usize) -> Array {
    let need_words = vocab.div_ceil(32);
    if let Some(cache_id) = mask.cache_id {
        let hit = MLX_MASK_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            if let Some(pos) = cache
                .entries
                .iter()
                .position(|((id, v), _)| *id == cache_id && *v == vocab)
            {
                let entry = cache.entries.remove(pos).unwrap();
                let arr = entry.1.clone();
                cache.entries.push_back(entry);
                return Some(arr);
            }
            None
        });
        if let Some(arr) = hit {
            return arr;
        }
        let uploaded = upload_mask_words(&mask.words, need_words);
        MLX_MASK_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            if cache.entries.len() >= MLX_MASK_CACHE_CAP {
                cache.entries.pop_front();
            }
            cache
                .entries
                .push_back(((cache_id, vocab), uploaded.clone()));
        });
        return uploaded;
    }
    upload_mask_words(&mask.words, need_words)
}

fn prepare_batch_masks_mlx(
    row_masks: &[Option<PackedMaskSlice<'_>>],
    vocab: usize,
) -> Result<(Array, Array, u32)> {
    let need_words = vocab.div_ceil(32);
    let mut unique: Vec<(Option<u64>, Array)> = Vec::new();
    let mut row_idx = Vec::with_capacity(row_masks.len());
    for opt in row_masks {
        match opt {
            None => row_idx.push(MLX_SPEC_NO_INDEX),
            Some(mask) => {
                if !mask.any_allowed || !core_llm::mask_has_any_allowed(&mask.words, vocab) {
                    return Err(Error::NoAllowedToken { vocab });
                }
                let existing = mask
                    .cache_id
                    .and_then(|cid| unique.iter().position(|(id, _)| *id == Some(cid)));
                let slot = if let Some(pos) = existing {
                    pos
                } else {
                    let arr = upload_or_cached_mask_words(mask, vocab);
                    unique.push((mask.cache_id, arr));
                    unique.len() - 1
                };
                row_idx.push(slot as u32);
            }
        }
    }
    if unique.is_empty() {
        return Ok((
            Array::from_slice(&[0u32], &[1]),
            Array::from_slice(
                &vec![MLX_SPEC_NO_INDEX; row_masks.len().max(1)],
                &[row_masks.len().max(1) as i32],
            ),
            0,
        ));
    }
    let flat_masks = if unique.len() == 1 {
        unique.pop().unwrap().1
    } else {
        let refs: Vec<&Array> = unique.iter().map(|(_, a)| a).collect();
        concatenate_axis(&refs, 0)?
    };
    let rmi = Array::from_slice(&row_idx, &[row_idx.len() as i32]);
    let _ = need_words;
    Ok((flat_masks, rmi, 1))
}

struct MlxBatchPenalties {
    rep_bits: Array,
    has_rep: u32,
    base_pres: Array,
    has_base_pres: u32,
    extra_ids: Array,
    extra_offs: Array,
    has_extra_pres: u32,
}

fn build_batch_penalties_mlx(
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    vocab: usize,
) -> MlxBatchPenalties {
    let rows = extra_histories.len();
    let mask_words = vocab.div_ceil(32);

    let (rep_bits, has_rep) =
        if params.repetition_penalty != 1.0 && params.repetition_context > 0 && vocab > 0 {
            let mut bits = vec![0u32; rows * mask_words];
            for (r, extra) in extra_histories.iter().enumerate() {
                let total_len = base_history.len() + extra.len();
                let rep_start = total_len.saturating_sub(params.repetition_context);
                let row_slice = &mut bits[r * mask_words..(r + 1) * mask_words];
                let base_skip = rep_start.min(base_history.len());
                for &tok in &base_history[base_skip..] {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab {
                            row_slice[u >> 5] |= 1u32 << (u & 31);
                        }
                    }
                }
                let extra_skip = rep_start.saturating_sub(base_history.len());
                for &tok in &extra[extra_skip..] {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab {
                            row_slice[u >> 5] |= 1u32 << (u & 31);
                        }
                    }
                }
            }
            let len = bits.len() as i32;
            (Array::from_slice(&bits, &[len]), 1u32)
        } else {
            (Array::from_slice(&[0u32], &[1]), 0u32)
        };

    let (base_pres, has_base_pres, extra_ids, extra_offs, has_extra_pres) =
        if params.presence_penalty != 0.0 && vocab > 0 {
            let pres_start = if params.presence_penalty_generated_only {
                params.presence_penalty_prompt_len.min(base_history.len())
            } else {
                0
            };
            let mut bits = vec![0u32; mask_words];
            let mut any_base = false;
            for &tok in &base_history[pres_start..] {
                if let Ok(u) = usize::try_from(tok) {
                    if u < vocab {
                        bits[u >> 5] |= 1u32 << (u & 31);
                        any_base = true;
                    }
                }
            }
            let base_arr = if any_base {
                Array::from_slice(&bits, &[mask_words as i32])
            } else {
                Array::from_slice(&[0u32], &[1])
            };

            let mut e_ids: Vec<i32> = Vec::new();
            let mut e_offs: Vec<u32> = Vec::with_capacity(rows + 1);
            e_offs.push(0);
            for extra in extra_histories {
                let extra_start = if params.presence_penalty_generated_only {
                    params
                        .presence_penalty_prompt_len
                        .saturating_sub(base_history.len())
                        .min(extra.len())
                } else {
                    0
                };
                for &tok in &extra[extra_start..] {
                    if let Ok(u) = usize::try_from(tok) {
                        if u < vocab {
                            e_ids.push(u as i32);
                        }
                    }
                }
                e_offs.push(e_ids.len() as u32);
            }
            let has_extra = u32::from(!e_ids.is_empty());
            if e_ids.is_empty() {
                e_ids.push(0);
            }
            (
                base_arr,
                u32::from(any_base),
                Array::from_slice(&e_ids, &[e_ids.len() as i32]),
                Array::from_slice(&e_offs, &[e_offs.len() as i32]),
                has_extra,
            )
        } else {
            (
                Array::from_slice(&[0u32], &[1]),
                0u32,
                Array::from_slice(&[0i32], &[1]),
                Array::from_slice(&vec![0u32; rows + 1], &[(rows + 1) as i32]),
                0u32,
            )
        };

    MlxBatchPenalties {
        rep_bits,
        has_rep,
        base_pres,
        has_base_pres,
        extra_ids,
        extra_offs,
        has_extra_pres,
    }
}

fn apply_mask_rep_pres_cpu(
    logits: &Array,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<Array> {
    let sh = logits.shape();
    let rows = sh[0] as usize;
    let vocab = sh[1] as usize;
    let lf = logits.as_dtype(Dtype::Float32)?;
    MlxExecPolicy::new().materialize(&lf)?;
    let raw = lf.as_slice::<f32>();
    note_host_read(raw.len());
    let mut out = raw.to_vec();
    for r in 0..rows {
        let mut h = Vec::with_capacity(base_history.len() + extra_histories[r].len());
        h.extend_from_slice(base_history);
        h.extend_from_slice(extra_histories[r]);
        let row_slice = &mut out[r * vocab..(r + 1) * vocab];
        let bool_mask = match &masks[r] {
            Some(m) => {
                if !m.any_allowed || !core_llm::mask_has_any_allowed(&m.words, vocab) {
                    return Err(Error::NoAllowedToken { vocab });
                }
                Some(unpack_allow_mask(&m.words, vocab))
            }
            None => None,
        };
        penalize_host(row_slice, &h, params, bool_mask.as_deref());
    }
    Ok(Array::from_slice(&out, &[rows as i32, vocab as i32]))
}

pub(crate) fn apply_mask_rep_pres_device(
    logits: &Array,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<Array> {
    let sh = logits.shape();
    if sh.len() != 2 {
        return Err(Error::Msg(format!(
            "apply_mask_rep_pres_device: expected [rows, vocab], got {sh:?}"
        )));
    }
    let rows = sh[0] as usize;
    let vocab = sh[1] as usize;
    if extra_histories.len() != rows || masks.len() != rows {
        return Err(Error::Msg(
            "apply_mask_rep_pres_device: row count mismatch".into(),
        ));
    }
    let stream = Stream::task_local_or_default();
    if !stream_is_gpu(&stream) {
        return apply_mask_rep_pres_cpu(logits, base_history, extra_histories, params, masks);
    }

    let (flat_masks, rmi, has_mask) = prepare_batch_masks_mlx(masks, vocab)?;
    let pen = build_batch_penalties_mlx(base_history, extra_histories, params, vocab);
    if has_mask == 0 && pen.has_rep == 0 && pen.has_base_pres == 0 && pen.has_extra_pres == 0 {
        return Ok(logits.as_dtype(Dtype::Float32)?);
    }

    let dt = match logits.dtype() {
        Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16 => logits.dtype(),
        _ => Dtype::Float32,
    };
    let logits_t = if logits.dtype() == dt {
        contiguous(logits)?
    } else {
        contiguous(&logits.as_dtype(dt)?)?
    };

    let mask_words = vocab.div_ceil(32) as u32;
    let meta = Array::from_slice(
        &[
            rows as u32,
            vocab as u32,
            mask_words,
            has_mask,
            pen.has_rep,
            pen.has_base_pres,
            pen.has_extra_pres,
        ],
        &[7],
    );
    let fparams = Array::from_slice(&[params.repetition_penalty, params.presence_penalty], &[2]);
    let total = (rows * vocab) as i32;
    let tg = total.clamp(1, 256);

    const SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    uint rows = meta[0];
    uint vocab = meta[1];
    uint total = rows * vocab;
    if (idx >= total) return;
    uint r = idx / vocab;
    uint col = idx % vocab;
    uint mask_words = meta[2];
    uint word = col >> 5;
    uint bit = col & 31u;
    float val = static_cast<float>(logits[idx]);
    if (meta[3] != 0u) {
        uint mi = rmi[r];
        if (mi != 0xFFFFFFFFu) {
            uint w = masks[mi * mask_words + word];
            if (((w >> bit) & 1u) == 0u) {
                out[idx] = -INFINITY;
                return;
            }
        }
    }
    if (meta[4] != 0u) {
        if (((rep_bits[r * mask_words + word] >> bit) & 1u) != 0u) {
            float rp = fparams[0];
            val = (val < 0.0f) ? (val * rp) : (val / rp);
        }
    }
    bool pres = false;
    if (meta[5] != 0u) {
        pres = ((base_pres[word] >> bit) & 1u) != 0u;
    }
    if (!pres && meta[6] != 0u) {
        uint s = extra_offs[r];
        uint e = extra_offs[r + 1];
        for (uint k = s; k < e; ++k) {
            if (uint(extra_ids[k]) == col) {
                pres = true;
                break;
            }
        }
    }
    if (pres) {
        val -= fparams[1];
    }
    out[idx] = val;
"#;
    thread_local! {
        static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
            const { std::cell::OnceCell::new() };
    }
    mlx_layers::exec_policy::prepare_retained_compilation_thread();
    let mut outputs = KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sc_apply_mask_rep_pres_v1",
                    &[
                        "logits",
                        "masks",
                        "rmi",
                        "rep_bits",
                        "base_pres",
                        "extra_ids",
                        "extra_offs",
                        "meta",
                        "fparams",
                    ],
                    &["out"],
                    SOURCE,
                    "#include <metal_stdlib>\nusing namespace metal;\n",
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("apply_mask_rep_pres kernel: {e}")))?;
        Ok(kernel
            .apply()
            .inputs([
                &logits_t,
                &flat_masks,
                &rmi,
                &pen.rep_bits,
                &pen.base_pres,
                &pen.extra_ids,
                &pen.extra_offs,
                &meta,
                &fparams,
            ])
            .output_shape([rows as i32, vocab as i32], Dtype::Float32)
            .template_arg("T", dt)
            .launch(
                "sc_apply_mask_rep_pres_v1",
                &[
                    &logits_t,
                    &flat_masks,
                    &rmi,
                    &pen.rep_bits,
                    &pen.base_pres,
                    &pen.extra_ids,
                    &pen.extra_offs,
                    &meta,
                    &fparams,
                ],
                [total, 1, 1],
                [tg, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    outputs
        .pop()
        .ok_or_else(|| Error::Msg("apply_mask_rep_pres kernel returned no output".into()))
}

/// Shape `[rows, vocab]` masked/penalized `Float32` logits into normalized `[rows, vocab]` `Float32`
/// probabilities on the device using the same temperature / `top_k` / `top_p` thresholds and
/// argmax degenerate fallback as [`sample_device`].
pub fn shape_probs_rows_device(shaped_f32: &Array, params: &SamplingParams) -> Result<Array> {
    let sh = shaped_f32.shape();
    if sh.len() != 2 || sh[0] <= 0 || sh[1] <= 0 {
        return Err(Error::Msg(format!(
            "shape_probs_rows_device: expected [rows, vocab], got {sh:?}"
        )));
    }
    let rows = sh[0];
    let vocab = sh[1];
    let x = shaped_f32.as_dtype(Dtype::Float32)?;
    let zero = Array::from_f32(0.0);
    let one = Array::from_f32(1.0);
    let pos_inf = Array::from_f32(f32::INFINITY);

    if params.temperature <= 0.0 {
        let arg = argmax_axis(&x, -1, true)?.as_dtype(Dtype::Int32)?;
        let cols = Array::arange::<i32, i32>(0, vocab, None)?.reshape(&[1, vocab])?;
        return Ok(cols.eq(&arg)?.as_dtype(Dtype::Float32)?);
    }

    let max_row = x.max_axis(-1, true)?;
    let inv_t = Array::from_f32(1.0 / params.temperature);
    let w = exp(x.subtract(&max_row)?.multiply(&inv_t)?)?;

    let top_k = params.top_k > 0 && params.top_k < vocab as usize;
    let top_p = params.top_p < 1.0;
    let floor = if top_k || top_p {
        let asc = sort_axis(&w, -1)?;
        let mut floor: Option<Array> = None;
        let mut kept_sorted = asc.clone();
        if top_k {
            let kth = asc.take_axis(Array::from_slice(&[vocab - params.top_k as i32], &[1]), -1)?;
            kept_sorted = mlx_rs::ops::r#where(&asc.ge(&kth)?, &asc, &zero)?;
            floor = Some(kth);
        }
        if top_p {
            let heavier_or_equal = cumsum(&kept_sorted, -1, true, true)?;
            let heavier = heavier_or_equal.subtract(&kept_sorted)?;
            let threshold = sum_axis(&kept_sorted, -1, true)?
                .multiply(Array::from_f32(params.top_p.max(0.0)))?;
            let in_nuc = heavier.lt(&threshold)?;
            let masked_inf = mlx_rs::ops::r#where(&in_nuc, &asc, &pos_inf)?;
            let heaviest = asc.take_axis(Array::from_slice(&[vocab - 1], &[1]), -1)?;
            let lightest = minimum(masked_inf.min_axis(-1, true)?, heaviest)?;
            floor = Some(match floor {
                Some(kth) => maximum(&kth, &lightest)?,
                None => lightest,
            });
        }
        floor
    } else {
        None
    };

    let kept = match floor {
        Some(f) => mlx_rs::ops::r#where(&w.ge(&f)?, &w, &zero)?,
        None => w,
    };
    let totals = sum_axis(&kept, -1, true)?;
    let usable = totals.is_finite()?.logical_and(&totals.gt(&zero)?)?;
    let safe_totals = mlx_rs::ops::r#where(&usable, &totals, &one)?;
    let probs_safe = kept.divide(&safe_totals)?;

    let arg = argmax_axis(&x, -1, true)?.as_dtype(Dtype::Int32)?;
    let cols = Array::arange::<i32, i32>(0, vocab, None)?.reshape(&[1, vocab])?;
    let one_hot = cols.eq(&arg)?.as_dtype(Dtype::Float32)?;
    let _ = rows;
    Ok(mlx_rs::ops::r#where(&usable, &probs_safe, &one_hot)?)
}

/// On-device masked and/or repetition/presence-penalized greedy argmax over `[.., rows, vocab]`
/// logits, transferred in a single `rows`-element host read (zero logits copies).
pub fn argmax_masked_rows_device(
    logits: &Array,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<Vec<i32>> {
    let vocab = *logits.shape().last().unwrap_or(&0);
    let rows = extra_histories.len() as i32;
    let reshaped = logits.reshape(&[rows, vocab])?;
    let prepared =
        apply_mask_rep_pres_device(&reshaped, base_history, extra_histories, params, masks)?;
    let idx = argmax_axis(&prepared, -1, None)?;
    read_i32_array(&idx)
}

struct DraftQTables {
    kinds: Vec<i32>,
    dense_rows: Vec<i32>,
    dense: Array,
    sparse_offs: Vec<i32>,
    sparse_ids: Vec<i32>,
    sparse_w: Vec<f32>,
}

fn build_draft_q_tables<'a>(
    dists: &[DeviceDraftDist<'a>],
    params: &SamplingParams,
    masks: &[Option<PackedMaskSlice<'_>>],
    base_history: &[i32],
    draft_ids: &[i32],
    vocab: usize,
) -> Result<DraftQTables> {
    let mut kinds = Vec::with_capacity(dists.len());
    let mut dense_rows = Vec::with_capacity(dists.len());
    let mut dense_tensors: Vec<Array> = Vec::new();
    let mut sparse_offs = Vec::with_capacity(dists.len() + 1);
    sparse_offs.push(0i32);
    let mut sparse_ids: Vec<i32> = Vec::new();
    let mut sparse_w: Vec<f32> = Vec::new();

    for (i, dist) in dists.iter().enumerate() {
        match dist {
            DeviceDraftDist::PointMass => {
                kinds.push(0i32);
                dense_rows.push(-1i32);
                sparse_offs.push(sparse_ids.len() as i32);
            }
            DeviceDraftDist::DeviceLogits(row_logits) => {
                let row_2d = row_logits.reshape(&[1, vocab as i32])?;
                let mut h = Vec::with_capacity(base_history.len() + i);
                h.extend_from_slice(base_history);
                h.extend_from_slice(&draft_ids[..i]);
                let m = masks.get(i).cloned().flatten();
                let shaped = apply_mask_rep_pres_device(&row_2d, &h, &[&[]], params, &[m])?;
                let probs = shape_probs_rows_device(&shaped, params)?;
                let slot = dense_tensors.len() as i32;
                dense_tensors.push(probs);
                kinds.push(1i32);
                dense_rows.push(slot);
                sparse_offs.push(sparse_ids.len() as i32);
            }
            DeviceDraftDist::DenseHost(entries) | DeviceDraftDist::Sparse(entries) => {
                let mut merged: HashMap<i32, f32> = HashMap::with_capacity(entries.len());
                for &(t, w) in *entries {
                    if w > 0.0 && usize::try_from(t).is_ok_and(|u| u < vocab) {
                        *merged.entry(t).or_insert(0.0) += w;
                    }
                }
                let total: f32 = merged.values().copied().sum();
                if total <= 0.0 || !total.is_finite() {
                    kinds.push(0i32);
                    dense_rows.push(-1i32);
                    sparse_offs.push(sparse_ids.len() as i32);
                } else {
                    let mut pairs: Vec<(i32, f32)> =
                        merged.into_iter().map(|(t, w)| (t, w / total)).collect();
                    pairs.sort_unstable_by_key(|&(t, _)| t);
                    kinds.push(2i32);
                    dense_rows.push(-1i32);
                    for (t, p) in pairs {
                        sparse_ids.push(t);
                        sparse_w.push(p);
                    }
                    sparse_offs.push(sparse_ids.len() as i32);
                }
            }
        }
    }

    let dense_arr = if dense_tensors.is_empty() {
        Array::from_slice(&[0.0f32], &[1])
    } else {
        let refs: Vec<&Array> = dense_tensors.iter().collect();
        let stacked = concatenate_axis(&refs, 0)?;
        contiguous(&stacked.reshape(&[-1])?)?
    };
    if sparse_ids.is_empty() {
        sparse_ids.push(0);
        sparse_w.push(0.0);
    }
    Ok(DraftQTables {
        kinds,
        dense_rows,
        dense: dense_arr,
        sparse_offs,
        sparse_ids,
        sparse_w,
    })
}

const VERIFY_METAL_HELPERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

template <typename QDensePtr, typename QIdsPtr, typename QWPtr>
inline float q_lookup_at(
    int qk,
    int q_dense_row,
    int target_d,
    int sparse_start,
    int sparse_end,
    uint vocab,
    uint col,
    QDensePtr q_dense,
    QIdsPtr q_sparse_ids,
    QWPtr q_sparse_w
) {
    if (qk == 0) {
        return (int(col) == target_d) ? 1.0f : 0.0f;
    }
    if (qk == 1) {
        return q_dense[uint(q_dense_row) * vocab + col];
    }
    int lo = sparse_start;
    int hi = sparse_end - 1;
    int key = int(col);
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int mid_id = q_sparse_ids[mid];
        if (mid_id == key) {
            return q_sparse_w[mid];
        } else if (mid_id < key) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return 0.0f;
}

template <typename PRowPtr, typename QDensePtr, typename QIdsPtr, typename QWPtr>
inline int sample_residual_256(
    uint tid,
    uint lane,
    uint sg,
    uint vocab,
    PRowPtr p_row,
    uint p_row_off,
    bool subtract_q,
    int qk,
    int q_dense_row,
    int target_d,
    int sparse_start,
    int sparse_end,
    QDensePtr q_dense,
    QIdsPtr q_sparse_ids,
    QWPtr q_sparse_w,
    float u,
    int fallback,
    threadgroup float* tg_sg,
    threadgroup int* tg_nz,
    threadgroup int* tg_hit,
    threadgroup float* tg_scalar
) {
    float local_sum = 0.0f;
    float local_comp = 0.0f;
    for (uint c = tid; c < vocab; c += 256u) {
        float pv = p_row[p_row_off + c];
        float rv = pv;
        if (subtract_q) {
            float qv = q_lookup_at(
                qk, q_dense_row, target_d, sparse_start, sparse_end,
                vocab, c, q_dense, q_sparse_ids, q_sparse_w
            );
            rv = max(0.0f, pv - qv);
        } else {
            rv = max(0.0f, pv);
        }
        float t = local_sum + rv;
        local_comp += (abs(local_sum) >= abs(rv)) ? ((local_sum - t) + rv) : ((rv - t) + local_sum);
        local_sum = t;
    }
    float my_tot = local_sum + local_comp;
    float sg_tot = simd_sum(my_tot);
    if (lane == 0u) tg_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += tg_sg[s];
        *tg_scalar = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = *tg_scalar;
    if (!(total > 0.0f) || !isfinite(total)) {
        return fallback;
    }

    float clamped_u = min(max(u, 0.0f), 1.0f);
    float target = clamped_u * total;
    float running = 0.0f;
    int last_nz = -1;
    int picked = -1;

    for (uint base = 0u; base < vocab; base += 256u) {
        uint c = base + tid;
        float w = 0.0f;
        if (c < vocab) {
            float pv = p_row[p_row_off + c];
            if (subtract_q) {
                float qv = q_lookup_at(
                    qk, q_dense_row, target_d, sparse_start, sparse_end,
                    vocab, c, q_dense, q_sparse_ids, q_sparse_w
                );
                w = max(0.0f, pv - qv);
            } else {
                w = max(0.0f, pv);
            }
        }
        float sg_sum = simd_sum(w);
        int sg_last = simd_max((w > 0.0f) ? int(c) : -1);
        if (lane == 0u) {
            tg_sg[sg] = sg_sum;
            tg_nz[sg] = sg_last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float chunk_sum = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            chunk_sum += tg_sg[s];
            if (tg_nz[s] > last_nz) last_nz = tg_nz[s];
        }
        if (chunk_sum > 0.0f && (running + chunk_sum) >= target) {
            float sg_excl = 0.0f;
            for (uint s = 0u; s < sg; ++s) sg_excl += tg_sg[s];
            float lp = simd_prefix_inclusive_sum(w);
            bool hit = (w > 0.0f) && ((running + sg_excl + lp) >= target);
            int sg_hit = simd_min(hit ? int(c) : 0x7FFFFFFF);
            if (lane == 0u) tg_hit[sg] = sg_hit;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int best = 0x7FFFFFFF;
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_hit[s] < best) best = tg_hit[s];
            }
            if (best != 0x7FFFFFFF) {
                picked = best;
                break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running += chunk_sum;
    }
    return (picked >= 0) ? picked : ((last_nz >= 0) ? last_nz : fallback);
}
"#;

/// Run exact Leviathan/Chen linear speculative verification on the device over target
/// `logits: [.., k+1, vocab]`, returning `(committed, accepted)` via a single `O(k)` integer read.
#[allow(clippy::too_many_arguments)]
pub fn verify_linear_device(
    logits: &Array,
    draft_ids: &[i32],
    draft_dists: &[DeviceDraftDist<'_>],
    base_history: &[i32],
    params: &SamplingParams,
    stop_tokens: &[i32],
    rng: &mut impl TokenRng,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<(Vec<i32>, usize)> {
    let vocab = *logits.shape().last().unwrap_or(&0) as usize;
    let k = draft_ids.len();
    let rows = k + 1;
    let reshaped = logits.reshape(&[rows as i32, vocab as i32])?;

    let mut extra_storage: Vec<Vec<i32>> = Vec::with_capacity(rows);
    for r in 0..rows {
        extra_storage.push(draft_ids[..r].to_vec());
    }
    let extra_refs: Vec<&[i32]> = extra_storage.iter().map(Vec::as_slice).collect();
    if masks.len() != rows {
        return Err(Error::Msg(format!(
            "verify_linear_device: expected {rows} masks, got {}",
            masks.len()
        )));
    }

    if params.temperature <= 0.0 {
        let targets =
            argmax_masked_rows_device(&reshaped, base_history, &extra_refs, params, masks)?;
        let (mut committed, accepted) = greedy_commit(&targets, draft_ids);
        if let Some(stop) = committed.iter().position(|t| stop_tokens.contains(t)) {
            committed.truncate(stop + 1);
        }
        return Ok((committed, accepted));
    }

    let mut uniforms = Vec::with_capacity(2 * k + 1);
    for _ in 0..(2 * k + 1) {
        uniforms.push(rng.next_f32());
    }

    let stream = Stream::task_local_or_default();
    if !stream_is_gpu(&stream) {
        return verify_linear_cpu_fallback(
            &reshaped,
            draft_ids,
            draft_dists,
            base_history,
            &extra_refs,
            params,
            stop_tokens,
            &uniforms,
            masks,
        );
    }

    let shaped = apply_mask_rep_pres_device(&reshaped, base_history, &extra_refs, params, masks)?;
    let p_probs = contiguous(&shape_probs_rows_device(&shaped, params)?.reshape(&[-1])?)?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::provider::glimmer_draft_proof::target_probabilities(&p_probs, base_history);
    let point_mass_only: Vec<DeviceDraftDist<'_>> = (0..k)
        .map(|i| match draft_dists.get(i) {
            Some(d) => match d {
                DeviceDraftDist::PointMass => DeviceDraftDist::PointMass,
                DeviceDraftDist::DeviceLogits(a) => DeviceDraftDist::DeviceLogits(a),
                DeviceDraftDist::Sparse(s) => DeviceDraftDist::Sparse(s),
                DeviceDraftDist::DenseHost(s) => DeviceDraftDist::DenseHost(s),
            },
            None => DeviceDraftDist::PointMass,
        })
        .collect();
    let DraftQTables {
        kinds: q_kinds,
        dense_rows: q_dense_rows,
        dense: q_dense,
        sparse_offs: q_sparse_offs,
        sparse_ids: q_sparse_ids,
        sparse_w: q_sparse_w,
    } = build_draft_q_tables(
        &point_mass_only,
        params,
        masks,
        base_history,
        draft_ids,
        vocab,
    )?;

    let drafts_arr = if k == 0 {
        Array::from_slice(&[0i32], &[1])
    } else {
        Array::from_slice(draft_ids, &[k as i32])
    };
    let q_kinds_arr = Array::from_slice(
        if q_kinds.is_empty() {
            &[0i32][..]
        } else {
            &q_kinds
        },
        &[q_kinds.len().max(1) as i32],
    );
    let q_dense_rows_arr = Array::from_slice(
        if q_dense_rows.is_empty() {
            &[-1i32][..]
        } else {
            &q_dense_rows
        },
        &[q_dense_rows.len().max(1) as i32],
    );
    let q_sparse_offs_arr = Array::from_slice(&q_sparse_offs, &[q_sparse_offs.len() as i32]);
    let q_sparse_ids_arr = Array::from_slice(&q_sparse_ids, &[q_sparse_ids.len() as i32]);
    let q_sparse_w_arr = Array::from_slice(&q_sparse_w, &[q_sparse_w.len() as i32]);
    let u_arr = Array::from_slice(&uniforms, &[uniforms.len() as i32]);
    let stop_count = stop_tokens.len() as u32;
    let stop_arr = if stop_tokens.is_empty() {
        Array::from_slice(&[0i32], &[1])
    } else {
        Array::from_slice(stop_tokens, &[stop_tokens.len() as i32])
    };
    let meta = Array::from_slice(&[k as u32, vocab as u32, stop_count], &[3]);

    const SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = meta[0];
    uint vocab = meta[1];
    uint stop_count = meta[2];

    threadgroup float tg_sg[8];
    threadgroup int tg_nz[8];
    threadgroup int tg_hit[8];
    threadgroup float tg_scalar;
    threadgroup int tg_action;
    threadgroup int tg_accepted;
    threadgroup int tg_clen;

    if (tid == 0u) {
        tg_accepted = 0;
        tg_clen = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool draw_bonus = true;
    for (uint i = 0u; i < k; ++i) {
        if (tid == 0u) {
            int d = drafts[i];
            int qk = q_kinds[i];
            float p_d = (d >= 0 && uint(d) < vocab) ? p_probs[i * vocab + uint(d)] : 0.0f;
            float q_d = (d >= 0 && uint(d) < vocab)
                ? q_lookup_at(
                    qk, q_dense_rows[i], d, q_sparse_offs[i], q_sparse_offs[i + 1],
                    vocab, uint(d), q_dense, q_sparse_ids, q_sparse_w
                )
                : 0.0f;
            float accept_prob = (q_d > 0.0f) ? min(1.0f, p_d / q_d) : 1.0f;
            float u_acc = uniforms[2u * i];
            if (u_acc < accept_prob) {
                int clen = tg_clen;
                out[2 + clen] = d;
                tg_clen = clen + 1;
                tg_accepted += 1;
                bool is_stop = false;
                for (uint s = 0u; s < stop_count; ++s) {
                    if (stop_tokens[s] == d) {
                        is_stop = true;
                        break;
                    }
                }
                tg_action = is_stop ? 1 : 0;
            } else {
                tg_action = 2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int action = tg_action;
        if (action == 1) {
            draw_bonus = false;
            break;
        }
        if (action == 2) {
            draw_bonus = false;
            int d = drafts[i];
            int res = sample_residual_256(
                tid, lane, sg, vocab, p_probs, i * vocab, true,
                q_kinds[i], q_dense_rows[i], d, q_sparse_offs[i], q_sparse_offs[i + 1],
                q_dense, q_sparse_ids, q_sparse_w,
                uniforms[2u * i + 1u], d, tg_sg, tg_nz, tg_hit, &tg_scalar
            );
            if (tid == 0u) {
                int clen = tg_clen;
                out[2 + clen] = res;
                tg_clen = clen + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
    }
    if (draw_bonus) {
        int bonus = sample_residual_256(
            tid, lane, sg, vocab, p_probs, k * vocab, false,
            0, -1, 0, 0, 0, q_dense, q_sparse_ids, q_sparse_w,
            uniforms[2u * k], 0, tg_sg, tg_nz, tg_hit, &tg_scalar
        );
        if (tid == 0u) {
            int clen = tg_clen;
            out[2 + clen] = bonus;
            tg_clen = clen + 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out[0] = tg_accepted;
        out[1] = tg_clen;
    }
"#;

    thread_local! {
        static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
            const { std::cell::OnceCell::new() };
    }
    mlx_layers::exec_policy::prepare_retained_compilation_thread();
    let mut outputs = KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sc_speculative_verify_linear_v1",
                    &[
                        "p_probs",
                        "drafts",
                        "q_kinds",
                        "q_dense_rows",
                        "q_dense",
                        "q_sparse_offs",
                        "q_sparse_ids",
                        "q_sparse_w",
                        "uniforms",
                        "stop_tokens",
                        "meta",
                    ],
                    &["out"],
                    SOURCE,
                    VERIFY_METAL_HELPERS,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("verify_linear kernel: {e}")))?;
        Ok(kernel
            .apply()
            .inputs([
                &p_probs,
                &drafts_arr,
                &q_kinds_arr,
                &q_dense_rows_arr,
                &q_dense,
                &q_sparse_offs_arr,
                &q_sparse_ids_arr,
                &q_sparse_w_arr,
                &u_arr,
                &stop_arr,
                &meta,
            ])
            .output_shape([(k + 3) as i32], Dtype::Int32)
            .launch(
                "sc_speculative_verify_linear_v1",
                &[
                    &p_probs,
                    &drafts_arr,
                    &q_kinds_arr,
                    &q_dense_rows_arr,
                    &q_dense,
                    &q_sparse_offs_arr,
                    &q_sparse_ids_arr,
                    &q_sparse_w_arr,
                    &u_arr,
                    &stop_arr,
                    &meta,
                ],
                [256, 1, 1],
                [256, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    let out = outputs
        .pop()
        .ok_or_else(|| Error::Msg("verify_linear kernel returned no output".into()))?;
    let vals = read_i32_array(&out)?;
    let accepted = vals[0] as usize;
    let clen = vals[1] as usize;
    Ok((vals[2..2 + clen].to_vec(), accepted))
}

#[allow(clippy::too_many_arguments)]
fn verify_linear_cpu_fallback(
    reshaped: &Array,
    draft_ids: &[i32],
    draft_dists: &[DeviceDraftDist<'_>],
    base_history: &[i32],
    extra_refs: &[&[i32]],
    params: &SamplingParams,
    stop_tokens: &[i32],
    uniforms: &[f32],
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<(Vec<i32>, usize)> {
    let vocab = reshaped.shape()[1] as usize;
    let shaped = apply_mask_rep_pres_cpu(reshaped, base_history, extra_refs, params, masks)?;
    let p_probs = shape_probs_rows_device(&shaped, params)?;
    MlxExecPolicy::new().materialize(&p_probs)?;
    let p_flat = p_probs.as_slice::<f32>();
    note_host_read(p_flat.len());

    let mut q_host_rows: Vec<Vec<(i32, f32)>> = Vec::with_capacity(draft_ids.len());
    for (i, &d) in draft_ids.iter().enumerate() {
        let dist = match draft_dists.get(i) {
            Some(DeviceDraftDist::DeviceLogits(arr)) => {
                let r2 = arr.reshape(&[1, vocab as i32])?;
                let mut h = Vec::with_capacity(base_history.len() + i);
                h.extend_from_slice(base_history);
                h.extend_from_slice(&draft_ids[..i]);
                let m = masks.get(i).cloned().flatten();
                let s = apply_mask_rep_pres_cpu(&r2, &h, &[&[]], params, &[m])?;
                let qp = shape_probs_rows_device(&s, params)?;
                MlxExecPolicy::new().materialize(&qp)?;
                let qs = qp.as_slice::<f32>();
                note_host_read(qs.len());
                qs.iter()
                    .enumerate()
                    .filter(|&(_, &w)| w > 0.0)
                    .map(|(idx, &w)| (idx as i32, w))
                    .collect()
            }
            Some(DeviceDraftDist::Sparse(s)) | Some(DeviceDraftDist::DenseHost(s)) => s.to_vec(),
            _ => vec![(d, 1.0f32)],
        };
        q_host_rows.push(dist);
    }

    let mut committed = Vec::with_capacity(draft_ids.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in draft_ids.iter().enumerate() {
        let p_vec: Vec<(i32, f32)> = p_flat[i * vocab..(i + 1) * vocab]
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w > 0.0)
            .map(|(idx, &w)| (idx as i32, w))
            .collect();
        let outcome = accept_token(
            &p_vec,
            &q_host_rows[i],
            d,
            uniforms[2 * i],
            uniforms[2 * i + 1],
        );
        let tok = outcome.token();
        committed.push(tok);
        let acc = outcome.is_accepted();
        if acc {
            accepted += 1;
        }
        if !acc || stop_tokens.contains(&tok) {
            return Ok((committed, accepted));
        }
    }
    let bonus_row = &p_flat[draft_ids.len() * vocab..(draft_ids.len() + 1) * vocab];
    let bonus_vec: Vec<(i32, f32)> = bonus_row
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 0.0)
        .map(|(idx, &w)| (idx as i32, w))
        .collect();
    committed.push(sample_weighted(
        &bonus_vec,
        uniforms[2 * draft_ids.len()],
        0,
    ));
    Ok((committed, accepted))
}

/// Run exact tree speculative verification on the device over target `logits: [.., rows, vocab]`
/// with per-node packed constraint masks and repetition/presence penalties, reading back only
/// `O(rows)` integers.
#[allow(clippy::too_many_arguments)]
pub fn verify_tree_device(
    logits: &Array,
    tree: &DraftTree,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    stop_tokens: &[i32],
    rng: &mut impl TokenRng,
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<TreeWalk> {
    let rows = tree.rows();
    let vocab = *logits.shape().last().unwrap_or(&0) as usize;
    let reshaped = logits.reshape(&[rows as i32, vocab as i32])?;
    if extra_histories.len() != rows || masks.len() != rows {
        return Err(Error::Msg("verify_tree_device: row count mismatch".into()));
    }
    let is_stop = |t: i32| stop_tokens.contains(&t);

    if params.temperature <= 0.0 {
        let argmax =
            argmax_masked_rows_device(&reshaped, base_history, extra_histories, params, masks)?;
        return walk_tree(tree, is_stop, |row, children| {
            Ok::<_, Error>(core_llm::speculative::tree::greedy_tree_step(
                tree,
                children,
                argmax[row],
            ))
        });
    }

    let uniform_cap = rows + 2;
    let mut uniforms = Vec::with_capacity(uniform_cap);
    for _ in 0..uniform_cap {
        uniforms.push(rng.next_f32());
    }

    let stream = Stream::task_local_or_default();
    if !stream_is_gpu(&stream) {
        return verify_tree_cpu_fallback(
            &reshaped,
            tree,
            base_history,
            extra_histories,
            params,
            stop_tokens,
            &uniforms,
            masks,
        );
    }

    let shaped =
        apply_mask_rep_pres_device(&reshaped, base_history, extra_histories, params, masks)?;
    let p_probs = contiguous(&shape_probs_rows_device(&shaped, params)?.reshape(&[-1])?)?;

    let mut node_tokens = vec![0i32; rows];
    let mut q_kinds = vec![0i32; rows];
    let mut q_sparse_offs = vec![0i32; rows + 1];
    let mut q_sparse_ids: Vec<i32> = Vec::new();
    let mut q_sparse_w: Vec<f32> = Vec::new();
    for (idx, node) in tree.nodes().iter().enumerate() {
        let r = idx + 1;
        node_tokens[r] = node.token;
        if let Some(dist) = node.dist.as_deref() {
            let mut merged: HashMap<i32, f32> = HashMap::with_capacity(dist.len());
            for &(t, w) in dist {
                if w > 0.0 && usize::try_from(t).is_ok_and(|u| u < vocab) {
                    *merged.entry(t).or_insert(0.0) += w;
                }
            }
            let total: f32 = merged.values().copied().sum();
            if total > 0.0 && total.is_finite() {
                q_kinds[r] = 2;
                let mut pairs: Vec<(i32, f32)> =
                    merged.into_iter().map(|(t, w)| (t, w / total)).collect();
                pairs.sort_unstable_by_key(|&(t, _)| t);
                for (t, p) in pairs {
                    q_sparse_ids.push(t);
                    q_sparse_w.push(p);
                }
            }
        }
        q_sparse_offs[r + 1] = q_sparse_ids.len() as i32;
    }
    if q_sparse_ids.is_empty() {
        q_sparse_ids.push(0);
        q_sparse_w.push(0.0);
    }

    let mut child_offs = Vec::with_capacity(rows + 1);
    let mut child_ids = Vec::with_capacity(rows);
    child_offs.push(0i32);
    for r in 0..rows {
        for c in tree.children(r) {
            child_ids.push(c as i32);
        }
        child_offs.push(child_ids.len() as i32);
    }
    if child_ids.is_empty() {
        child_ids.push(0);
    }

    let node_tokens_arr = Array::from_slice(&node_tokens, &[rows as i32]);
    let child_offs_arr = Array::from_slice(&child_offs, &[child_offs.len() as i32]);
    let child_ids_arr = Array::from_slice(&child_ids, &[child_ids.len() as i32]);
    let q_kinds_arr = Array::from_slice(&q_kinds, &[rows as i32]);
    let q_dense_arr = Array::from_slice(&[0.0f32], &[1]);
    let q_sparse_offs_arr = Array::from_slice(&q_sparse_offs, &[q_sparse_offs.len() as i32]);
    let q_sparse_ids_arr = Array::from_slice(&q_sparse_ids, &[q_sparse_ids.len() as i32]);
    let q_sparse_w_arr = Array::from_slice(&q_sparse_w, &[q_sparse_w.len() as i32]);
    let u_arr = Array::from_slice(&uniforms, &[uniforms.len() as i32]);
    let stop_count = stop_tokens.len() as u32;
    let stop_arr = if stop_tokens.is_empty() {
        Array::from_slice(&[0i32], &[1])
    } else {
        Array::from_slice(stop_tokens, &[stop_tokens.len() as i32])
    };
    let meta = Array::from_slice(&[rows as u32, vocab as u32, stop_count], &[3]);

    const SOURCE: &str = r#"
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint vocab = meta[1];
    uint stop_count = meta[2];

    threadgroup float tg_sg[8];
    threadgroup int tg_nz[8];
    threadgroup int tg_hit[8];
    threadgroup float tg_scalar;
    threadgroup int tg_flag;
    threadgroup int tg_u_idx;
    threadgroup int tg_row;
    threadgroup int tg_plen;
    threadgroup int tg_clen;
    threadgroup int tg_accepted;

    if (tid == 0u) {
        out[3] = 0;
        tg_row = 0;
        tg_plen = 1;
        tg_clen = 0;
        tg_accepted = 0;
        tg_u_idx = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint plen_base = 3u;
    uint c_base = 3u + meta[0];

    for (;;) {
        int cur_row = tg_row;
        int first_nz_local = 0x7FFFFFFF;
        uint p_off = uint(cur_row) * vocab;
        for (uint c = tid; c < vocab; c += 256u) {
            float v = max(0.0f, p_probs[p_off + c]);
            scratch[c] = v;
            if (v > 0.0f && int(c) < first_nz_local) {
                first_nz_local = int(c);
            }
        }
        int sg_first = simd_min(first_nz_local);
        if (lane == 0u) tg_nz[sg] = sg_first;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int fallback_tok = 0x7FFFFFFF;
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_nz[s] < fallback_tok) fallback_tok = tg_nz[s];
        }
        if (fallback_tok == 0x7FFFFFFF) fallback_tok = 0;

        int c_start = child_offs[cur_row];
        int c_end = child_offs[cur_row + 1];
        if (c_start == c_end) {
            float u = uniforms[tg_u_idx];
            int bonus = sample_residual_256(
                tid, lane, sg, vocab, scratch, 0u, false,
                0, -1, 0, 0, 0, q_dense, q_sparse_ids, q_sparse_w,
                u, fallback_tok, tg_sg, tg_nz, tg_hit, &tg_scalar
            );
            if (tid == 0u) {
                out[c_base + uint(tg_clen)] = bonus;
                tg_clen += 1;
                tg_u_idx += 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }

        bool moved_child = false;
        bool stop_all = false;
        for (int ci = c_start; ci < c_end; ++ci) {
            int child = child_ids[ci];
            int tok = node_tokens[child];
            int qk_raw = q_kinds[child];
            int qs = q_sparse_offs[child];
            int qe = q_sparse_offs[child + 1];
            float p_t = (tok >= 0 && uint(tok) < vocab) ? scratch[tok] : 0.0f;
            float q_t = (qk_raw == 0)
                ? 1.0f
                : ((tok >= 0 && uint(tok) < vocab)
                    ? q_lookup_at(
                        qk_raw, -1, tok, qs, qe, vocab, uint(tok), q_dense, q_sparse_ids, q_sparse_w
                    )
                    : 0.0f);
            int qk_eff = qk_raw;
            if (q_t <= 0.0f) {
                qk_eff = 0;
                q_t = 1.0f;
            }
            if (tid == 0u) {
                float u_acc = uniforms[tg_u_idx];
                tg_u_idx += 1;
                float accept_prob = min(1.0f, p_t / q_t);
                if (u_acc < accept_prob) {
                    out[plen_base + uint(tg_plen)] = child;
                    tg_plen += 1;
                    out[c_base + uint(tg_clen)] = tok;
                    tg_clen += 1;
                    tg_accepted += 1;
                    tg_row = child;
                    bool is_stop = false;
                    for (uint s = 0u; s < stop_count; ++s) {
                        if (stop_tokens[s] == tok) {
                            is_stop = true;
                            break;
                        }
                    }
                    tg_flag = is_stop ? 2 : 1;
                } else {
                    tg_flag = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int flag = tg_flag;
            if (flag == 1) {
                moved_child = true;
                break;
            }
            if (flag == 2) {
                moved_child = true;
                stop_all = true;
                break;
            }

            // Rejected child: subtract q_eff from scratch and renormalize if positive mass left.
            float sum_loc = 0.0f;
            float comp_loc = 0.0f;
            for (uint c = tid; c < vocab; c += 256u) {
                float qv = q_lookup_at(
                    qk_eff, -1, tok, qs, qe, vocab, c, q_dense, q_sparse_ids, q_sparse_w
                );
                float nv = max(0.0f, scratch[c] - qv);
                float t = sum_loc + nv;
                comp_loc += (abs(sum_loc) >= abs(nv)) ? ((sum_loc - t) + nv) : ((nv - t) + sum_loc);
                sum_loc = t;
            }
            float sg_nsum = simd_sum(sum_loc + comp_loc);
            if (lane == 0u) tg_sg[sg] = sg_nsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float ns = 0.0f;
                for (uint s = 0u; s < 8u; ++s) ns += tg_sg[s];
                tg_scalar = ns;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_scalar > 0.0f && isfinite(tg_scalar)) {
                float inv = 1.0f / tg_scalar;
                int next_nz = 0x7FFFFFFF;
                for (uint c = tid; c < vocab; c += 256u) {
                    float qv = q_lookup_at(
                        qk_eff, -1, tok, qs, qe, vocab, c, q_dense, q_sparse_ids, q_sparse_w
                    );
                    float nv = max(0.0f, scratch[c] - qv) * inv;
                    scratch[c] = nv;
                    if (nv > 0.0f && int(c) < next_nz) next_nz = int(c);
                }
                int sg_nnz = simd_min(next_nz);
                if (lane == 0u) tg_nz[sg] = sg_nnz;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int nfb = 0x7FFFFFFF;
                for (uint s = 0u; s < 8u; ++s) {
                    if (tg_nz[s] < nfb) nfb = tg_nz[s];
                }
                fallback_tok = (nfb == 0x7FFFFFFF) ? 0 : nfb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (stop_all) {
            break;
        }
        if (!moved_child) {
            float u_res = uniforms[tg_u_idx];
            int drawn = sample_residual_256(
                tid, lane, sg, vocab, scratch, 0u, false,
                0, -1, 0, 0, 0, q_dense, q_sparse_ids, q_sparse_w,
                u_res, fallback_tok, tg_sg, tg_nz, tg_hit, &tg_scalar
            );
            if (tid == 0u) {
                out[c_base + uint(tg_clen)] = drawn;
                tg_clen += 1;
                tg_u_idx += 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }
    }
    if (tid == 0u) {
        out[0] = tg_accepted;
        out[1] = tg_plen;
        out[2] = tg_clen;
    }
"#;

    thread_local! {
        static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
            const { std::cell::OnceCell::new() };
    }
    mlx_layers::exec_policy::prepare_retained_compilation_thread();
    let mut outputs = KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sc_speculative_verify_tree_v1",
                    &[
                        "p_probs",
                        "node_tokens",
                        "child_offs",
                        "child_ids",
                        "q_kinds",
                        "q_dense",
                        "q_sparse_offs",
                        "q_sparse_ids",
                        "q_sparse_w",
                        "uniforms",
                        "stop_tokens",
                        "meta",
                    ],
                    &["out", "scratch"],
                    SOURCE,
                    VERIFY_METAL_HELPERS,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("verify_tree kernel: {e}")))?;
        Ok(kernel
            .apply()
            .inputs([
                &p_probs,
                &node_tokens_arr,
                &child_offs_arr,
                &child_ids_arr,
                &q_kinds_arr,
                &q_dense_arr,
                &q_sparse_offs_arr,
                &q_sparse_ids_arr,
                &q_sparse_w_arr,
                &u_arr,
                &stop_arr,
                &meta,
            ])
            .output_shape([(3 + 2 * rows) as i32], Dtype::Int32)
            .output_shape([vocab as i32], Dtype::Float32)
            .launch(
                "sc_speculative_verify_tree_v1",
                &[
                    &p_probs,
                    &node_tokens_arr,
                    &child_offs_arr,
                    &child_ids_arr,
                    &q_kinds_arr,
                    &q_dense_arr,
                    &q_sparse_offs_arr,
                    &q_sparse_ids_arr,
                    &q_sparse_w_arr,
                    &u_arr,
                    &stop_arr,
                    &meta,
                ],
                [256, 1, 1],
                [256, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    // outputs is [out, scratch]
    let out = outputs.remove(0);
    let vals = read_i32_array(&out)?;
    let accepted = vals[0] as usize;
    let plen = vals[1] as usize;
    let clen = vals[2] as usize;
    let path: Vec<usize> = vals[3..3 + plen].iter().map(|&r| r as usize).collect();
    let committed = vals[3 + rows..3 + rows + clen].to_vec();
    Ok(TreeWalk {
        path,
        committed,
        accepted,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_tree_cpu_fallback(
    reshaped: &Array,
    tree: &DraftTree,
    base_history: &[i32],
    extra_histories: &[&[i32]],
    params: &SamplingParams,
    stop_tokens: &[i32],
    uniforms: &[f32],
    masks: &[Option<PackedMaskSlice<'_>>],
) -> Result<TreeWalk> {
    let vocab = reshaped.shape()[1] as usize;
    let shaped = apply_mask_rep_pres_cpu(reshaped, base_history, extra_histories, params, masks)?;
    let p_probs = shape_probs_rows_device(&shaped, params)?;
    MlxExecPolicy::new().materialize(&p_probs)?;
    let p_flat = p_probs.as_slice::<f32>();
    note_host_read(p_flat.len());
    let mut u_idx = 0usize;
    let is_stop = |t: i32| stop_tokens.contains(&t);
    walk_tree(tree, is_stop, |row, children| -> Result<TreeStep> {
        let p_vec: Vec<(i32, f32)> = p_flat[row * vocab..(row + 1) * vocab]
            .iter()
            .enumerate()
            .filter(|&(_, &w)| w > 0.0)
            .map(|(idx, &w)| (idx as i32, w))
            .collect();
        Ok(core_llm::speculative::tree::sampled_tree_step(
            tree,
            &p_vec,
            children,
            &mut || {
                let u = uniforms[u_idx];
                u_idx += 1;
                u
            },
        ))
    })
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
/// dense logits row. Returns `(chosen, dist_opt)` consuming at most one draw from `uniform_fn`.
pub fn sample_sparse_candidates(
    candidates: &[i32],
    scores: &[f32],
    width: usize,
    history: &[i32],
    params: &SamplingParams,
    uniform_fn: &mut impl FnMut() -> f32,
    allowed: Option<&[bool]>,
) -> Option<SparseSampleResult> {
    let entries = sparse_penalized_candidates(candidates, scores, width, history, params, allowed);
    if entries.is_empty() {
        return None;
    }
    if params.temperature <= 0.0 {
        return Some((sparse_argmax(&entries), None));
    }
    if degenerate_temperature(params.temperature) || entries.iter().any(|x| x.1.is_nan()) {
        let _ = uniform_fn();
        return Some((
            sparse_argmax(&entries),
            Some(vec![(sparse_argmax(&entries), 1.0)]),
        ));
    }
    let weights = sparse_nucleus_weights(&entries, params);
    let total: f32 = weights.iter().map(|x| x.1).sum();
    if weights.is_empty() || !(total > 0.0 && total.is_finite()) {
        let _ = uniform_fn();
        return Some((
            sparse_argmax(&entries),
            Some(vec![(sparse_argmax(&entries), 1.0)]),
        ));
    }
    let mut target = uniform_fn() * total;
    for &(i, w) in &weights {
        target -= w;
        if target <= 0.0 {
            return Some((i, Some(weights)));
        }
    }
    let chosen = weights.last().map(|x| x.0).unwrap_or(0);
    Some((chosen, Some(weights)))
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
/// `top_p * total`, always keeping at least one. Equivalent to a descending sort + prefix for
/// distinct weights (the references verify this against a full sort); ties break to lower index.
/// The mass is accumulated in f64 (sc-24133, matching `candle-llm`'s `nucleus_select`): an f32
/// running sum over a wide vocabulary drifts by more than a tail token's weight and moved the
/// nucleus boundary by rounding alone, so knife-edge boundaries may differ from the f32 mlx-gen
/// references by one token.
fn nucleus_select(weights: &[(usize, f32)], top_p: f32) -> Vec<(usize, f32)> {
    let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
    let threshold = f64::from(top_p.max(0.0)) * total;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(v: &[f32]) -> Array {
        Array::from_slice(v, &[1, v.len() as i32])
    }

    #[test]
    fn splitmix64_matches_known_sequence() {
        // SplitMix64(0) reference outputs (standard constants).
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
    fn argmax_ties_break_to_lowest_index() {
        assert_eq!(argmax_host(&[1.0, 5.0, 5.0, 2.0]), 1);
    }

    /// MLX's `argmax` keeps the first maximum on the device too — across the threadgroups a wide
    /// row is reduced over — so the device, rows and host paths agree on an exact tie.
    #[test]
    fn device_argmax_ties_break_to_lowest_index() {
        let vocab = 1usize << 17;
        for maxima in [
            &[70_000usize, 5, 131_000][..],
            &[131_071, 64_000][..],
            &[3, 4][..],
        ] {
            let mut row = vec![0.25f32; vocab];
            for &i in maxima {
                row[i] = 7.5;
            }
            let lowest = *maxima.iter().min().unwrap() as i32;
            assert_eq!(argmax_host(&row), lowest);
            assert_eq!(argmax_device(&logits(&row)).unwrap(), lowest);
            let mut two = row.clone();
            two.extend_from_slice(&row);
            let rows = Array::from_slice(&two, &[1, 2, vocab as i32]);
            assert_eq!(argmax_rows_device(&rows).unwrap(), vec![lowest, lowest]);
        }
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
    fn top_p_restricts_to_nucleus() {
        // One token dominates; top_p just above it keeps essentially only that token.
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            ..Default::default()
        };
        let l = logits(&[10.0, 0.0, 0.0, 0.0]);
        let mut rng = SplitMix64::new(7);
        for _ in 0..50 {
            let t = sample(&l, &[], &params, &mut rng, None).unwrap();
            assert_eq!(t, 0);
        }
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

    /// A constrained row whose mask allows nothing is a typed error from every sampling entry
    /// point — greedy, stochastic and the speculative acceptance target — never the old silent
    /// fallback to id 0 (a forbidden token). An allowed id past the row does not count.
    #[test]
    fn a_fully_masked_row_is_a_named_error() {
        let l = logits(&[0.1, 0.2, 9.0, 0.3]);
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..Default::default()
        };
        for mask in [
            &[false; 4][..],
            &[false, false, false, false, true][..],
            &[][..],
        ] {
            for params in [SamplingParams::default(), stochastic] {
                let mut rng = SplitMix64::new(0);
                let err = sample_with_path(&l, &[], &params, &mut rng, Some(mask)).unwrap_err();
                assert!(
                    matches!(err, Error::NoAllowedToken { vocab: 4 }),
                    "{mask:?} {params:?}: {err}"
                );
                let err = acceptance_target(&l, &[], &params, Some(mask)).unwrap_err();
                assert!(
                    matches!(err, Error::NoAllowedToken { vocab: 4 }),
                    "{mask:?} {params:?}: {err}"
                );
            }
        }
        // One allowed id is enough.
        let mut rng = SplitMix64::new(0);
        let mask = [false, false, false, true];
        let t = sample(&l, &[], &SamplingParams::default(), &mut rng, Some(&mask)).unwrap();
        assert_eq!(t, 3);
    }

    /// The reported path is the branch that ran: the on-device argmax only for a plain greedy,
    /// unconstrained draw; otherwise the host, with the reason the row came there.
    /// sc-24446 (E5): with the device sampler switched off (`MLX_LLM_DEVICE_SAMPLER`; here its
    /// thread-scoped layer) a request that would draw on the device takes the host reference.
    #[test]
    fn the_device_sampler_switch_off_routes_to_the_host_reference() {
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..Default::default()
        };
        for params in [SamplingParams::default(), stochastic] {
            assert_eq!(sampler_path(&params, false), SamplerPath::Device);
            let off =
                crate::switches::DEVICE_SAMPLER.scoped(false, || sampler_path(&params, false));
            assert_eq!(off, SamplerPath::Host(HostSampleReason::Reference));
        }
    }

    #[test]
    fn sample_with_path_reports_the_branch_that_ran() {
        let l = logits(&[0.1, 0.2, 9.0, 0.3]);
        let mut rng = SplitMix64::new(0);
        let greedy = SamplingParams::default();
        let penalized = SamplingParams {
            presence_penalty: 0.5,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..Default::default()
        };
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..Default::default()
        };
        let degenerate = SamplingParams {
            temperature: 1e-39,
            ..Default::default()
        };
        let mask = [true; 4];
        for (params, allowed, path) in [
            (greedy, None, SamplerPath::Device),
            (stochastic, None, SamplerPath::Device),
            (
                degenerate,
                None,
                SamplerPath::Host(HostSampleReason::DegenerateTemperature),
            ),
            (greedy, Some(&mask[..]), SamplerPath::Device),
            (penalized, None, SamplerPath::Device),
            (stochastic, Some(&mask[..]), SamplerPath::Device),
        ] {
            let (token, got) = sample_with_path(&l, &[], &params, &mut rng, allowed).unwrap();
            assert_eq!(got, path, "{params:?} {allowed:?}");
            assert_eq!(sampler_path(&params, allowed.is_some()), path);
            // A device draw is returned unread; a host draw is already on the host.
            assert_eq!(token.is_device(), path == SamplerPath::Device, "{params:?}");
        }
        for t in [f32::INFINITY, f32::NAN] {
            let params = SamplingParams {
                temperature: t,
                ..Default::default()
            };
            assert_eq!(
                sampler_path(&params, false),
                SamplerPath::Host(HostSampleReason::DegenerateTemperature)
            );
        }
    }

    /// The host walk the device rule reproduces: the reference's shaped weights, walked in
    /// vocabulary order, the first id whose running mass exceeds `u` of the total — with the
    /// running mass at the chosen boundary, so a caller can skip rounding knife-edges.
    fn index_order_reference(v: &[f32], params: &SamplingParams, u: f32) -> (i32, f64) {
        let mut weights = nucleus_weights(v, params);
        weights.sort_unstable_by_key(|x| x.0);
        let total: f64 = weights.iter().map(|x| f64::from(x.1)).sum();
        let target = f64::from(u) * total;
        let mut cum = 0.0f64;
        for (i, w) in &weights {
            cum += f64::from(*w);
            if cum > target {
                return (
                    *i as i32,
                    ((cum - target).min(target - (cum - f64::from(*w)))) / total,
                );
            }
        }
        unreachable!("u < 1 always lands inside the mass")
    }

    fn device_draw(v: &[f32], params: &SamplingParams, u: f32) -> i32 {
        let before = host_transfers();
        let id = SampledToken::Device(sample_device(&logits(v), params, u).unwrap())
            .resolve()
            .unwrap();
        // Only the chosen id crossed to the host.
        assert_eq!(
            host_transfers().since(before),
            HostTransfers {
                reads: 1,
                elements: 1
            }
        );
        id
    }

    const ROW: [f32; 12] = [
        1.3, -0.4, 2.1, 0.7, 2.0, -1.5, 0.2, 1.9, 0.9, -0.1, 1.1, 0.4,
    ];

    fn knob_sets() -> Vec<SamplingParams> {
        let with = |temperature, top_p, top_k| SamplingParams {
            temperature,
            top_p,
            top_k,
            ..Default::default()
        };
        vec![
            with(0.7, 0.9, 0),
            with(1.0, 1.0, 0),
            with(0.8, 1.0, 5),
            with(1.3, 0.75, 7),
            with(0.5, 0.0, 0),
        ]
    }

    /// The device rule is the index-order inverse CDF over the reference's kept weights: for every
    /// knob set and a sweep of uniforms, the device id equals the host walk's (rounding
    /// knife-edges excepted), and never falls outside the reference's kept set.
    #[test]
    fn the_device_draw_is_the_index_order_walk_over_the_reference_weights() {
        for params in knob_sets() {
            let kept: Vec<i32> = shaped_candidates(&logits(&ROW), &[], &params, None)
                .unwrap()
                .into_iter()
                .map(|x| x.0)
                .collect();
            for i in 0..200 {
                let u = (i as f32 + 0.5) / 200.0;
                let got = device_draw(&ROW, &params, u);
                assert!(
                    kept.contains(&got),
                    "{params:?} u={u}: {got} not kept {kept:?}"
                );
                let (want, margin) = index_order_reference(&ROW, &params, u);
                if margin > 1e-5 {
                    assert_eq!(got, want, "{params:?} u={u}");
                }
            }
        }
    }

    /// AC2: over many seeds, the device sampler's draws follow the host sampler's distribution
    /// (chi-square against the reference's normalised shaped weights), for temperature 0.7 /
    /// top-p 0.9 and the other knob sets.
    #[test]
    fn device_draws_match_the_host_distribution_chi_square() {
        let n = 6_000u64;
        for params in knob_sets() {
            let reference = shaped_candidates(&logits(&ROW), &[], &params, None).unwrap();
            let total: f64 = reference.iter().map(|x| f64::from(x.1)).sum();
            let mut counts = vec![0u64; ROW.len()];
            for seed in 0..n {
                let mut rng = SplitMix64::new(0x2443_9000 + seed);
                let (token, path) =
                    sample_with_path(&logits(&ROW), &[], &params, &mut rng, None).unwrap();
                assert_eq!(path, SamplerPath::Device);
                counts[token.resolve().unwrap() as usize] += 1;
            }
            let mut chi2 = 0.0f64;
            for &(t, w) in &reference {
                let expected = n as f64 * f64::from(w) / total;
                chi2 += (counts[t as usize] as f64 - expected).powi(2) / expected;
            }
            let outside: u64 = (0..ROW.len())
                .filter(|t| !reference.iter().any(|x| x.0 as usize == *t))
                .map(|t| counts[t])
                .sum();
            assert_eq!(
                outside, 0,
                "{params:?}: drew outside the kept set {counts:?}"
            );
            // 99.9 % chi-square critical values by degrees of freedom (kept - 1).
            const CRITICAL: [f64; 12] = [
                0.0, 10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88, 29.59, 31.26,
            ];
            let df = reference.len() - 1;
            assert!(
                chi2 < CRITICAL[df] || df == 0,
                "{params:?}: chi-square {chi2:.2} (df {df}) over {counts:?}"
            );
        }
    }

    /// One seed, one token: a permissive constraint (host path) draws exactly what the device
    /// draws for every uniform (knife-edges excepted), so a constraint that forbids nothing never
    /// changes a seeded run.
    #[test]
    fn the_host_path_draws_the_device_token_for_the_same_uniform() {
        let allow = [true; ROW.len()];
        for params in knob_sets() {
            for i in 0..100 {
                let u = (i as f32 + 0.37) / 100.0;
                let (want, margin) = index_order_reference(&ROW, &params, u);
                let host = sample_host_index_order(
                    &logits(&ROW),
                    &[],
                    &params,
                    &mut Fixed(u),
                    Some(&allow),
                )
                .unwrap();
                assert_eq!(host, want, "{params:?} u={u}");
                if margin > 1e-5 {
                    assert_eq!(device_draw(&ROW, &params, u), host, "{params:?} u={u}");
                }
            }
        }
    }

    /// A [`TokenRng`] that always returns one uniform.
    struct Fixed(f32);

    impl TokenRng for Fixed {
        fn next_f32(&mut self) -> f32 {
            self.0
        }
    }

    /// Degenerate rows fall back to the argmax on the device, as the reference does, and top-p 0
    /// keeps only the heaviest id.
    #[test]
    fn a_degenerate_device_row_falls_back_to_the_argmax() {
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.8,
            ..Default::default()
        };
        let pos_inf = [0.1, f32::INFINITY, 0.3, 0.2];
        assert_eq!(device_draw(&pos_inf, &params, 0.3), 1);
        let greedy_nucleus = SamplingParams {
            temperature: 0.9,
            top_p: 0.0,
            ..Default::default()
        };
        for u in [0.0, 0.5, 0.999] {
            assert_eq!(device_draw(&ROW, &greedy_nucleus, u), 2);
        }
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
        // Host-only (no MLX array), so it needs no Metal device.
        let params = SamplingParams {
            repetition_penalty: 2.0,
            repetition_context: 8,
            ..Default::default()
        };
        let mut row = vec![4.0, -2.0, 3.0];
        penalize_host(&mut row, &[0, 0, 0, 1, 1], &params, None);
        assert_eq!(row, vec![2.0, -4.0, 3.0]);
    }

    #[test]
    fn presence_penalty_applies_once_to_every_seen_token() {
        let params = SamplingParams {
            temperature: 0.0,
            presence_penalty: 0.75,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..Default::default()
        };
        let l = logits(&[2.0, 1.5, 0.5]);
        let mut rng = SplitMix64::new(0);
        assert_eq!(sample(&l, &[0], &params, &mut rng, None).unwrap(), 1);
        assert_eq!(
            sample(&l, &[0, 0, 0], &params, &mut rng, None).unwrap(),
            1,
            "repeat count must not multiply a presence penalty"
        );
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
        assert_eq!(shape(&[0, 0, 1], &params), vec![2.0, 1.5, 2.0]);
        params.repetition_penalty = 1.0;
        params.presence_penalty_generated_only = false;
        assert_eq!(shape(&[0, 0, 1], &params), vec![2.5, 1.5, 2.0]);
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
    fn repetition_transform_precedes_additive_presence_penalty() {
        let params = SamplingParams {
            temperature: 0.0,
            presence_penalty: 0.75,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            repetition_penalty: 2.0,
            repetition_context: 1,
            ..Default::default()
        };
        // Repetition-first transforms token 0 from 2.0 -> 1.0, then presence subtracts to 0.25,
        // so token 1 wins at 0.5. Additive-first would produce (2.0 - 0.75) / 2 = 0.625 and
        // incorrectly keep token 0.
        let l = logits(&[2.0, 0.5]);
        let mut rng = SplitMix64::new(0);
        assert_eq!(sample(&l, &[0], &params, &mut rng, None).unwrap(), 1);
    }

    #[test]
    fn nucleus_matches_full_sort_for_distinct_weights() {
        // Cross-check the heap nucleus against a brute-force descending sort + prefix.
        let weights: Vec<(usize, f32)> = vec![(0, 0.05), (1, 0.4), (2, 0.25), (3, 0.2), (4, 0.1)];
        for &top_p in &[0.3f32, 0.5, 0.7, 0.9, 0.99] {
            let got = nucleus_select(&weights, top_p);
            let mut sorted = weights.clone();
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            let total: f32 = weights.iter().map(|x| x.1).sum();
            let threshold = top_p * total;
            let mut expected = Vec::new();
            let mut cum = 0.0;
            for &(i, w) in &sorted {
                expected.push((i, w));
                cum += w;
                if cum >= threshold {
                    break;
                }
            }
            let gi: Vec<usize> = got.iter().map(|x| x.0).collect();
            let ei: Vec<usize> = expected.iter().map(|x| x.0).collect();
            assert_eq!(gi, ei, "top_p={top_p}");
        }
    }

    /// The heaviest weight always bounds the top-p floor, even when the nucleus is empty
    /// (`top_p = 0`): the floor is the maximum weight, so every token tied at the maximum stays
    /// kept (the documented threshold-tie rule) and the uniform picks among them.
    #[test]
    fn an_empty_nucleus_keeps_every_token_tied_at_the_maximum() {
        let row = [2.0, 0.1, 2.0, -1.0];
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.0,
            ..Default::default()
        };
        assert_eq!(device_draw(&row, &params, 0.25), 0);
        assert_eq!(device_draw(&row, &params, 0.75), 2);
    }

    /// SW-7690: the device keeps a token tied with the last one top-p or top-k needs. The host rule
    /// keeps the lower id only. The logits are the largest of a sampled Glimmer row.
    #[test]
    fn a_tie_at_the_cut_stays_on_the_device_and_not_on_the_host() {
        let nucleus = [
            15.192174, 13.54144, 13.326188, 17.586636, 15.150541, 13.54144, 13.64695,
        ];
        let params = |top_k, top_p| SamplingParams {
            temperature: 1.0,
            top_k,
            top_p,
            ..Default::default()
        };
        for (row, params, device, host) in [
            (
                &nucleus[..],
                params(0, 0.97),
                vec![0, 1, 3, 4, 5, 6],
                vec![0, 1, 3, 4, 6],
            ),
            (
                &[1.0, 0.0, 0.0, -1.0][..],
                params(2, 1.0),
                vec![0, 1, 2],
                vec![0, 1],
            ),
        ] {
            let probs = mlx_rs::with_new_default_stream(Stream::cpu(), || {
                let row = logits(row).reshape(&[1, -1]).unwrap();
                shape_probs_rows_device(&row, &params).unwrap()
            });
            let probs = probs.as_slice::<f32>();
            let kept: Vec<_> = (0..row.len()).filter(|&i| probs[i] > 0.0).collect();
            assert_eq!(kept, device);
            let mut kept: Vec<_> = nucleus_weights(row, &params).iter().map(|w| w.0).collect();
            kept.sort_unstable();
            assert_eq!(kept, host);
        }
    }

    /// The device draw builds nothing vocab-sized on the host: every per-draw array is derived on
    /// the device from the logits (only scalar knobs and the uniform cross host→device). A source
    /// scan, since MLX exposes no upload counter.
    #[test]
    fn the_device_draw_uploads_no_host_built_array() {
        let src = include_str!("sampler.rs");
        let start = src.find("pub fn sample_device(").expect("sample_device");
        let body = &src[start..];
        let body = &body[..body.find("\n}\n").expect("end of sample_device")];
        for host_built in ["from_slice", "from_iter", "collect", "vec!", "Vec<"] {
            assert!(
                !body.contains(host_built),
                "sample_device builds a host array per draw (`{host_built}`)"
            );
        }
    }

    #[test]
    fn packed_mask_rep_and_pres_on_device_match_host_distribution_chi_square() {
        let params = SamplingParams {
            temperature: 0.4,
            top_p: 0.9,
            top_k: 10,
            repetition_penalty: 1.35,
            repetition_context: 16,
            presence_penalty: 0.55,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        };
        let vocab = 128usize;
        let row_vec: Vec<f32> = (0..vocab)
            .map(|i| 2.0 * (i as f32 * 0.41).sin() + if i % 19 == 3 { 2.5 } else { -1.0 })
            .collect();
        let history = vec![3i32, 3, 22, 41];
        let mut allow = vec![false; vocab];
        for i in (0..vocab).step_by(2) {
            allow[i] = true;
        }
        allow[3] = true;
        let words = core_llm::pack_allow_mask(&allow);
        let any = core_llm::mask_has_any_allowed(&words, vocab);

        let l_f32 = Array::from_slice(&row_vec, &[1, vocab as i32]);
        let l_bf16 = l_f32.as_dtype(Dtype::Bfloat16).unwrap();
        let ref_cand = shaped_candidates(&l_bf16, &history, &params, Some(&allow)).unwrap();
        let total: f64 = ref_cand.iter().map(|x| f64::from(x.1)).sum();

        let n = 4_000u64;
        let mut counts = vec![0u64; vocab];
        let before = host_transfers();
        for seed in 0..n {
            let mut rng = SplitMix64::new(0x7356_0000 + seed);
            let (tok, path) = sample_with_packed_mask(
                &l_bf16,
                &history,
                &params,
                &mut rng,
                Some(PackedMaskSlice {
                    words: Cow::Borrowed(&words),
                    cache_id: Some(0xABCD),
                    any_allowed: any,
                }),
            )
            .unwrap();
            assert_eq!(path, SamplerPath::Device);
            assert!(tok.is_device());
            let id = tok.resolve().unwrap();
            assert!(allow[id as usize], "forbid id {id} drawn");
            counts[id as usize] += 1;
        }
        let moved = host_transfers().since(before);
        assert_eq!(moved.elements, n, "only 1 token id per draw moved to host");

        let mut chi2 = 0.0f64;
        let mut df = 0usize;
        for &(t, w) in &ref_cand {
            let expected = n as f64 * f64::from(w) / total;
            if expected >= 5.0 {
                chi2 += (counts[t as usize] as f64 - expected).powi(2) / expected;
                df += 1;
            }
        }
        if df > 1 {
            // Generous 99.9% upper tail across <= 10 bins
            assert!(chi2 < 35.0, "chi2={chi2:.2} over {df} bins");
        }

        // All-zero packed mask -> Error::NoAllowedToken cleanly.
        let empty_words = vec![0u32; vocab.div_ceil(32)];
        let err = sample_with_packed_mask(
            &l_bf16,
            &history,
            &params,
            &mut SplitMix64::new(1),
            Some(PackedMaskSlice {
                words: Cow::Borrowed(&empty_words),
                cache_id: None,
                any_allowed: false,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, Error::NoAllowedToken { vocab: 128 }));
    }

    #[test]
    fn verify_linear_device_preserves_target_distribution_chi_square() {
        let vocab = 10usize;
        let params = SamplingParams {
            temperature: 0.4,
            top_p: 0.9,
            repetition_penalty: 1.3,
            repetition_context: 8,
            presence_penalty: 0.45,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..Default::default()
        };
        let r0 = vec![1.0, 2.3, 0.2, 1.8, -0.4, 1.1, 0.0, 2.0, -0.8, 0.6];
        let r1 = vec![0.4, -0.2, 2.5, 0.9, 1.5, 0.1, -0.3, 0.7, 1.2, -0.5];
        let mut both = r0.clone();
        both.extend_from_slice(&r1);
        let logits_arr = Array::from_slice(&both, &[1, 2, vocab as i32]);
        let allow0: Vec<bool> = (0..vocab).map(|i| i != 1).collect();
        let allow1 = vec![true; vocab];
        let w0 = core_llm::pack_allow_mask(&allow0);
        let w1 = core_llm::pack_allow_mask(&allow1);
        let m0 = PackedMaskSlice {
            words: Cow::Borrowed(&w0),
            cache_id: Some(11),
            any_allowed: true,
        };
        let m1 = PackedMaskSlice {
            words: Cow::Borrowed(&w1),
            cache_id: Some(12),
            any_allowed: true,
        };
        let history = [3i32, 7];

        let host0 = Array::from_slice(&r0, &[1, vocab as i32]);
        let target0 = shaped_candidates(&host0, &history, &params, Some(&allow0)).unwrap();
        let total0: f64 = target0.iter().map(|x| f64::from(x.1)).sum();

        let sparse_q = vec![(0, 0.25f32), (2, 0.15), (3, 0.35), (7, 0.25)];
        let q_logits_vec: Vec<f32> = vec![
            0.25f32.ln(),
            -50.0,
            0.15f32.ln(),
            0.35f32.ln(),
            -50.0,
            -50.0,
            -50.0,
            0.25f32.ln(),
            -50.0,
            -50.0,
        ];
        let q_logits_arr = Array::from_slice(&q_logits_vec, &[1, vocab as i32]);
        let q_from_logits_shaped =
            shaped_candidates(&q_logits_arr, &history, &params, Some(&allow0)).unwrap();

        let n = 4_000usize;
        for kind in ["point_mass", "sparse", "device_logits"] {
            let mut rng = SplitMix64::new(0x5555);
            let mut counts = vec![0u64; vocab];
            for _ in 0..n {
                let d = match kind {
                    "point_mass" => 2,
                    "sparse" => sample_weighted(&sparse_q, rng.next_f32(), 0),
                    _ => sample_weighted(&q_from_logits_shaped, rng.next_f32(), 0),
                };
                let (committed, _) = match kind {
                    "point_mass" => verify_linear_device(
                        &logits_arr,
                        &[d],
                        &[DeviceDraftDist::PointMass],
                        &history,
                        &params,
                        &[],
                        &mut rng,
                        &[Some(m0.clone()), Some(m1.clone())],
                    )
                    .unwrap(),
                    "sparse" => verify_linear_device(
                        &logits_arr,
                        &[d],
                        &[DeviceDraftDist::Sparse(&sparse_q)],
                        &history,
                        &params,
                        &[],
                        &mut rng,
                        &[Some(m0.clone()), Some(m1.clone())],
                    )
                    .unwrap(),
                    _ => verify_linear_device(
                        &logits_arr,
                        &[d],
                        &[DeviceDraftDist::DeviceLogits(&q_logits_arr)],
                        &history,
                        &params,
                        &[],
                        &mut rng,
                        &[Some(m0.clone()), Some(m1.clone())],
                    )
                    .unwrap(),
                };
                assert!(allow0[committed[0] as usize], "{kind} violated mask");
                counts[committed[0] as usize] += 1;
            }
            let mut chi2 = 0.0f64;
            let mut df = 0usize;
            for &(t, w) in &target0 {
                let expected = n as f64 * f64::from(w) / total0;
                if expected >= 5.0 {
                    chi2 += (counts[t as usize] as f64 - expected).powi(2) / expected;
                    df += 1;
                }
            }
            assert!(
                df <= 1 || chi2 < 35.0,
                "{kind}: chi2={chi2:.2} over {df} bins: {counts:?}"
            );
        }
    }

    #[test]
    fn verify_tree_device_preserves_target_distribution_chi_square() {
        let vocab = 6usize;
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            repetition_penalty: 1.2,
            repetition_context: 8,
            ..Default::default()
        };
        let anchor_row = vec![1.0f32, 2.0, 0.4, 1.5, -0.3, 0.9];
        let bonus_row = vec![0.1f32, 0.2, 2.5, 0.3, 0.4, 0.5];
        let mut all_rows = anchor_row.clone();
        all_rows.extend_from_slice(&bonus_row);
        all_rows.extend_from_slice(&bonus_row);
        let logits_arr = Array::from_slice(&all_rows, &[1, 3, vocab as i32]);

        let history = [0i32];
        let host0 = Array::from_slice(&anchor_row, &[1, vocab as i32]);
        let target0 = shaped_candidates(&host0, &history, &params, None).unwrap();
        let total0: f64 = target0.iter().map(|x| f64::from(x.1)).sum();

        let q = vec![(1i32, 0.5f32), (3, 0.3), (5, 0.2)];
        let allow_all = vec![true; vocab];
        let w_all = core_llm::pack_allow_mask(&allow_all);
        let m_all = PackedMaskSlice {
            words: Cow::Borrowed(&w_all),
            cache_id: Some(777),
            any_allowed: true,
        };
        let extra_histories: Vec<&[i32]> = vec![&[], &[1], &[3]];
        let masks = vec![Some(m_all.clone()), Some(m_all.clone()), Some(m_all)];

        let n = 4_000usize;
        let mut rng = SplitMix64::new(0x4321);
        let mut counts = vec![0u64; vocab];
        for _ in 0..n {
            let drawn = sample_weighted(&q, rng.next_f32(), 1);
            let sib = if drawn == 1 { 3 } else { 1 };
            let mut tree = DraftTree::new();
            tree.push(0, drawn, Some(q.clone())).unwrap();
            tree.push(0, sib, None).unwrap();
            let walk = verify_tree_device(
                &logits_arr,
                &tree,
                &history,
                &extra_histories,
                &params,
                &[],
                &mut rng,
                &masks,
            )
            .unwrap();
            counts[walk.committed[0] as usize] += 1;
        }
        let mut chi2 = 0.0f64;
        let mut df = 0usize;
        for &(t, w) in &target0 {
            let expected = n as f64 * f64::from(w) / total0;
            if expected >= 5.0 {
                chi2 += (counts[t as usize] as f64 - expected).powi(2) / expected;
                df += 1;
            }
        }
        assert!(df <= 1 || chi2 < 25.0, "tree chi2={chi2:.2}: {counts:?}");
    }

    #[test]
    fn argmax_masked_rows_device_honors_mask_and_penalties() {
        let vocab = 6usize;
        let rows = Array::from_slice(
            &[
                1.0f32, 5.0, 3.0, 2.0, 0.0, 0.0, // mask forbids 1 -> picks 2
                4.0, 3.0, 3.0, 1.0, 0.0, 0.0, // rep_penalty=2 on [0] -> 4/2=2 < 3 -> picks 1
            ],
            &[1, 2, vocab as i32],
        );
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            repetition_context: 4,
            ..Default::default()
        };
        let m0 = core_llm::pack_allow_mask(&[true, false, true, true, true, true]);
        let m1 = core_llm::pack_allow_mask(&[true; 6]);
        let masks = vec![
            Some(PackedMaskSlice {
                words: Cow::Borrowed(&m0),
                cache_id: None,
                any_allowed: true,
            }),
            Some(PackedMaskSlice {
                words: Cow::Borrowed(&m1),
                cache_id: None,
                any_allowed: true,
            }),
        ];
        let got = argmax_masked_rows_device(&rows, &[0], &[&[], &[]], &params, &masks).unwrap();
        assert_eq!(got, vec![2, 1]);
    }

    #[test]
    fn sample_with_processed_logprob_matches_reference_across_filters_penalties_and_masks() {
        let raw = vec![1.4f32, -0.8, 2.9, 0.2, 2.1, -1.5, 0.7, 2.5, -0.3, 1.1];
        let logits = Array::from_slice(&raw, &[1, raw.len() as i32]);
        let history = vec![2i32, 7, 2, 0];

        // Greedy: deterministic argmax and exact 0.0 logprob without consuming RNG.
        let greedy = SamplingParams::default();
        let mut rng = SplitMix64::new(0x5a5a);
        let before = rng.clone();
        let (tok, lp) =
            sample_with_processed_logprob(&logits, &[], &greedy, &mut rng, None).unwrap();
        assert_eq!(tok, 2);
        assert_eq!(lp, 0.0);
        assert_eq!(rng.next_u64(), before.clone().next_u64());

        // Filtered + penalized + constrained cases compared to core_llm f64 reference (< 1e-5).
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
                    &logits,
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

        // Empty constraint mask refuses with NoAllowedToken.
        let mut rng = SplitMix64::new(1);
        let err = sample_with_processed_logprob(
            &logits,
            &history,
            &SamplingParams {
                temperature: 0.7,
                ..Default::default()
            },
            &mut rng,
            Some(&[false; 10]),
        )
        .unwrap_err();
        assert!(matches!(err, Error::NoAllowedToken { vocab: 10 }));
    }
}
