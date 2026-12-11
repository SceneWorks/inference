//! Qwen-Image 2.1 Candle request-memory contract (sc-24112) — the backend twin of
//! `mlx_gen_qwen_image_2_1::memory_strategy`.
//!
//! | rung | strategy | this provider |
//! |---|---|---|
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — `Residency::from_policy` loads the Qwen3 tower, encodes, drops it, then loads the DiT + VAE |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | **implemented** — [`crate::pipeline::decode_tiling`] → `QwenImage21Vae::decode_rgba_tiled` (head once, up-sampling tail tiled and trapezoidally blended) |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | **implemented** — block-causal chunked attention via [`candle_gen::attention::sdpa_planned_bhsd`] (`AttentionOp`), bounding score tensors across causal text segments, bidirectional image segments, target rows, and cached decode |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | **implemented** — windowed DiT block streaming via [`candle_gen::block_stack::CandleBlockStack`] (`LoadShape::DeferredMaterialization`, clean base) |
//!
//! One lever is selectable **beside** the ladder, as a typed execution domain
//! (`gen_core::execution_domains`), not as a rung:
//!
//! | domain | request field | this provider |
//! |---|---|---|
//! | [`PrefixKvCacheMode`] | `GenerationMemory::prefix_kv_cache` | **implemented, both modes** — `Cached` holds every block's prefix K/V for the denoise loop; `Prefill` (and an unset field) holds nothing and is the pre-cache path, byte-for-byte |
//!
//! # The prefix KV cache is priced per request and selected per request (sc-25905)
//!
//! The cache ([`crate::pipeline::KvCacheMode`], sc-25904) holds K and V for every block over the
//! block-causal **prefix** — the prompt rows and every reference image — at the dtype the DiT
//! computes in, once per prompt branch. **On this backend the width follows the device, not the
//! tier**: a packed (q8 / q4) Linear dequantizes its weight to the activation's dtype, so the
//! hidden states and the cached K/V stay at the dtype the model was loaded at — bf16 on CUDA and
//! Metal (0.5 MiB per prefix token), f32 on a CPU device (1 MiB), on every tier. The cache is
//! activations, not weights: no tier shrinks it. (The MLX twin differs — its packed tiers compute
//! in f32.)
//!
//! **Every cache figure here is derived — exact tensor arithmetic over the shapes the cache
//! stores — and none is measured.** The epic's terminal story measures one cached ten-reference
//! render; until then nothing here is evidence.
//!
//! ## What is priced: an upper bound
//!
//! The real prefix is known only once the prompt is tokenized and the references are fitted, so
//! the surcharge ([`prefix_kv_cache_demand_bytes`]) is priced over two published bounds, both of
//! which err **high**: [`PREFIX_KV_CACHE_CONDITIONING_TOKENS`] (1024) text rows per branch —
//! chosen, not measured — and [`PREFIX_KV_CACHE_REFERENCE_TOKENS`] (4920) per reference, the
//! largest grid any aspect ratio fits to (20% above the square 4096). At bf16 that is 0.5 GiB with
//! no reference, 2.40 GiB more per reference and 24.5 GiB at ten; twice that at f32; doubled when
//! a negative branch runs; plus the target RoPE rows.
//!
//! The generator **holds a cached render to that price** ([`prefix_kv_cache_overflow`]): with the
//! real layouts in hand it computes what the caches would hold, and a request past its priced
//! figure — a prompt branch over the text bound, or a generator loaded onto a wider device than
//! the build prices — runs **prefill** instead. It is never cached above its price and never
//! failed; the render's report carries the two byte counts (`PrefixKvCacheReport::overflow`) and
//! a [`PREFIX_KV_CACHE_OVERFLOW_WARNING`] warning.
//!
//! ## What does not move
//!
//! This crate publishes no activation table and installs no allocator budget, so the cache-shed
//! demand of a request is whatever its caller already prices, and it does not move: the contract,
//! its asset facts, its formula, the admission envelope and both calibration identities are
//! unchanged. A cached request is priced at exactly that demand plus the surcharge
//! ([`request_demand_bytes`]). A request that selects nothing runs prefill.
//!
//! ## Who decides, and what the engine does not check
//!
//! A caller that has room selects [`PrefixKvCacheMode::Cached`] (`PrefixKvCacheMode::select` is
//! the comparison); a request that fits only without the cache is admitted and runs prefill; a
//! request that fits neither is refused exactly as before. The cache is independent of every
//! rung, so a planner that wants it shed **last** tries each rung with the cache before any rung
//! without it. Which path ran is reported on `GenerationReport::prefix_kv_cache`.
//!
//! Two things are the caller's and nothing here verifies them:
//!
//! * **Order.** The request scope's `configure_request` *replaces* `GenerationRequest::memory`
//!   (with `None` for a `Resident` selection), so the selection must be written **after** it,
//!   creating a default block if there is none. A selection written before it is lost and the
//!   render runs prefill in silence — only the report says so.
//! * **Admission.** The engine honours `Cached`; it does not check that the request was admitted
//!   against the cached demand.
//!
//! ## Approximations that remain, and their direction
//!
//! * The surcharge is priced for the build's production device ([`compute_width`]). A GPU build
//!   loaded onto a CPU device holds twice it; price that with [`compute_width_on`], or rely on
//!   the shed above.
//! * The admission envelope still assumes [`TABLE_CONDITIONING_TOKENS`] (256) text rows and a
//!   square [`REFERENCE_FIT_TOKENS`] (4096) per reference — pre-existing, errs **low** for a long
//!   prompt or an extreme-aspect reference, and untouched here.
//!
use std::path::Path;

use candle_gen::gen_core::{
    self, LoadShape, LoadSpec, MemoryAssetFacts, MemoryBehaviorFixture, MemoryFixtureOverlay,
    MemoryFixturePhases, MemoryFixtureRoute, MemoryFormulaVariable, MemoryMode, MemoryNumericTier,
    MemoryPhase, MemoryProfileFixtures, MemoryProfileGates, MemoryProviderContract,
    MemoryRunContext, MemorySafetyDecision, MemoryStrategy, PrefixKvCacheMode,
    ProviderMemoryProfile, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteCudaCapabilityMode, RouteCudaWindowMaterialization,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy,
    RouteWindowSequentialOffload, TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{MemoryFormulaKind, MemoryStrategySupport};

use crate::config::{Variant, MAX_REFERENCE_IMAGES};
use crate::pipeline::DECODE_OVERLAP;
use crate::{MODEL_ID, TURBO_MODEL_ID};

/// Content fingerprint of this contract. Distinct from the MLX twin's: the two backends never share
/// calibration evidence, and the candle route materializes its components at different widths.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "qwen-image-2-1-candle-derived-2026-09-22-v1";
/// The Turbo id's own calibration identity (sc-25901). The DERIVED model is the same arithmetic —
/// `Qwen/Qwen-Image-2.1-Turbo` shares the base transformer `config.json`, so parameter counts and
/// joint-token counts are identical — but it prices a different checkpoint, and a record built
/// against one id must not satisfy the other's handshake (the three Anima ids' convention).
pub const TURBO_MEMORY_CALIBRATION_FINGERPRINT: &str =
    "qwen-image-2-1-turbo-candle-derived-2026-10-13-v1";

/// The variant registered as `provider_id`, or the typed refusal for an id this crate does not
/// serve.
fn variant_for(provider_id: &str) -> gen_core::Result<Variant> {
    Variant::from_id(provider_id).ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{provider_id}: not a Qwen-Image 2.1 Candle memory provider"
        ))
    })
}

/// The published decode-tile domain — **derived defaults, pending the epic-end campaign**, not a
/// measured ladder. The crate's shipped default (512) is bracketed by its neighbours at the same
/// 64-px overlap; 768 and 640 are published on the strength of the 2512 route's measured ladder
/// (same 16x autoencoder family, same overlap), not on a run of this VAE. The terminal story's
/// measurement campaign is what turns these into a measured ladder, and nothing here claims
/// otherwise.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 384, 256];

/// Pixels one latent token covers on each axis (the VAE's 16× spatial scale; `patch_size == 1`).
pub const PIXELS_PER_TOKEN: u64 = 16;

// ================================================================================================
// Admission geometry.
// ================================================================================================

/// The geometry envelope this route reports to its consumer contract so SceneWorks can admit or
/// refuse a request **without silently shrinking it**. Identical in meaning to the MLX twin's
/// `AdmissionGeometry`; both are derived from the same frozen preset table and joint-layout limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionGeometry {
    /// Longest side any preset uses (`Capabilities::max_size`).
    pub max_side: u32,
    /// Largest preset **area** in pixels. Not `max_side²`, and not the square default: 2752×1536 is
    /// the widest and 2048×2048 the default, but 2400×1792 is the largest by area. A consumer that
    /// budgeted from `max_size` alone would size the wrong worst case.
    pub max_preset_area: u64,
    /// Latent tokens the largest-area preset contributes.
    pub max_target_image_tokens: u64,
    /// Most reference images the joint layout accepts.
    pub max_reference_images: u32,
    /// Latent tokens **one** reference adds — [`REFERENCE_FIT_TOKENS`], the fitted 1024² grid every
    /// condition image is resized to, **not** the target's own token count. References are extra
    /// image-token blocks, so there is no separate reference budget.
    pub tokens_per_max_reference: u64,
    /// Worst-case joint sequence: the largest-area target plus [`Self::max_reference_images`]
    /// fitted references, plus the table's conditioning tokens.
    pub max_joint_tokens: u64,
    /// Pixels one latent token covers on each axis.
    pub pixels_per_token: u64,
    /// Images one request may ask for; they render sequentially, so this multiplies time, not peak.
    pub max_batch: u32,
}

/// Conditioning tokens the published envelope assumes — a full 256-token prompt through the T2I
/// template, matching the MLX twin's table.
pub const TABLE_CONDITIONING_TOKENS: u64 = 256;

/// Latent tokens **one reference image** contributes to the joint sequence.
///
/// A reference is **not** admitted at the request's own geometry: `reference::prepare` fits every
/// condition image to [`crate::config::OUTPUT_RESOLUTION`] (upstream's `output_resolution` default)
/// before it reaches the vision tower and the VAE, so its latent grid is `(1024/16)² = 4096` tokens
/// whatever the target size. Pricing references at the target's own token count overstates the
/// worst-case joint sequence by more than 3x at the largest preset — a consumer refusing requests
/// that would in fact have fitted.
pub const REFERENCE_FIT_TOKENS: u64 = (crate::config::OUTPUT_RESOLUTION as u64 / PIXELS_PER_TOKEN)
    * (crate::config::OUTPUT_RESOLUTION as u64 / PIXELS_PER_TOKEN);

/// Latent tokens one image of `width × height` contributes.
pub const fn image_tokens(width: u32, height: u32) -> u64 {
    (width as u64 / PIXELS_PER_TOKEN) * (height as u64 / PIXELS_PER_TOKEN)
}

// ================================================================================================
// The prefix KV cache as a request-selected execution domain (sc-25905).
// ================================================================================================
//
// DERIVED, never measured: the exact element count of the tensors `PrefixKvCache` stores
// (`crate::transformer`) times the width they are held at. `tests/kv_admission.rs` holds every
// function here to the bytes a real cache reports on the tiny fixture.

/// Transformer blocks of the DiT (`num_layers`): the cache stores one `(k, v)` pair per block.
pub const DIT_BLOCKS: u64 = 32;
/// The DiT's joint hidden width (`num_attention_heads · attention_head_dim`).
pub const DIT_INNER: u64 = 4096;
/// Bytes per RoPE table entry pair (`cos` + `sin`, both f32, `head_dim / 2` wide):
/// `2 · 64 · 4`.
pub const DIT_ROPE_BYTES_PER_TOKEN: u64 = 512;

/// The prefix-KV-cache modes both engine ids implement, declared on `Capabilities::execution`
/// so the shared request floor admits them and a planner can discover them.
pub const PREFIX_KV_CACHE_MODES: [PrefixKvCacheMode; 2] = PrefixKvCacheMode::ALL;

/// `GenerationWarning::code` of the warning a render carries when a `Cached` selection ran
/// prefill because its real caches exceeded the priced bound (`PrefixKvCacheReport::overflow`).
pub const PREFIX_KV_CACHE_OVERFLOW_WARNING: &str = "prefix_kv_cache_shed_over_priced_bound";

/// **Priced** text rows per prompt branch: an upper bound, not an estimate.
///
/// The cache covers the real text rows of each branch — the chat wrapper, one
/// `<imageN><|vision_start|>…<|vision_end|>` group per reference (the pad slots themselves are
/// replaced by the reference's latents and counted there), and the prompt — and nothing caps
/// those below the tokenizer's 4096. 1024 is the bound priced: about 700 English words after the
/// wrapper and ten reference groups. **Chosen, not measured** — the released tokenizer is not in
/// this repository, so no prompt corpus was tokenized against it. A branch past the bound is not
/// refused and not under-priced: the request runs prefill (`PrefixKvCacheReport::overflow`).
///
/// Deliberately not [`TABLE_CONDITIONING_TOKENS`]: that 256 is the cache-shed envelope's
/// assumption and stays what it was.
pub const PREFIX_KV_CACHE_CONDITIONING_TOKENS: u64 = 1024;

/// **Priced** latent tokens per reference image: the largest grid `reference::prepare` can fit
/// one to on the released checkpoints — not the square [`REFERENCE_FIT_TOKENS`].
///
/// A reference of ratio `r` is fitted to `(32·round(32·√r), 32·round(32/√r))` px
/// (`calculate_dimensions` at 1024², each side rounded half-to-even onto the 32-px grid), i.e.
/// `4·m·n` tokens with `m·n` near 1024 but not equal to it: rounding the short side **up** adds
/// up to half a 32-px row along the whole long side. The Qwen3-VL processor then refuses a fit
/// whose sides are more than 200:1 (and one outside its `[256², 4096²]` pixel budget, which never
/// binds here). The maximum over every remaining ratio is the 13120×96 fit (`m = 410`, `n = 3`,
/// reached just past `32/√r = 2.5`, e.g. an 819×5 source): `820 · 6 = 4920` tokens, 20% above the
/// square fit. `memory_strategy::tests::the_priced_reference_bound_is_the_largest_fitted_grid`
/// searches the ratios and holds this constant to the result.
pub const PREFIX_KV_CACHE_REFERENCE_TOKENS: u64 = 4920;

/// The mode one request runs: its `GenerationMemory::prefix_kv_cache`, or
/// [`PrefixKvCacheMode::Prefill`] when the request selects nothing.
///
/// The unset default is the path that holds no cache, on purpose. A request with no selection was
/// admitted — if it was admitted at all — against a demand that does not price the cache, and at
/// ten references the cache is 24 GiB per prompt branch at bf16; running it uninvited would put a
/// request that fitted yesterday over its budget today. The caller that owns the budget opts in.
pub fn prefix_kv_cache_for(req: &gen_core::GenerationRequest) -> PrefixKvCacheMode {
    req.memory
        .and_then(|memory| memory.prefix_kv_cache)
        .unwrap_or(PrefixKvCacheMode::Prefill)
}

/// Tokens of the block-causal **prefix** of the cache-shed envelope's joint sequence: the
/// conditioning tokens and [`REFERENCE_FIT_TOKENS`] per reference image — the joint sequence less
/// the target image.
pub const fn prefix_tokens(conditioning_tokens: u64, reference_count: u32) -> u64 {
    conditioning_tokens + reference_count as u64 * REFERENCE_FIT_TOKENS
}

/// The prefix length one prompt branch is **priced** at for `reference_count` references:
/// [`PREFIX_KV_CACHE_CONDITIONING_TOKENS`] plus [`PREFIX_KV_CACHE_REFERENCE_TOKENS`] each.
pub const fn prefix_kv_cache_priced_prefix_tokens(reference_count: u32) -> u64 {
    PREFIX_KV_CACHE_CONDITIONING_TOKENS + reference_count as u64 * PREFIX_KV_CACHE_REFERENCE_TOKENS
}

/// Bytes of the K and V tensors one prefix cache stores for a transformer of `blocks` blocks and
/// joint width `inner`, over `prefix_tokens`, at `element_width` bytes per element: two tensors
/// per block, each `[1, heads, prefix_tokens, head_dim]`. Exact tensor arithmetic for any model
/// shape.
pub const fn prefix_kv_cache_tensor_bytes(
    blocks: u64,
    inner: u64,
    prefix_tokens: u64,
    element_width: u64,
) -> u64 {
    2 * blocks * prefix_tokens * inner * element_width
}

/// Prompt branches one request evaluates: the positive one, and the negative one under true CFG.
/// Each keeps its own cache — a different prompt is a different prefix.
const fn prompt_branches(use_negative: bool) -> u64 {
    if use_negative {
        2
    } else {
        1
    }
}

/// Everything the caches of one request hold, for **any** model shape: per prompt branch, the
/// K/V over that branch's prefix ([`prefix_kv_cache_tensor_bytes`]) plus the target block's RoPE
/// rows the cache keeps for its decodes (`cos` + `sin`, f32 on every device,
/// `[target_tokens, head_dim / 2]` each). `branch_prefix_tokens` has one entry per branch.
///
/// The one arithmetic behind both sides of the generator's check ([`prefix_kv_cache_overflow`]).
pub fn prefix_kv_cache_model_bytes(
    blocks: u64,
    inner: u64,
    head_dim: u64,
    element_width: u64,
    branch_prefix_tokens: &[u64],
    target_tokens: u64,
) -> u64 {
    let rope = 2 * target_tokens * (head_dim / 2) * F32_WIDTH;
    branch_prefix_tokens.iter().fold(0, |total, prefix_tokens| {
        total + prefix_kv_cache_tensor_bytes(blocks, inner, *prefix_tokens, element_width) + rope
    })
}

/// [`prefix_kv_cache_bytes`] at an explicit element `width` — for a caller pricing a device
/// other than this build's production one ([`compute_width_on`]), and so the bf16 figure a GPU
/// build prices can be held on the CPU lane.
pub const fn prefix_kv_cache_bytes_at(width: u64, reference_count: u32, use_negative: bool) -> u64 {
    prompt_branches(use_negative)
        * prefix_kv_cache_tensor_bytes(
            DIT_BLOCKS,
            DIT_INNER,
            prefix_kv_cache_priced_prefix_tokens(reference_count),
            width,
        )
}

/// **Priced** bytes of prefix K/V one request holds across its denoise loop with the cache on, on
/// this build's production device: one cache per prompt branch over
/// [`prefix_kv_cache_priced_prefix_tokens`], at [`compute_width`]. An upper bound on what a
/// cached render reports (`GenerationReport::prefix_kv_cache`).
///
/// **The width follows the device, not the tier**: on this backend a packed (q8 / q4) Linear
/// dequantizes its weight to the *activation's* dtype, so the DiT's hidden states — and every
/// cached K and V — stay at the dtype the model was loaded at: bf16 on CUDA and Metal, f32 on a
/// CPU device, on every tier. (The MLX twin differs: its packed tiers compute in f32.)
///
/// Per prefix token 0.5 MiB at bf16, 1 MiB at f32. At bf16: 0.5 GiB for the text bound, 2.40 GiB
/// more per reference, 24.5 GiB at ten references; all doubled at f32, and doubled again when
/// `use_negative`.
pub fn prefix_kv_cache_bytes(reference_count: u32, use_negative: bool) -> u64 {
    prefix_kv_cache_bytes_at(compute_width(), reference_count, use_negative)
}

/// [`prefix_kv_cache_demand_bytes`] at an explicit element `width`.
pub const fn prefix_kv_cache_demand_bytes_at(
    element_width: u64,
    width: u32,
    height: u32,
    reference_count: u32,
    use_negative: bool,
) -> u64 {
    prefix_kv_cache_bytes_at(element_width, reference_count, use_negative)
        + prompt_branches(use_negative) * image_tokens(width, height) * DIT_ROPE_BYTES_PER_TOKEN
}

/// What a request is **priced** above its cache-shed demand when the cache is on:
/// [`prefix_kv_cache_bytes`] plus the target block's RoPE rows each branch's cache keeps for its
/// decodes (`cos` + `sin`, f32 on every device — [`DIT_ROPE_BYTES_PER_TOKEN`] per target token).
/// The number a consumer adds to a request's cache-shed demand, and the number the generator
/// holds a cached render to.
///
/// Priced for **this build's production device** ([`compute_width`]). A CUDA or Metal build
/// whose generator is loaded onto a CPU device computes in f32 and holds twice this; price that
/// load with [`prefix_kv_cache_demand_bytes_at`] at [`compute_width_on`]. A caller that does not
/// is not over-run: the generator sheds a cached request whose real bytes exceed this figure.
///
/// Additive on the whole request: the first evaluation of a branch runs the full joint sequence
/// (the prefill forward the shed demand already covers) **while** building the cache.
pub fn prefix_kv_cache_demand_bytes(
    width: u32,
    height: u32,
    reference_count: u32,
    use_negative: bool,
) -> u64 {
    prefix_kv_cache_demand_bytes_at(
        compute_width(),
        width,
        height,
        reference_count,
        use_negative,
    )
}

/// One request's incremental live demand for the prefix-KV-cache mode it runs:
/// `shed_demand_bytes` unchanged for [`PrefixKvCacheMode::Prefill`] — whatever the caller prices
/// the request at today — and that plus [`prefix_kv_cache_demand_bytes`] for
/// [`PrefixKvCacheMode::Cached`].
pub fn request_demand_bytes(
    kv_cache: PrefixKvCacheMode,
    shed_demand_bytes: u64,
    width: u32,
    height: u32,
    reference_count: u32,
    use_negative: bool,
) -> u64 {
    match kv_cache {
        PrefixKvCacheMode::Prefill => shed_demand_bytes,
        PrefixKvCacheMode::Cached => shed_demand_bytes.saturating_add(
            prefix_kv_cache_demand_bytes(width, height, reference_count, use_negative),
        ),
    }
}

/// Whether a `Cached` request's real caches exceed what it was priced at — `Some` means the
/// generator must run prefill.
///
/// Both sides are [`prefix_kv_cache_model_bytes`] over the **loaded** transformer's own shape, so
/// they compare directly whatever the checkpoint's size: `actual` from each branch's real prefix
/// length at the transformer's own compute dtype, `priced` from
/// [`prefix_kv_cache_priced_prefix_tokens`] at [`compute_width`]. On the released checkpoints
/// `priced` is exactly [`prefix_kv_cache_demand_bytes`] — the number the consumer admitted.
///
/// Three things can put a request past its price, and all three shed rather than fail: a prompt
/// branch with more text rows than [`PREFIX_KV_CACHE_CONDITIONING_TOKENS`], a checkpoint whose
/// fitted reference grid exceeds [`PREFIX_KV_CACHE_REFERENCE_TOKENS`], and a generator loaded
/// onto a wider device than the build prices (a GPU build on a CPU device).
pub fn prefix_kv_cache_overflow(
    config: &crate::config::TransformerConfig,
    compute_dtype: candle_core::DType,
    branch_prefix_tokens: &[u64],
    reference_count: u32,
    target_tokens: u64,
) -> Option<gen_core::PrefixKvCacheOverflow> {
    let bytes = |width: u64, prefixes: &[u64]| {
        prefix_kv_cache_model_bytes(
            config.num_layers as u64,
            (config.num_attention_heads * config.attention_head_dim) as u64,
            config.attention_head_dim as u64,
            width,
            prefixes,
            target_tokens,
        )
    };
    let actual_bytes = bytes(compute_dtype.size_in_bytes() as u64, branch_prefix_tokens);
    let priced_prefixes =
        vec![prefix_kv_cache_priced_prefix_tokens(reference_count); branch_prefix_tokens.len()];
    let priced_bytes = bytes(compute_width(), &priced_prefixes);
    (actual_bytes > priced_bytes).then_some(gen_core::PrefixKvCacheOverflow {
        actual_bytes,
        priced_bytes,
    })
}

/// The route's admission envelope, derived from the frozen presets and the joint-layout limit.
pub fn admission_geometry() -> AdmissionGeometry {
    let presets = crate::config::PRESETS;
    let max_side = presets
        .iter()
        .map(|p| p.width.max(p.height))
        .max()
        .unwrap_or(0);
    let widest = presets
        .iter()
        .copied()
        .max_by_key(|p| p.width as u64 * p.height as u64)
        .expect("the preset table is non-empty");
    let target_tokens = image_tokens(widest.width, widest.height);
    AdmissionGeometry {
        max_side,
        max_preset_area: widest.width as u64 * widest.height as u64,
        max_target_image_tokens: target_tokens,
        max_reference_images: MAX_REFERENCE_IMAGES as u32,
        tokens_per_max_reference: REFERENCE_FIT_TOKENS,
        max_joint_tokens: prefix_tokens(TABLE_CONDITIONING_TOKENS, MAX_REFERENCE_IMAGES as u32)
            + target_tokens,
        pixels_per_token: PIXELS_PER_TOKEN,
        max_batch: crate::descriptor().capabilities.max_count,
    }
}

// ================================================================================================
// Contract.
// ================================================================================================

/// Bytes one resolved component occupies once loaded.
///
/// Each float tensor is priced at the width **its own** loader materializes it at, and each packed
/// (integer) tensor at its stored width — a packed tier is already in resident form on disk, so its
/// u32 codes and its bf16 scale/bias tables price as stored. `keep` selects the tensors the loader
/// actually opens; everything else contributes zero.
fn component_bytes(
    provider_id: &str,
    path: &Path,
    float_width: u64,
    keep: &dyn Fn(&str) -> bool,
) -> gen_core::Result<u64> {
    candle_gen::logical_weights::selected_component_bytes(path, float_width, keep)
        .map_err(|error| gen_core::Error::Msg(format!("{provider_id}: {error}")))
}

/// Width `loader::compute_dtype` materializes every float component at on this build's production
/// device (`candle_gen::default_device`) — the DiT, the VAE and the text encoder alike (sc-24114).
/// Public so a test can hold the priced width to the loaded tower's dtype.
pub fn compute_width() -> u64 {
    crate::loader::compute_dtype().size_in_bytes() as u64
}

/// Width every float component is materialized at on `device`
/// (`loader::compute_dtype_on`): [`compute_width`] on a GPU device, and f32 on a CPU device
/// **on every build** — candle's CPU backend has no bf16 matmul, so a CUDA or Metal build loaded
/// onto the CPU runs f32.
pub fn compute_width_on(device: &candle_core::Device) -> u64 {
    crate::loader::compute_dtype_on(device).size_in_bytes() as u64
}

/// The load-exact component inventory.
///
/// * `transformer/` at [`compute_width`] — bf16 on a GPU build, f32 on the CPU parity lane;
/// * `text_encoder/` over the **loaded** `model.language_model.*` prefix only, at
///   [`compute_width`] too: `loader::load_text_encoder_from` builds the tower's `VarBuilder` at
///   `compute_dtype_on(device)`, which is `compute_dtype()` on the production (GPU) device, so a
///   CUDA/Metal build holds the tower at bf16 exactly as upstream does and as the SceneWorks
///   floors were derived (before sc-24114 it was read at f32 on every backend and
///   priced at 4 B/param — a ~14 GiB overstatement of the resident bf16 footprint). The
///   checkpoint's untied `lm_head` and its whole `model.visual.*` tower are on disk but
///   materialized by nothing on this route, so they contribute zero rather than ~2.4 GB of weights
///   no render touches;
/// * `vae/` at [`compute_width`].
///
/// A packed tier's u32 code tensors are integers and therefore price at their stored width through
/// [`component_bytes`], independent of the float width — which is what makes one function correct
/// for all three tiers.
fn asset_facts(provider_id: &str, root: &Path) -> gen_core::Result<MemoryAssetFacts> {
    asset_facts_at(provider_id, root, compute_width())
}

/// `asset_facts` at an explicit float `width` (bytes per element). The production inventory is
/// `asset_facts` at [`compute_width`]; this seam exists so the pricing rule — **every** float
/// component at ONE width, the tower included — can be held on the CPU lane, where the compute
/// width happens to equal the 4 B/param the tower used to be mispriced at.
///
/// `provider_id` only labels an error: both engine ids price a snapshot the same way.
pub fn asset_facts_at(
    provider_id: &str,
    root: &Path,
    width: u64,
) -> gen_core::Result<MemoryAssetFacts> {
    let all = |_: &str| true;
    let transformer = component_bytes(provider_id, &root.join("transformer"), width, &all)?;
    let conditioning = component_bytes(
        provider_id,
        &root.join("text_encoder"),
        width,
        &|name: &str| name.starts_with(crate::loader::TEXT_ENCODER_PREFIX),
    )?;
    let decoder = component_bytes(provider_id, &root.join("vae"), width, &all)?;
    Ok(MemoryAssetFacts {
        base_bytes: conditioning
            .saturating_add(transformer)
            .saturating_add(decoder),
        conditioning_bytes: conditioning,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        overlay_bytes: 0,
    })
}

/// Architecture axes for one resolved load, read from the snapshot's **own** component configs.
///
/// Gated on a materialized root: a weights-free contract surface names a sentinel path that is
/// deliberately not on disk, so no pipeline is resolved there, no axis is knowable, and every one
/// stays `None` (`MemoryArchitectureFacts::default()`). That is the Candle rule the registry-wide
/// surface walk enforces — an axis on an unresolved surface could only have been inferred from the
/// provider id.
///
/// Every axis is read from `transformer/config.json` and `vae/config.json` rather than from this
/// crate's `production()` constants, so an imported or converted snapshot with a different geometry
/// publishes *its* geometry. The one literal is `patch_size`: 2.1's latents are **unpatched**
/// (`patch_size == 1` in the released config), so a latent token is a latent cell.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let dit = af::component_config(root, "transformer");
    let vae = af::component_config(root, "vae");
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::axis_of(dit.as_ref(), &["num_attention_heads"]),
        head_dim: af::axis_of(dit.as_ref(), &["attention_head_dim"]),
        transformer_blocks: af::axis_of(dit.as_ref(), &["num_layers"]),
        patch_size: af::axis_of(dit.as_ref(), &["patch_size"]),
        latent_channels: af::axis_of(dit.as_ref(), &["out_channels"]),
        vae_spatial_scale: af::axis_of(vae.as_ref(), &["scale_factor_spatial"]),
        // Structurally absent: a still-image autoencoder with no temporal axis on this route. The
        // released `vae/config.json` does carry a `scale_factor_temporal`, inherited from the Wan
        // video autoencoder this architecture descends from, but nothing on this route compresses
        // time — the latent has no frame axis — so reading it would publish a frames-per-latent
        // scale for a pipeline that has no frames.
        vae_temporal_scale: None,
        activation_dtype_width: u32::try_from(compute_width()).ok(),
        attention_score_budget_elements: None,
    }
}

/// The numeric tier this generator actually runs.
///
/// `component_precision_floors` is **empty and stays empty**: a tier is a whole-pipeline contract
/// here, so no component is resident above the selected width — the profile's
/// [`gen_core::MemoryProfileTier::Requested`] tier.
#[cfg(test)]
fn loaded_tier(spec: &LoadSpec) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    }
}

/// The executable contract for a real load — the weights-free route contract plus the on-disk inventory.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    // E3 (sc-25909): every refusal priced here names the id it was asked for.
    memory_strategy_contract_unlabelled(provider_id, spec)
        .map_err(|error| crate::labelled(provider_id, error))
}

fn memory_strategy_contract_unlabelled(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = variant_for(provider_id)?;
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Msg(format!(
            "{provider_id}: memory facts require a snapshot directory"
        )));
    };
    // A contract is never priced for a snapshot the id would refuse to load (sc-25901): the same
    // base/Turbo refusal `load` raises, reached through the memory registration too.
    crate::loader::check_snapshot_variant(variant, root)?;
    // Refuse a tier/request disagreement here too, so a contract is never built for a load that
    // would be served at a different tier than the one it claims.
    let tier = crate::quant::resolve_requested_tier(root, spec.quantize)?;
    let mut facts = asset_facts(provider_id, root)?;
    let overlay = adapter_overlay(provider_id, spec, root, tier)?;
    facts.overlay_bytes = overlay.total();
    let resident_components = adapter_resident_components(overlay);
    crate::route_for(variant).derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            asset_facts: facts,
            resident_components,
            replace_resident_components: true,
            ..Default::default()
        },
    )
}

/// The device cost of the selected adapter stack beside the DiT (sc-24157), priced weight-free
/// from the adapter files' safetensors headers (the same [`crate::adapters::plan`] admission the
/// loader runs) and **fail-closed**.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdapterOverlay {
    /// LoRA / LoKr ride as forward-time residuals for the whole render
    /// (`AdapterResidencyMode::Additive`): every LoRA file's factor elements in f32 plus the
    /// compute-width copy the forward caches (`gen_core::adapter_stack_upcast_resident_bytes`,
    /// sc-24163), plus every LoKr module's resident Kronecker factors — `(a·c + b·d)` elements in
    /// f32 and again at the compute width for the prepared copy (sc-24158).
    pub residual_bytes: u64,
    /// A LyCORIS LoHa is **folded** into the dense weights (`AdapterResidencyMode::Folded` — zero
    /// bytes resident once loaded), but each fold is a load-time transient on the DiT's device:
    /// `AdaptLinear::fold_dense_delta` holds the uploaded f32 delta, the f32 copy of the base
    /// weight and their f32 sum, plus the sum cast back to the storage dtype, at once — so
    /// `out·in·(3·4 + storage_width)` for one projection. Folds run one projection at a time (the
    /// delta is dropped before the next), so this is the **max** over every matched projection of
    /// every LoHa file, never a sum. The `hada_*` factors and the Hadamard product stay on the host
    /// (`read_adapter` reads to CPU), so they are not device bytes.
    pub loha_fold_transient_bytes: u64,
}

impl AdapterOverlay {
    /// `overlay_bytes` — the sum of the declared auxiliary components.
    pub fn total(&self) -> u64 {
        self.residual_bytes
            .saturating_add(self.loha_fold_transient_bytes)
    }
}

/// Price `spec`'s adapter stack against the snapshot at `root` on `tier`. A LoHa on a packed tier,
/// an unmatched or mis-oriented key, and an additive file with no sizable safetensors residency
/// are all refused rather than admitted as free.
pub fn adapter_overlay(
    provider_id: &str,
    spec: &LoadSpec,
    root: &Path,
    tier: crate::quant::Tier,
) -> gen_core::Result<AdapterOverlay> {
    if spec.adapters.is_empty() {
        return Ok(AdapterOverlay::default());
    }
    let plan = crate::adapters::plan(
        &crate::adapters::ProjectionTable::from_snapshot(root)?,
        &spec.adapters,
        tier,
    )?;
    // sc-24163: the shared installer upcasts every LoRA factor to f32 and the forward caches a
    // compute-width copy beside it, so a LoRA is priced per factor element, not at its file length
    // (a bf16 file is half its f32 factors). Measured on CUDA at 768²: +251.7 MB at the render peak
    // for a 167.9 MB f32 LoRA and for an 83.9 MB bf16 one with the same factors.
    let residual_bytes = gen_core::adapter_stack_upcast_resident_bytes(
        &plan.additive,
        gen_core::AdapterResidencyMode::Additive,
        compute_width(),
        gen_core::UpcastLoraCopy::Cached,
    )
    .ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{provider_id}: every additive adapter must have a non-zero safetensors residency"
        ))
    })?;
    // sc-24158: a LoKr (stamped or LyCORIS) keeps its two small Kronecker factors resident in f32
    // (a low-rank leg materialized to its full `[b, d]`, a tucker leg collapsed to it) plus the
    // compute-dtype prepared copies the structured residual caches — not its file bytes. Priced by
    // the shared rule (sc-24163).
    let lokr_bytes = plan
        .lokr_modules
        .iter()
        .map(|dims| dims.resident_bytes(compute_width()))
        .fold(0u64, u64::saturating_add);
    let residual_bytes = residual_bytes.saturating_add(lokr_bytes);
    let fold_bytes_per_element = 3 * F32_WIDTH + compute_width();
    let loha_fold_transient_bytes = plan
        .loha_fold_shapes
        .iter()
        .map(|&(out_f, in_f)| (out_f as u64 * in_f as u64).saturating_mul(fold_bytes_per_element))
        .max()
        .unwrap_or(0);
    Ok(AdapterOverlay {
        residual_bytes,
        loha_fold_transient_bytes,
    })
}

/// Width of the f32 the LoHa fold computes in.
const F32_WIDTH: u64 = 4;

/// Declare a non-zero adapter stack as typed auxiliary components beside the base components
/// (never inside `base_bytes`), with `OverlayBytes` in the formula — the `candle-gen-qwen-image`
/// edit-route shape. The residual stack is resident for the whole render; the LoHa fold transient
/// is materialized when the DiT loads (the head of `Denoise` under `Sequential`, and inside the
/// resident load otherwise) and retains nothing. A zero overlay leaves the contract untouched.
fn adapter_resident_components(overlay: AdapterOverlay) -> Vec<gen_core::MemoryResidentComponent> {
    if overlay.total() == 0 {
        return Vec::new();
    }
    let mut resident_components = Vec::new();
    if overlay.residual_bytes > 0 {
        resident_components.push(gen_core::MemoryResidentComponent {
            id: "qwen_image_2_1_adapter_stack".to_owned(),
            kind: gen_core::MemoryComponentKind::AdapterStack,
            resident_bytes: overlay.residual_bytes,
            bounded_by: None,
            residency: gen_core::MemoryComponentResidency::WholeRender,
        });
    }
    if overlay.loha_fold_transient_bytes > 0 {
        resident_components.push(gen_core::MemoryResidentComponent {
            id: "qwen_image_2_1_loha_fold_transient".to_owned(),
            kind: gen_core::MemoryComponentKind::AdapterStack,
            resident_bytes: overlay.loha_fold_transient_bytes,
            bounded_by: None,
            residency: gen_core::MemoryComponentResidency::PrecomputedThenEvicted {
                precomputed_in: MemoryPhase::Denoise,
                retained_bytes: 0,
                evidence: "crate::adapters::fold_loha folds one projection at a time through \
                           AdaptLinear::fold_dense_delta, which replaces the dense weight and \
                           drops the delta before the next projection; LoHa is Folded \
                           (gen_core::adapter_stack_resident_bytes => 0). \
                           memory_strategy::tests::a_non_empty_adapter_stack_prices_a_resident_overlay \
                           pins the max-over-projections transient arithmetic"
                    .to_owned(),
            },
        });
    }
    resident_components
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

/// Constrained score-element budget for block-causal chunked attention (rung 3).
pub const ATTENTION_CHUNK_SIZE: u32 =
    gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
/// Default bounded transformer window (rung 4): 1 block materialized on device at a time.
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
/// Published bounded transformer window ladder (divisors of `DIT_BLOCKS = 32` strictly below 32).
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 16];

/// Whether `spec` can stream the 32-block DiT trunk window by window.
pub(crate) fn is_streamable_spec(spec: &LoadSpec) -> bool {
    matches!(spec.load_shape, LoadShape::DeferredMaterialization)
        && matches!(spec.weights, WeightsSource::Dir(_))
        && spec.adapters.is_empty()
}

/// Resolve the block-causal attention score budget for `req`.
pub(crate) fn attention_budget_for(
    req: &gen_core::GenerationRequest,
) -> gen_core::attention_budget::AttentionBudget {
    let memory = req.memory.unwrap_or_default();
    if memory.chunk_attention {
        let budget = memory
            .attention_chunk_size
            .map(u64::from)
            .unwrap_or(gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET);
        gen_core::attention_budget::AttentionBudget::from_score_elements(budget, false)
    } else {
        gen_core::attention_budget::AttentionBudget::from_score_elements(
            candle_gen::ATTN_SCORES_BUDGET as u64,
            false,
        )
    }
}

/// Resolve the DiT block window for `req` against the loaded contract.
///
/// * `Ok(None)` — resident DiT (`EagerMaterialization` or adapted load).
/// * `Ok(Some(window))` — streamed DiT (`DeferredMaterialization`, clean base): the admitted
///   bounded window when `stream_transformer_blocks` is set, or an all-covering `num_blocks`
///   window when the request does not select rung 4.
pub(crate) fn resolve_window_size(
    req: &gen_core::GenerationRequest,
    contract: &MemoryProviderContract,
    num_blocks: usize,
) -> gen_core::Result<Option<usize>> {
    let requested = req
        .memory
        .is_some_and(|memory| memory.stream_transformer_blocks);
    if requested && !contract.lifecycle.transformer_window_materialization {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: bounded transformer residency requires DeferredMaterialization, directory weights, \
             and no runtime adapters",
            contract.provider_id
        )));
    }
    if !contract.lifecycle.transformer_window_materialization {
        return Ok(None);
    }
    if requested {
        let memory = req.memory.expect("requested checked");
        if memory.transformer_window_component.unwrap_or_default() != TransformerComponent::Dit {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: only the DiT transformer window is implemented",
                contract.provider_id
            )));
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if !TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: transformer_window_size={window} is outside published candidates {TRANSFORMER_WINDOW_SIZES:?}",
                contract.provider_id
            )));
        }
        return Ok(Some(window as usize));
    }
    Ok(Some(num_blocks))
}

const QWEN21_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const QWEN21_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const QWEN21_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const QWEN21_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];

pub(crate) fn memory_contract_spec(variant: Variant) -> RouteMemoryContractSpec {
    let fingerprint = match variant {
        Variant::Base => MEMORY_CALIBRATION_FINGERPRINT,
        Variant::Turbo => TURBO_MEMORY_CALIBRATION_FINGERPRINT,
    };
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: RouteCudaCapabilityMode::WhenStreamable,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: QWEN21_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: QWEN21_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: QWEN21_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: QWEN21_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(fingerprint),
            production_default: RouteCalibrationSource::Fixed(fingerprint),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// Declaration-equivalent contract with no asset facts — derived from the variant's `RouteRecord`.
#[cfg(test)]
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = variant_for(provider_id)?;
    crate::route_for(variant).weights_free_memory_contract(spec)
}

fn validate_decode(
    provider_id: &str,
    edge: Option<u32>,
    overlap: Option<u32>,
) -> gen_core::Result<()> {
    candle_gen::request_scope::validate_r2_decode_domain(
        provider_id,
        &gen_core::QWEN_IMAGE_2_1_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

/// The Candle Qwen-Image 2.1 memory profile (sc-27307): the requested tier, this route's own
/// text-to-image/reference-count/PiD/decode gate inside the shared pipeline, a staged adapter-keyed
/// text-to-image fixture for each implemented rung, and snapshot-read architecture facts.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(route_gate),
    // The loaded adapter stack is part of the route identity (the 2512 edit route's convention),
    // so a fixture for an adapted load is keyed apart from a plain one.
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::TEXT_TO_IMAGE
        .with_phases(MemoryFixturePhases::Always)
        .with_overlay(MemoryFixtureOverlay::WhenAdapters("lora"))])
    .implemented_only(),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let provider_id = contract.provider_id.as_str();
    if !matches!(context.mode, MemoryMode::TextToImage) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: this story's route is text-to-image; got {:?}",
            context.mode
        )));
    }
    // References are PRICED, not refused: sc-24110 advertises Reference/MultiReference on this
    // route, and each condition image is an extra joint-sequence block worth
    // [`REFERENCE_FIT_TOKENS`]. The only reference gate here is the count the joint layout can
    // express; per-image validation belongs to `crate::reference`, so a bad reference stays a
    // request refusal rather than becoming a memory refusal.
    if context.geometry.reference_count as usize > MAX_REFERENCE_IMAGES {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: {} reference images exceed the {MAX_REFERENCE_IMAGES} the joint layout \
             can express",
            context.geometry.reference_count
        )));
    }
    if context.use_pid {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: there is no PiD decoder on this route"
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            provider_id,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

/// The provider safety check: the shared handshake, then this route's own gate.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn qwen21_component_lifetimes() -> candle_gen::residency::ComponentLifetimes {
    candle_gen::residency::ComponentLifetimes::for_staged_schedule(
        gen_core::StagedWeightSchedule::TwoStage,
    )
}

pub(crate) fn qwen21_decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, edge, overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: there is no PiD decoder on this route"
            )));
        }
        validate_decode(provider_id, Some(edge), Some(overlap))
    }
}

pub(crate) fn prepare_admitted_execution(
    provider_id: &'static str,
    device: candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    let lifetimes = qwen21_component_lifetimes();
    let transformer_blocks = crate::config::TransformerConfig::production().num_layers;
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        provider_id,
        device,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(transformer_blocks)
        },
    )
}

pub(crate) fn prepare_execution_for(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_execution,
    )
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution_for(MODEL_ID, spec, contract, context)
}

pub(crate) fn registered_prepare_turbo_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution_for(TURBO_MODEL_ID, spec, contract, context)
}

fn registered_execution(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_admitted_execution(
        provider_id,
        candle_gen::default_device()?,
        contract,
        context,
    )
}

pub(crate) fn memory_execution_registration() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    }
}

pub(crate) fn turbo_memory_execution_registration() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: TURBO_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_turbo_execution,
    }
}

/// The shared-ladder registration pair this provider publishes.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: |spec| memory_strategy_contract(MODEL_ID, spec),
    safety_check,
};

/// [`MEMORY_REGISTRATION`] for the Turbo id (sc-25901): the same rungs and the same safety gate,
/// priced from the Turbo snapshot under its own calibration identity.
pub const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: TURBO_MODEL_ID,
    contract: |spec| memory_strategy_contract(TURBO_MODEL_ID, spec),
    safety_check,
};

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::Quant;

    fn spec() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()))
    }

    #[test]
    fn the_contract_declares_all_five_rungs_with_deferred_block_streaming() {
        let eager = weights_free_memory_strategy_contract(MODEL_ID, &spec()).unwrap();
        for strategy in [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
        ] {
            assert_eq!(
                eager.capability(strategy).unwrap().support,
                MemoryStrategySupport::Implemented,
                "{strategy:?} on eager load"
            );
        }
        assert_eq!(
            eager
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .parameters
                .attention_chunk_sizes,
            vec![ATTENTION_CHUNK_SIZE]
        );
        assert!(eager.lifecycle.attention_chunking);
        assert!(eager
            .formula
            .uses(MemoryFormulaVariable::AttentionChunkSize));
        assert_eq!(
            eager
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing,
            "eager load cannot stream transformer blocks without DeferredMaterialization"
        );
        assert!(!eager.lifecycle.transformer_window_materialization);
        assert!(!eager
            .formula
            .uses(MemoryFormulaVariable::TransformerWindowSize));
        assert_eq!(eager.asset_facts, MemoryAssetFacts::default());
        assert_ne!(
            eager.calibration.as_ref().unwrap().fingerprint,
            "qwen-image-2-1-mlx-derived-2026-09-22-v1",
            "the two backends must never share calibration evidence"
        );
        // Facts conformance needs a RESOLVED snapshot: this surface names a path that is not on
        // disk, so it correctly publishes no architecture axis at all and the facts check would
        // (rightly) refuse it. `architecture_facts_are_read_from_the_snapshot_and_absent_without_one`
        // runs that check over the real miniature snapshot.
        assert!(eager.architecture_facts.is_empty());
        assert!(weights_free_memory_strategy_contract("qwen_image", &spec()).is_err());

        for id in [MODEL_ID, TURBO_MODEL_ID] {
            let deferred_spec = spec().with_load_shape(LoadShape::DeferredMaterialization);
            let deferred = weights_free_memory_strategy_contract(id, &deferred_spec).unwrap();
            for strategy in MemoryStrategy::ALL {
                assert_eq!(
                    deferred.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{id} {strategy:?} on deferred load"
                );
            }
            assert_eq!(
                deferred
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_sizes,
                TRANSFORMER_WINDOW_SIZES.to_vec()
            );
            assert_eq!(
                deferred
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_components,
                vec![TransformerComponent::Dit]
            );
            assert!(deferred.lifecycle.transformer_window_materialization);
            assert!(deferred
                .formula
                .uses(MemoryFormulaVariable::TransformerWindowSize));
            assert!(matches!(
                deferred.backend,
                candle_gen::gen_core::MemoryBackendRealization::CandleCuda {
                    host_to_device_block_materialization: true,
                    ..
                }
            ));
        }
    }

    #[test]
    fn bounded_attention_and_transformer_residency_safety_and_execution_handles_conform() {
        use candle_gen::gen_core::Precision;

        for id in [MODEL_ID, TURBO_MODEL_ID] {
            let deferred_spec = spec().with_load_shape(LoadShape::DeferredMaterialization);
            let contract = weights_free_memory_strategy_contract(id, &deferred_spec).unwrap();
            for strategy in [
                MemoryStrategy::BoundedAttention,
                MemoryStrategy::BoundedTransformerResidency,
            ] {
                let mut context = gen_core::standard_memory_behavior_context(
                    &contract,
                    strategy,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    gen_core::MemoryBehaviorRoute {
                        mode: MemoryMode::TextToImage,
                        reference_count: 0,
                        use_pid: false,
                        has_phases: false,
                        overlay: None,
                    },
                )
                .unwrap();
                context.selection.parameters.decode_tile_edge = Some(crate::DECODE_TILE_EDGE);
                context.selection.parameters.decode_overlap = Some(DECODE_OVERLAP);
                context.selection.parameters.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
                if strategy == MemoryStrategy::BoundedTransformerResidency {
                    context.selection.parameters.transformer_window_size =
                        Some(TRANSFORMER_WINDOW_SIZE);
                    context.selection.parameters.transformer_window_component =
                        Some(TransformerComponent::Dit);
                }
                assert_eq!(
                    safety_check(&deferred_spec, &contract, &context),
                    MemorySafetyDecision::Accept,
                    "{id} {strategy:?} must accept published parameters"
                );
                let mut handle = prepare_execution_for(id, &deferred_spec, &contract, &context)
                    .unwrap()
                    .expect("opens execution handle");
                let mut request = gen_core::GenerationRequest {
                    width: context.geometry.width,
                    height: context.geometry.height,
                    count: context.geometry.batch,
                    ..Default::default()
                };
                handle.apply_to_request(&mut request).unwrap();
                let mem = request.memory.expect("memory attached");
                assert!(mem.chunk_attention);
                assert_eq!(mem.attention_chunk_size, Some(ATTENTION_CHUNK_SIZE));
                assert_eq!(
                    mem.stream_transformer_blocks,
                    strategy == MemoryStrategy::BoundedTransformerResidency
                );
                if strategy == MemoryStrategy::BoundedTransformerResidency {
                    assert_eq!(mem.transformer_window_size, Some(TRANSFORMER_WINDOW_SIZE));
                    assert_eq!(
                        resolve_window_size(&request, &contract, DIT_BLOCKS as usize).unwrap(),
                        Some(TRANSFORMER_WINDOW_SIZE as usize)
                    );
                }
                handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

                // Out-of-domain chunk size must be rejected.
                let mut bad_chunk = context.clone();
                bad_chunk.selection.parameters.attention_chunk_size =
                    Some(ATTENTION_CHUNK_SIZE / 2);
                assert!(matches!(
                    safety_check(&deferred_spec, &contract, &bad_chunk),
                    MemorySafetyDecision::Reject { .. }
                ));

                if strategy == MemoryStrategy::BoundedTransformerResidency {
                    let mut bad_window = context;
                    bad_window.selection.parameters.transformer_window_size = Some(3);
                    assert!(matches!(
                        safety_check(&deferred_spec, &contract, &bad_window),
                        MemorySafetyDecision::Reject { .. }
                    ));
                }
            }
        }
    }

    /// The axes come from the snapshot's own component configs, and a weights-free surface — the
    /// registry's sentinel path — publishes none at all.
    #[test]
    fn architecture_facts_are_read_from_the_snapshot_and_absent_without_one() {
        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let contract = weights_free_memory_strategy_contract(
            MODEL_ID,
            &LoadSpec::new(WeightsSource::Dir(tiny)),
        )
        .unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // The MINIATURE geometry, read from its own `transformer/config.json` — proof the
                // axes are read rather than restated from `production()` (32 heads x 128, 32 layers).
                attention_heads: Some(2),
                head_dim: Some(16),
                transformer_blocks: Some(2),
                // Unpatched latents.
                patch_size: Some(1),
                latent_channels: Some(8),
                // `vae/config.json`'s `scale_factor_spatial`.
                vae_spatial_scale: Some(16),
                vae_temporal_scale: None,
                activation_dtype_width: u32::try_from(compute_width()).ok(),
                attention_score_budget_elements: None,
            }
        );
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The registry's contract surface names a sentinel that is not on disk: nothing is resolved
        // there, so every axis stays undeclared.
        let surface = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(weights_free_memory_strategy_contract(MODEL_ID, &surface)
            .unwrap()
            .architecture_facts
            .is_empty());
    }

    /// No tier promotes any component, so no tier's receipt carries a floor.
    ///
    /// *Mutation that reds this:* returning a non-empty `component_precision_floors` from
    /// `loaded_tier` for any selection.
    #[test]
    fn no_tier_records_a_component_precision_floor() {
        for quant in [None, Some(Quant::Q8), Some(Quant::Q4)] {
            let mut spec = spec();
            if let Some(quant) = quant {
                spec = spec.with_quant(quant);
            }
            assert!(
                loaded_tier(&spec).component_precision_floors.is_empty(),
                "{quant:?}: a whole-pipeline tier promotes nothing"
            );
        }
    }

    #[test]
    fn references_are_extra_image_tokens_and_the_envelope_reports_them() {
        let g = admission_geometry();
        assert_eq!(g.max_side, 2752);
        // The 4:3 2400x1792 preset, NOT the 2752-wide one and NOT the 2048 square default.
        assert_eq!(g.max_preset_area, 2400 * 1792);
        assert!(g.max_preset_area > 2752 * 1536);
        assert!(g.max_preset_area > 2048 * 2048);
        assert_eq!(g.max_target_image_tokens, 150 * 112);
        assert_eq!(g.max_reference_images, 10);
        // A reference is FITTED to 1024² before it reaches the tower, so it is 64x64 tokens — NOT
        // the target's 150x112. *Mutation that reds this:* `tokens_per_max_reference: target_tokens`.
        assert_eq!(g.tokens_per_max_reference, 64 * 64);
        assert_eq!(g.pixels_per_token, 16);
        assert_eq!(g.max_batch, 8);
        assert_eq!(
            g.max_joint_tokens,
            TABLE_CONDITIONING_TOKENS + 150 * 112 + 10 * 64 * 64
        );
        assert_eq!(g.max_joint_tokens, 58_016, "256 + 16_800 + 10 x 4_096");
    }

    /// The Candle envelope must agree with the MLX twin's on every axis: the geometry a consumer
    /// gates on is a property of the model, not of the backend.
    #[test]
    fn the_admission_envelope_matches_the_mlx_twin() {
        let g = admission_geometry();
        assert_eq!(g.max_side, 2752);
        assert_eq!(g.pixels_per_token, PIXELS_PER_TOKEN);
        assert_eq!(image_tokens(2048, 2048), 128 * 128);
        assert_eq!(image_tokens(2752, 1536), 172 * 96);
    }

    #[test]
    fn references_are_priced_and_only_pid_tier_and_over_count_are_refused() {
        let spec = spec();
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(
            safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Accept
        );

        // References are priced, not refused — up to the count the joint layout can express.
        for count in [1_u32, MAX_REFERENCE_IMAGES as u32] {
            let mut referenced = fixture.context.clone();
            referenced.geometry.reference_count = count;
            referenced.has_reference = true;
            assert_eq!(
                safety_check(&spec, &contract, &referenced),
                MemorySafetyDecision::Accept,
                "{count} references must be admitted and priced"
            );
        }
        let mut too_many = fixture.context.clone();
        too_many.geometry.reference_count = MAX_REFERENCE_IMAGES as u32 + 1;
        too_many.has_reference = true;
        assert!(matches!(
            safety_check(&spec, &contract, &too_many),
            MemorySafetyDecision::Reject { .. }
        ));

        let mut pid = fixture.context.clone();
        pid.use_pid = true;
        assert!(matches!(
            safety_check(&spec, &contract, &pid),
            MemorySafetyDecision::Reject { .. }
        ));

        let mut crossed = fixture.context;
        crossed.selection.tier.quant = Some(Quant::Q4);
        assert!(matches!(
            safety_check(&spec, &contract, &crossed),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// A **transparent** reference must survive the admission -> execution round trip and be
    /// priced like an opaque one (sc-24111).
    ///
    /// Two halves, both load-bearing:
    ///
    /// * `geometry_from_request` (admission) and `memory_reference_count` (execution) must both
    ///   score the request at ONE reference, so the scope's geometry gate lets it through. When
    ///   `image_reference_count` scored `ReferenceRgba` at zero, admission at `reference_count: 1`
    ///   was followed by a hard refusal here — "references=0 does not fit admitted ...
    ///   references=1" — and an admission taken FROM the request priced the edit with zero
    ///   reference tokens.
    /// * the joint-token pricing must add exactly one `REFERENCE_FIT_TOKENS` block, the same block
    ///   an RGB reference adds: a transparent reference is fitted to `OUTPUT_RESOLUTION` like any
    ///   other.
    ///
    /// *Mutation that reds this:* drop `Conditioning::ReferenceRgba` from the `=> 1` arm of
    /// `gen_core::GenerationRequest::image_reference_count` (i.e. restore the `_ => 0` wildcard).
    #[test]
    fn a_transparent_reference_passes_the_geometry_gate_and_is_priced_like_an_opaque_one() {
        use gen_core::{Conditioning, GenerationRequest, Image, RgbaImage};

        let rgb_reference = || Conditioning::Reference {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            },
            strength: None,
        };
        let rgba_reference = || Conditioning::ReferenceRgba {
            image: RgbaImage {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 4],
            },
            strength: None,
        };

        let request_with = |conditioning: Vec<Conditioning>| GenerationRequest {
            prompt: "a red fox".into(),
            width: 2048,
            height: 2048,
            conditioning,
            ..Default::default()
        };

        // 1. Admission and execution agree, and agree with the RGB carrier.
        let transparent = request_with(vec![rgba_reference()]);
        let opaque = request_with(vec![rgb_reference()]);
        assert_eq!(
            gen_core_memory_wan::geometry_from_request(&transparent).reference_count,
            1,
            "admission must see one reference"
        );
        assert_eq!(
            transparent.memory_reference_count(),
            1,
            "execution must see the same one"
        );
        assert_eq!(
            gen_core_memory_wan::geometry_from_request(&transparent),
            gen_core_memory_wan::geometry_from_request(&opaque),
            "a transparent reference admits identically to an opaque one"
        );

        // 2. The scope's geometry gate accepts it, admitted from the request itself.
        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
            .unwrap()
            .pop()
            .unwrap();
        let mut context = fixture.context.clone();
        let admitted = gen_core_memory_wan::geometry_from_request(&transparent);
        context.geometry.width = admitted.width;
        context.geometry.height = admitted.height;
        context.geometry.batch = admitted.batch;
        // `geometry_from_request` reports `frames: 0` for a still-image request while the scope
        // compares against its own `default_frames`; that axis is not what this test is about, so
        // the fixture's value stands and the reference axis is the only one under test.
        context.geometry.reference_count = admitted.reference_count;
        context.has_reference = true;
        assert_eq!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept,
            "a one-reference transparent edit must be admitted"
        );

        let mut handle = registered_prepare_execution(&spec, &contract, &context)
            .unwrap()
            .expect("this provider prepares an execution handle");
        let mut planned_executing = transparent.clone();
        handle.apply_to_request(&mut planned_executing).expect(
            "the admitted transparent-reference request must pass execution request application",
        );
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        // 3. ...and it is priced with exactly one fitted reference block. This crate publishes the
        // per-reference cost on the admission geometry rather than through a `joint_tokens`
        // helper, so the claim is stated against that: the request's reference count times the
        // published per-reference token cost.
        let geometry = admission_geometry();
        assert_eq!(geometry.tokens_per_max_reference, REFERENCE_FIT_TOKENS);
        assert_eq!(
            transparent.memory_reference_count() as u64 * geometry.tokens_per_max_reference,
            REFERENCE_FIT_TOKENS,
            "a transparent reference costs one fitted block, like every other reference"
        );
        assert_eq!(
            opaque.memory_reference_count(),
            transparent.memory_reference_count(),
            "and exactly what the opaque carrier costs"
        );
    }

    #[test]
    fn bounded_decode_publishes_a_domain_and_refuses_everything_outside_it() {
        assert!(DECODE_TILE_EDGES.contains(&crate::pipeline::DECODE_TILE_EDGE));
        for edge in DECODE_TILE_EDGES {
            assert!(validate_decode(MODEL_ID, Some(*edge), Some(DECODE_OVERLAP)).is_ok());
        }
        assert!(validate_decode(MODEL_ID, Some(1024), Some(DECODE_OVERLAP)).is_err());
        assert!(
            validate_decode(MODEL_ID, Some(crate::pipeline::DECODE_TILE_EDGE), Some(96)).is_err()
        );
        assert!(validate_decode(MODEL_ID, None, Some(DECODE_OVERLAP)).is_err());
        assert!(validate_decode(MODEL_ID, Some(crate::pipeline::DECODE_TILE_EDGE), None).is_err());
    }

    #[test]
    fn prepared_execution_handle_configures_requests_and_validates_decode_domain() {
        use candle_gen::gen_core::{PhaseObserver as _, Precision};

        let spec = spec();
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedDecode,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            gen_core::MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        context.selection.parameters.decode_tile_edge = Some(crate::DECODE_TILE_EDGE);
        context.selection.parameters.decode_overlap = Some(DECODE_OVERLAP);
        let mut handle = registered_prepare_execution(&spec, &contract, &context)
            .unwrap()
            .expect("qwen21 opens execution handle");
        let mut request = gen_core::GenerationRequest {
            width: context.geometry.width,
            height: context.geometry.height,
            count: context.geometry.batch,
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();
        assert!(request.memory.is_some_and(|m| m.tile_vae_decode));
        {
            let mut observer = handle
                .execution()
                .observer()
                .with_decode_validator(qwen21_decode_validator(MODEL_ID));
            assert!(observer
                .on_configure_decode(crate::DECODE_TILE_EDGE, DECODE_OVERLAP, context.geometry)
                .is_ok());
            assert!(observer
                .on_configure_decode(
                    crate::DECODE_TILE_EDGE,
                    DECODE_OVERLAP + 8,
                    context.geometry
                )
                .is_err());
        }
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        assert!(handle.finish(gen_core::MemoryRunOutcome::Complete).is_err());
    }

    /// The derived tier ladder is owned by the MLX crate and is not duplicated here, but the
    /// *shape* it predicts must hold on this backend's pricing too: the text encoder is priced over
    /// the loaded prefix only, and a packed tier's integer codes price at their stored width.
    #[test]
    fn the_text_encoder_is_priced_over_the_loaded_prefix_only() {
        use candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let te = tmp.path().join("text_encoder");
        std::fs::create_dir_all(&te).unwrap();
        let mut map: HashMap<String, Tensor> = HashMap::new();
        map.insert(
            "model.language_model.layers.0.mlp.up_proj.weight".into(),
            Tensor::zeros((8, 4), DType::F32, &Device::Cpu).unwrap(),
        );
        map.insert(
            // Never loaded on this route.
            "model.visual.blocks.0.attn.qkv.weight".into(),
            Tensor::zeros((64, 64), DType::F32, &Device::Cpu).unwrap(),
        );
        map.insert(
            "lm_head.weight".into(),
            Tensor::zeros((64, 64), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&map, te.join("model.safetensors")).unwrap();

        let loaded = component_bytes(MODEL_ID, &te, 4, &|name: &str| {
            name.starts_with(crate::loader::TEXT_ENCODER_PREFIX)
        })
        .unwrap();
        let everything = component_bytes(MODEL_ID, &te, 4, &|_| true).unwrap();
        assert_eq!(loaded, 8 * 4 * 4, "only the language tower is materialized");
        assert!(
            loaded < everything,
            "the vision tower and lm_head must not be charged"
        );
    }

    /// A packed tier's u32 codes are integers: they price at their stored width whatever float
    /// width the build materializes at, which is what makes one pricing function serve all tiers.
    #[test]
    fn packed_codes_price_at_their_stored_width() {
        use candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("transformer");
        std::fs::create_dir_all(&dir).unwrap();
        let mut map: HashMap<String, Tensor> = HashMap::new();
        map.insert(
            "img_in.weight".into(),
            Tensor::zeros((8, 8), DType::U32, &Device::Cpu).unwrap(),
        );
        map.insert(
            "img_in.scales".into(),
            Tensor::zeros((8, 1), DType::BF16, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&map, dir.join("model.safetensors")).unwrap();

        let at_bf16 = component_bytes(MODEL_ID, &dir, 2, &|_| true).unwrap();
        let at_f32 = component_bytes(MODEL_ID, &dir, 4, &|_| true).unwrap();
        assert_eq!(at_bf16, 8 * 8 * 4 + 8 * 2, "codes u32, scales bf16");
        assert_eq!(
            at_f32,
            8 * 8 * 4 + 8 * 4,
            "only the float scales follow the compute width"
        );
        // A tier is one width: the q4 tier's tower is q4, not a promoted q8.
        assert_eq!(crate::quant::Tier::Q4.text_encoder_bits(), Some(4));
        assert_eq!(
            crate::quant::Tier::Q4.text_encoder_bits(),
            crate::quant::Tier::Q4.transformer_bits()
        );
    }

    /// **Every float component is priced at ONE width — the tower included** (sc-24114). Before
    /// this the tower was read and priced at f32 on every backend, which put the candle bf16
    /// resident set ~14 GiB above the derivation the SceneWorks floors were taken from.
    ///
    /// Stated at an explicit width on the all-float dense tiny snapshot, where halving the width
    /// must exactly halve every component — the CPU lane's own compute width is 4, which is the
    /// very number the tower used to be hard-wired to, so `asset_facts()` alone could not tell the
    /// two apart there. The production inventory is then held to the compute width.
    ///
    /// *Mutation that reds this:* pricing `text_encoder/` at a literal `4` again inside
    /// `asset_facts_at` (the tower's bf16 bytes stop being half its f32 bytes).
    #[test]
    fn the_tower_is_priced_at_the_compute_width_like_every_other_component() {
        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let at_bf16 = asset_facts_at(MODEL_ID, &tiny, 2).unwrap();
        let at_f32 = asset_facts_at(MODEL_ID, &tiny, 4).unwrap();
        assert!(at_bf16.conditioning_bytes > 0);
        assert_eq!(
            at_bf16.conditioning_bytes * 2,
            at_f32.conditioning_bytes,
            "the tower follows the float width like the DiT and the VAE"
        );
        assert_eq!(at_bf16.transformer_bytes * 2, at_f32.transformer_bytes);
        assert_eq!(at_bf16.decoder_bytes * 2, at_f32.decoder_bytes);
        assert_eq!(at_bf16.base_bytes * 2, at_f32.base_bytes);

        // The production inventory is the compute-width one, and the compute width is the
        // loaded tower's dtype.
        let spec = LoadSpec::new(WeightsSource::Dir(tiny.clone()));
        let contract = memory_strategy_contract(MODEL_ID, &spec).unwrap();
        assert_eq!(
            contract.asset_facts,
            asset_facts_at(MODEL_ID, &tiny, compute_width()).unwrap()
        );
        assert_eq!(
            compute_width(),
            crate::loader::compute_dtype().size_in_bytes() as u64
        );
        // On the production device: a GPU build prices its GPU's bf16, while a CPU device is held
        // at f32 on every build (`loader::compute_dtype_on`; candle's CPU backend has no bf16
        // matmul), so loading onto `Device::Cpu` here would compare the wrong pair on CUDA/Metal.
        let device = candle_gen::default_device().unwrap();
        let tower = crate::loader::load_text_encoder(&tiny, &device).unwrap();
        assert_eq!(
            tower.dtype().size_in_bytes() as u64,
            compute_width(),
            "the priced width is the width the tower is actually materialized at"
        );
    }
    /// sc-24157: a non-empty adapter stack is priced, never admitted as free. LoRA rides as a
    /// typed auxiliary `AdapterStack` component worth its file bytes, outside `base_bytes`, with
    /// `OverlayBytes` in the formula; a LoHa is Folded (zero resident) and charged only its
    /// load-time fold transient, as an evicted `AdapterStack` component; an unsizable adapter and
    /// a LoHa on a packed tier are refused.
    #[test]
    fn a_non_empty_adapter_stack_prices_a_resident_overlay() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use std::collections::HashMap;

        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let plain = LoadSpec::new(WeightsSource::Dir(tiny.clone()));
        let base = memory_strategy_contract(MODEL_ID, &plain).unwrap();
        assert_eq!(base.asset_facts.overlay_bytes, 0);
        assert!(!base.formula.uses(MemoryFormulaVariable::OverlayBytes));

        let temp = tempfile::tempdir().unwrap();
        let dev = candle_core::Device::Cpu;
        let lora = temp.path().join("lora.safetensors");
        let tensors: HashMap<String, candle_core::Tensor> = HashMap::from([
            (
                "transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
                candle_core::Tensor::zeros((2, 32), candle_core::DType::F32, &dev).unwrap(),
            ),
            (
                "transformer_blocks.0.attn.to_q.lora_B.weight".to_owned(),
                candle_core::Tensor::zeros((32, 2), candle_core::DType::F32, &dev).unwrap(),
            ),
        ]);
        candle_core::safetensors::save(&tensors, &lora).unwrap();
        // sc-24163: the installer holds the 2·32 + 32·2 factor elements in f32, plus a copy at the
        // compute width when that is narrower (none on the f32 CPU lane). Not the file length.
        let prepared = if compute_width() == 4 {
            0
        } else {
            compute_width()
        };
        let lora_bytes = 128 * (4 + prepared);

        let adapted = plain.clone().with_adapters(vec![AdapterSpec::new(
            lora.clone(),
            1.0,
            AdapterKind::Lora,
        )]);
        let contract = memory_strategy_contract(MODEL_ID, &adapted).unwrap();
        assert_eq!(contract.asset_facts.overlay_bytes, lora_bytes);
        assert!(contract.asset_facts.overlay_bytes > 0);
        assert_eq!(
            contract.asset_facts.base_bytes, base.asset_facts.base_bytes,
            "the overlay is declared beside the base, never inside it"
        );
        assert!(contract.formula.uses(MemoryFormulaVariable::OverlayBytes));
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );
        assert!(
            contract.total_resident_bytes() > base.total_resident_bytes(),
            "the adapted load must cost more than the plain one"
        );

        // A LoHa over two projections of different size: `to_k` [32, 32] and `img_mlp.out`
        // [out=32, in=64]. It is Folded (nothing resident once loaded), and its fold is a
        // load-time transient of the LARGEST projection's `out·in·(3·4 + storage)` — not its file
        // bytes, and not a sum over projections.
        let loha = temp.path().join("loha.safetensors");
        let mut loha_tensors = HashMap::new();
        for (target, out_f, in_f) in [
            ("transformer_blocks.0.attn.to_k", 32, 32),
            ("transformer_blocks.0.img_mlp.out", 32, 64),
        ] {
            for (factor, shape) in [
                ("hada_w1_a", (out_f, 2)),
                ("hada_w1_b", (2, in_f)),
                ("hada_w2_a", (out_f, 2)),
                ("hada_w2_b", (2, in_f)),
            ] {
                loha_tensors.insert(
                    format!("{target}.{factor}"),
                    candle_core::Tensor::zeros(shape, candle_core::DType::F32, &dev).unwrap(),
                );
            }
        }
        candle_core::safetensors::save(&loha_tensors, &loha).unwrap();
        let fold_transient = 32 * 64 * (3 * 4 + compute_width());
        let stacked = plain.clone().with_adapters(vec![
            AdapterSpec::new(lora.clone(), 1.0, AdapterKind::Lora),
            AdapterSpec::new(loha.clone(), 0.5, AdapterKind::Lora),
        ]);
        assert_eq!(
            adapter_overlay(MODEL_ID, &stacked, &tiny, crate::quant::Tier::Bf16).unwrap(),
            AdapterOverlay {
                residual_bytes: lora_bytes,
                loha_fold_transient_bytes: fold_transient,
            }
        );
        let contract = memory_strategy_contract(MODEL_ID, &stacked).unwrap();
        assert_eq!(
            contract.asset_facts.overlay_bytes,
            lora_bytes + fold_transient
        );
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );
        let components = contract.resident_components();
        assert_eq!(components.len(), 2, "{components:?}");
        assert_eq!(
            components[0].steady_state_bytes(),
            lora_bytes,
            "the residual stack stays for the whole render"
        );
        assert_eq!(components[1].resident_bytes, fold_transient);
        assert_eq!(
            components[1].steady_state_bytes(),
            0,
            "a folded LoHa retains nothing once the DiT is loaded"
        );
        let loha_only = plain.clone().with_adapters(vec![AdapterSpec::new(
            loha.clone(),
            1.0,
            AdapterKind::Lora,
        )]);
        let contract = memory_strategy_contract(MODEL_ID, &loha_only).unwrap();
        assert_eq!(contract.asset_facts.overlay_bytes, fold_transient);
        assert!(contract.conformance_errors().is_empty());
        assert_eq!(contract.evicted_component_bytes(), fold_transient);
        match adapter_overlay(MODEL_ID, &stacked, &tiny, crate::quant::Tier::Q4) {
            Err(gen_core::Error::Unsupported(message)) => {
                assert!(
                    message.contains("LoHa") && message.contains("q4"),
                    "{message}"
                )
            }
            other => panic!("LoHa on a packed tier must be refused, got {other:?}"),
        }

        let missing = plain.with_adapters(vec![AdapterSpec::new(
            temp.path().join("absent.safetensors"),
            1.0,
            AdapterKind::Lora,
        )]);
        assert!(
            memory_strategy_contract(MODEL_ID, &missing).is_err(),
            "an unsizable adapter fails closed"
        );
    }

    // ── sc-25905: the prefix KV cache, priced per request ───────────────────────────────────────

    /// One prompt branch's **priced** cache bytes at `element_width`, derived here from the
    /// tensors the cache stores rather than read from the function under test: K and V (2) for
    /// every block of the production DiT, each `[1, heads, prefix_tokens, head_dim]`, over the
    /// priced prefix — 1024 text rows plus 4920 tokens per reference.
    fn derived_branch_kv_bytes(reference_count: u32, element_width: u64) -> u64 {
        let cfg = crate::config::TransformerConfig::production();
        let inner = (cfg.num_attention_heads * cfg.attention_head_dim) as u64;
        let prefix_tokens = 1024 + reference_count as u64 * 4920;
        2 * cfg.num_layers as u64 * prefix_tokens * inner * element_width
    }

    /// One prompt branch's target RoPE rows: `cos` and `sin` (2), `[target_tokens, head_dim / 2]`
    /// each, f32 (4 bytes) on every device.
    fn derived_branch_rope_bytes(width: u32, height: u32) -> u64 {
        let cfg = crate::config::TransformerConfig::production();
        let target_tokens = (width as u64 / 16) * (height as u64 / 16);
        2 * target_tokens * (cfg.attention_head_dim as u64 / 2) * 4
    }

    /// The story's first acceptance criterion on this lane: with the cache on, a `k`-reference
    /// request's demand exceeds its cache-shed demand by exactly the derived cache bytes for its
    /// priced prefix (the K/V at the lane's compute width, plus the target RoPE rows the cache
    /// keeps), and by twice that when a negative branch runs; with the cache shed it is the
    /// caller's own number, untouched.
    ///
    /// The element width follows the lane: f32 on the CPU lane this test runs on by default, bf16
    /// under `--features cuda` / `--features metal`. Both widths are held through the `_at` seam
    /// on every lane.
    ///
    /// *Mutations that red this:* dropping the cache term from the cached demand; not doubling it
    /// under a negative branch; pricing the prefix at the target's tokens, or a reference at the
    /// target's token count or at the square 4096 instead of the 4920 bound; pricing the text at
    /// the envelope's 256 rows; hard-coding the bf16 width (the CPU lane's cache is twice that).
    #[test]
    fn a_cached_request_is_priced_at_the_shed_demand_plus_its_derived_cache_bytes() {
        let lane_width = crate::loader::compute_dtype().size_in_bytes() as u64;
        assert_eq!(compute_width(), lane_width);
        assert_eq!(compute_width_on(&candle_core::Device::Cpu), 4);
        let cfg = crate::config::TransformerConfig::production();
        // Any cache-shed demand: this crate does not own that number, the caller does.
        for shed in [0_u64, 7_585_398_784, 12_514_050_048] {
            for (width, height) in [(2048_u32, 2048_u32), (2400, 1792)] {
                for references in [0_u32, 1, 2, 10] {
                    for negative in [false, true] {
                        let tag = format!(
                            "{width}x{height} refs={references} negative={negative} shed={shed}"
                        );
                        let demand = |kv_cache| {
                            request_demand_bytes(
                                kv_cache, shed, width, height, references, negative,
                            )
                        };
                        assert_eq!(demand(PrefixKvCacheMode::Prefill), shed, "{tag}");
                        let branches = if negative { 2 } else { 1 };
                        let kv = derived_branch_kv_bytes(references, lane_width);
                        let rope = derived_branch_rope_bytes(width, height);
                        assert_eq!(
                            demand(PrefixKvCacheMode::Cached) - shed,
                            branches * (kv + rope),
                            "{tag}: the cached demand is the shed demand plus the derived bytes"
                        );
                        assert_eq!(
                            prefix_kv_cache_bytes(references, negative),
                            branches * kv,
                            "{tag}: the priced K/V figure"
                        );
                        for element_width in [2_u64, 4] {
                            let kv = derived_branch_kv_bytes(references, element_width);
                            assert_eq!(
                                prefix_kv_cache_bytes_at(element_width, references, negative),
                                branches * kv,
                                "{tag} at {element_width} B/element"
                            );
                            assert_eq!(
                                prefix_kv_cache_demand_bytes_at(
                                    element_width,
                                    width,
                                    height,
                                    references,
                                    negative
                                ),
                                branches * (kv + rope),
                                "{tag} at {element_width} B/element"
                            );
                            // The figure the generator holds a cached render to is this same
                            // number on the released checkpoints' shape.
                            assert_eq!(
                                prefix_kv_cache_model_bytes(
                                    cfg.num_layers as u64,
                                    (cfg.num_attention_heads * cfg.attention_head_dim) as u64,
                                    cfg.attention_head_dim as u64,
                                    element_width,
                                    &vec![1024 + references as u64 * 4920; branches as usize],
                                    (width as u64 / 16) * (height as u64 / 16),
                                ),
                                branches * (kv + rope),
                                "{tag} at {element_width} B/element"
                            );
                        }
                    }
                }
            }
        }
        // The figures the docs quote, at bf16: 0.5 MiB per prefix token, so 0.5 GiB for the
        // 1024-row text bound, 2.40 GiB more per reference, 24.5 GiB at ten; f32 doubles them.
        const MIB: u64 = 1 << 20;
        assert_eq!(prefix_kv_cache_bytes_at(2, 0, false), 512 * MIB);
        assert_eq!(prefix_kv_cache_bytes_at(2, 1, false), (512 + 2460) * MIB);
        assert_eq!(prefix_kv_cache_bytes_at(2, 10, false), (512 + 24_600) * MIB);
        assert_eq!(
            prefix_kv_cache_bytes_at(4, 10, true),
            4 * (512 + 24_600) * MIB
        );
        // The envelope's token accounting is untouched: prefix plus target, at 256 and 4096.
        let g = admission_geometry();
        assert_eq!(
            prefix_tokens(TABLE_CONDITIONING_TOKENS, g.max_reference_images)
                + g.max_target_image_tokens,
            g.max_joint_tokens
        );
        assert_eq!(g.max_joint_tokens, 58_016);
        assert_eq!(g.tokens_per_max_reference, 4096);
        assert_eq!(DIT_BLOCKS as usize, cfg.num_layers);
        assert_eq!(
            DIT_INNER as usize,
            cfg.num_attention_heads * cfg.attention_head_dim
        );
        assert_eq!(
            DIT_ROPE_BYTES_PER_TOKEN as usize,
            2 * (cfg.attention_head_dim / 2) * 4
        );
        // The bounds are bounds: never below what the envelope assumes.
        const { assert!(PREFIX_KV_CACHE_CONDITIONING_TOKENS >= TABLE_CONDITIONING_TOKENS) };
        const { assert!(PREFIX_KV_CACHE_REFERENCE_TOKENS >= REFERENCE_FIT_TOKENS) };
    }

    /// The per-reference bound is derived, not guessed: over every source aspect ratio the fit
    /// can be asked for, the largest latent grid `reference_target_size` produces **that the
    /// released Qwen3-VL processor accepts unchanged** (`reference_fit`'s refusal rule: the
    /// processor's `smart_resize` must not rebind it — sides within 200:1, pixels within
    /// `[256², 4096²]`) is 4920 tokens, at the 13120×96 fit.
    ///
    /// *Mutations that red this:* pricing a reference at the square 4096; any constant below the
    /// searched maximum.
    #[test]
    fn the_priced_reference_bound_is_the_largest_fitted_grid() {
        let processor = candle_llm::image::Qwen35ImageProcessor::default();
        assert_eq!(
            (processor.min_pixels, processor.max_pixels),
            (256 * 256, 4096 * 4096),
            "the released processor's pixel budget"
        );
        let fitted_tokens = |width: u32, height: u32| -> Option<u64> {
            let (fit_w, fit_h) = crate::reference::reference_target_size(
                (width, height),
                crate::config::OUTPUT_RESOLUTION,
            )
            .ok()?;
            let unchanged = processor
                .smart_resize(fit_h as usize, fit_w as usize)
                .is_ok_and(|resized| resized == (fit_h as usize, fit_w as usize));
            unchanged.then(|| image_tokens(fit_w, fit_h))
        };
        // Every ratio w/h with h <= 128 up to past the processor's 200:1 limit, both orientations
        // (the fit is symmetric, so the transposed scan must agree).
        let (mut best, mut witness) = (0, (0, 0));
        for short in 1..=128_u32 {
            for long in short..=short * 201 {
                for (width, height) in [(long, short), (short, long)] {
                    if let Some(tokens) = fitted_tokens(width, height) {
                        if tokens > best {
                            (best, witness) = (tokens, (width, height));
                        }
                    }
                }
            }
        }
        assert_eq!(
            best, PREFIX_KV_CACHE_REFERENCE_TOKENS,
            "witness {witness:?}"
        );
        assert_eq!(best, 4920);
        assert_eq!(
            crate::reference::reference_target_size((819, 5), 1024).unwrap(),
            (13_120, 96)
        );
        assert_eq!(fitted_tokens(819, 5), Some(4920));
        assert_eq!(fitted_tokens(1024, 1024), Some(REFERENCE_FIT_TOKENS));
        assert_eq!(fitted_tokens(16, 9), Some(4128));
        // Past 200:1 the processor refuses the fit, so no reference reaches the DiT there.
        assert_eq!(fitted_tokens(40_000, 100), None);
    }

    /// A cached request is held to its price, on its boundaries: at the priced prefix it is
    /// within bound, one token past it it is not, and a generator that computes wider than the
    /// build prices is over as soon as its real bytes exceed the priced ones.
    ///
    /// *Mutations that red this:* comparing with `>=` (the at-bound request sheds); checking only
    /// the positive branch; pricing the comparison at the model's own compute width instead of
    /// the build's (the wide load is never caught); ignoring the reference bound.
    #[test]
    fn a_cached_request_past_its_priced_prefix_is_an_overflow() {
        use candle_core::DType;
        let cfg = crate::config::TransformerConfig::production();
        let target = image_tokens(2048, 2048);
        let lane = crate::loader::compute_dtype();
        let lane_width = lane.size_in_bytes() as u64;
        let check = |dtype, prefixes: &[u64], references| {
            prefix_kv_cache_overflow(&cfg, dtype, prefixes, references, target)
        };
        let per_token = |width: u64| 2 * 32 * 4096 * width;
        let rope = derived_branch_rope_bytes(2048, 2048);

        // Text-to-image at the lane's own dtype: the bound is the 1024 text rows.
        assert_eq!(check(lane, &[1024], 0), None);
        assert_eq!(check(lane, &[12], 0), None);
        assert_eq!(
            check(lane, &[1025], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 1025 * per_token(lane_width) + rope,
                priced_bytes: 1024 * per_token(lane_width) + rope,
            })
        );
        // Two branches: the sum is what is held.
        assert_eq!(check(lane, &[1025, 1023], 0), None);
        assert_eq!(
            check(lane, &[1024, 1025], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 2049 * per_token(lane_width) + 2 * rope,
                priced_bytes: 2048 * per_token(lane_width) + 2 * rope,
            })
        );
        // References: each is priced at 4920 tokens.
        assert_eq!(check(lane, &[1024 + 2 * 4920], 2), None);
        assert!(check(lane, &[1025 + 2 * 4920], 2).is_some());
        assert!(check(lane, &[1024 + 2 * 4920], 1).is_some());
        // A model computing at a dtype other than the build's priced one is compared in bytes:
        // an f32 model on a bf16-priced build is over from half the priced prefix, and a bf16
        // model on an f32-priced build has twice the room.
        let (narrow_at, wide_at) = (1024 * lane_width / 2, 1024 * lane_width / 4);
        assert_eq!(check(DType::BF16, &[narrow_at], 0), None);
        assert!(check(DType::BF16, &[narrow_at + 1], 0).is_some());
        assert_eq!(check(DType::F32, &[wide_at], 0), None);
        assert_eq!(
            check(DType::F32, &[wide_at + 1], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: (wide_at + 1) * per_token(4) + rope,
                priced_bytes: 1024 * per_token(lane_width) + rope,
            })
        );
    }

    /// The cache is priced per request and is **not** part of the memory contract: for both ids
    /// the weights-free contract is the one published before sc-25905 — the same phase envelope
    /// over the same five variables, no resident component, the same calibration identity — so
    /// nothing a consumer reads as "minimum to run" can have moved.
    ///
    /// *Mutation that reds this:* declaring the cache in the contract (a resident component, a
    /// `ComponentPhaseEnvelope`, an `OverlayBytes` variable or an overlay byte count).
    #[test]
    fn the_prefix_kv_cache_is_not_part_of_the_memory_contract() {
        for (id, fingerprint) in [
            (MODEL_ID, "qwen-image-2-1-candle-derived-2026-09-22-v1"),
            (
                TURBO_MODEL_ID,
                "qwen-image-2-1-turbo-candle-derived-2026-10-13-v1",
            ),
        ] {
            let contract = weights_free_memory_strategy_contract(id, &spec()).unwrap();
            assert_eq!(
                contract.formula,
                MemoryFormulaKind::PhaseEnvelope {
                    phases: vec![
                        MemoryPhase::Conditioning,
                        MemoryPhase::Denoise,
                        MemoryPhase::Decode,
                    ],
                    variables: vec![
                        MemoryFormulaVariable::AssetBytes,
                        MemoryFormulaVariable::PixelCount,
                        MemoryFormulaVariable::BatchCount,
                        MemoryFormulaVariable::ConditioningTokenCount,
                        MemoryFormulaVariable::DecodeTileArea,
                        MemoryFormulaVariable::AttentionChunkSize,
                    ],
                },
                "{id}"
            );
            assert!(contract.resident_components().is_empty(), "{id}");
            assert_eq!(contract.asset_facts, MemoryAssetFacts::default(), "{id}");
            assert_eq!(contract.total_resident_bytes(), 0, "{id}");
            assert_eq!(
                contract
                    .calibration
                    .as_ref()
                    .map(|c| c.fingerprint.as_str()),
                Some(fingerprint),
                "{id}: the calibration identity names the default execution, which is unchanged"
            );
            assert_eq!(
                contract.resident_request_memory,
                ResidentRequestMemory::PreserveLoadDefaults,
                "{id}"
            );
        }
    }

    /// A request that selects nothing runs prefill; a selection is read off the request's memory
    /// block; and both engine ids declare exactly the two modes, so the shared floor admits a
    /// selection instead of refusing it.
    ///
    /// *Mutations that red this:* defaulting an unset request to `Cached`; ignoring the request's
    /// selection; declaring only one mode (the other is refused at `validate`).
    #[test]
    fn the_prefix_kv_cache_is_a_declared_request_selection_and_unset_is_prefill() {
        use gen_core::{GenerationMemory, GenerationRequest};
        let request = |memory: Option<GenerationMemory>| GenerationRequest {
            prompt: "a red fox".into(),
            width: 1024,
            height: 1024,
            memory,
            ..Default::default()
        };
        assert_eq!(
            prefix_kv_cache_for(&request(None)),
            PrefixKvCacheMode::Prefill
        );
        assert_eq!(
            prefix_kv_cache_for(&request(Some(GenerationMemory::default()))),
            PrefixKvCacheMode::Prefill
        );
        for mode in PrefixKvCacheMode::ALL {
            let selected = request(Some(GenerationMemory {
                prefix_kv_cache: Some(mode),
                ..Default::default()
            }));
            assert_eq!(prefix_kv_cache_for(&selected), mode);
            for descriptor in [crate::descriptor(), crate::descriptor_turbo()] {
                assert!(descriptor
                    .capabilities
                    .execution
                    .declaration_errors()
                    .is_empty());
                descriptor
                    .capabilities
                    .validate_request(descriptor.id, &selected)
                    .unwrap_or_else(|error| {
                        panic!("{}: {mode:?} must be admitted: {error}", descriptor.id)
                    });
            }
        }
    }
}
