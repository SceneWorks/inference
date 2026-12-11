//! Qwen-Image 2.1 MLX request-memory contract and the **derived** memory model behind it
//! (sc-24112).
//!
//! Three rungs are implemented and declared; two are classified rather than implied by the shared
//! ladder order:
//!
//! | rung | strategy | this provider |
//! |---|---|---|
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — `Residency::from_policy` loads the Qwen3 tower, encodes, drops it, then loads the DiT + VAE |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | **implemented** — [`crate::pipeline::decode_tiling`] → `QwenImage21Vae::decode_rgba_tiled` |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | **implemented** — block-causal chunked attention via [`mlx_gen::attention::AttentionOp`] (`AttnPolicy::dense().with_plan(...)`), bounding score scratch across causal text segments, bidirectional image segments, target rows, and cached decode |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | **implemented** — windowed DiT block streaming via [`mlx_gen::block_stack::MlxBlockStack`] (`LoadShape::DeferredMaterialization`) |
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
//! The cache ([`crate::pipeline::KvCacheMode`], sc-25903) holds K and V for every block over the
//! block-causal **prefix** — the prompt rows and every reference image — at the width the DiT
//! computes in, once per prompt branch. **The width follows the tier, and a packed tier is the
//! wide one** ([`derived::dit_compute_width`]): the bf16 tier computes in bf16 (0.5 MiB per prefix
//! token), q8 and q4 compute in **f32** (1 MiB per token), because a packed Linear has no dense
//! weight dtype for the forward to follow. The cache is activations, not weights: quantizing the
//! weights does not shrink it, it doubles it.
//!
//! **Every cache figure here is derived — exact tensor arithmetic over the shapes the cache
//! stores — and none is measured.** The shape of the peak is a derived bound too, checked on the
//! CPU device against the tiny fixture and never on a real checkpoint: the extract evaluation's
//! peak is at most the prefill forward's peak plus the caches plus the target RoPE rows each cache
//! keeps, and every later evaluation carries the target-only transient plus the caches, which is
//! lower. The epic's terminal story measures one cached ten-reference render; until then nothing
//! here is evidence.
//!
//! ## What is priced: an upper bound
//!
//! The real prefix is known only once the prompt is tokenized and the references are fitted, so
//! the surcharge ([`derived::prefix_kv_cache_demand_bytes`]) is priced over two published bounds,
//! both of which err **high**:
//!
//! * [`derived::PREFIX_KV_CACHE_CONDITIONING_TOKENS`] (1024) text rows per branch — chosen, not
//!   measured; a typical prompt is a small fraction of it;
//! * [`derived::PREFIX_KV_CACHE_REFERENCE_TOKENS`] (4920) per reference — the largest grid any
//!   aspect ratio fits to, 20% above the square 4096.
//!
//! So at bf16 the surcharge is 0.5 GiB with no reference, 2.40 GiB more per reference and
//! 24.5 GiB at ten; at q8 / q4 it is 1.0, 4.80 and 49.0 GiB; doubled when a negative branch runs;
//! plus the target RoPE rows (8 MiB per branch at 2048²).
//!
//! The generator **holds a cached render to that price**
//! ([`prefix_kv_cache_overflow`]): with the real layouts in hand it computes what the caches would
//! hold, and a request past its priced figure — a prompt branch over the text bound, or a
//! checkpoint that computes wider than its tier is priced at — runs **prefill** instead. It is
//! never cached above its price and never failed; the render's report carries the two byte counts
//! (`PrefixKvCacheReport::overflow`) and a [`PREFIX_KV_CACHE_OVERFLOW_WARNING`] warning.
//!
//! ## What the cache did not move
//!
//! [`derived::activation_bytes`], [`derived::request_transient_budget_bytes`],
//! [`derived::table_for`], [`derived::default_path_peak_max_bytes_for`] and every floor built on
//! them are the cache-shed figures; the cache adds nothing to them (they keep
//! [`derived::TABLE_CONDITIONING_TOKENS`] and [`derived::REFERENCE_FIT_TOKENS`]; only the
//! surcharge uses the bounds above). A request that selects nothing runs prefill under that
//! budget.
//!
//! ## The packed tiers' denoise is priced at f32 (sc-25909)
//!
//! The same width rule holds for the DiT's activations, not only for the cache:
//! [`derived::dit_activation_bytes`] prices every hidden tensor at [`derived::dit_compute_width`],
//! so a q8 / q4 request's denoise is priced at f32. Until sc-25909 it was priced at bf16 on every
//! tier — at ten references and 2048² a 10.57 GiB denoise against the 21.12 GiB the packed tiers'
//! f32 tensors hold — and the cache-shed budget `PrefixKvCacheMode::select` compares was low by
//! the difference. **Every bf16 figure is unchanged, to the byte**, and so is every floor and
//! every admissible-square peak (the decode head binds at the largest-area preset on every tier).
//! What moved, on q8 / q4 only, for both ids: the 2048² table row (6.06 → 6.10 GiB bounded
//! activation; the f32 denoise overtakes the bounded decode there) and the cache-shed request
//! budget wherever the denoise is the largest term — 2048² with no reference (7.06 → 7.10 GiB),
//! three or more references at a preset (ten at 2048²: 11.58 → 22.12 GiB), six or more at 1024²
//! or 512². The published `activation_dtype_width` architecture fact follows the same width.
//!
//! ## Who decides, and what the engine does not check
//!
//! A caller that has room selects [`PrefixKvCacheMode::Cached`] (`PrefixKvCacheMode::select` is
//! the comparison), and the generator then bounds the request at the cached figure
//! ([`AllocatorBounds::enter_retaining`]); a request that fits only without the cache is admitted
//! and runs prefill; a request that fits neither is refused exactly as before. The cache is
//! independent of every rung — the surcharge is the same number whichever rung the request runs
//! under — so a planner that wants the cache shed **last** tries each rung with the cache before
//! any rung without it. Which path ran is reported on `GenerationReport::prefix_kv_cache`.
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
//! * The cache-shed budget still assumes [`derived::TABLE_CONDITIONING_TOKENS`] (256) text rows
//!   and a square [`derived::REFERENCE_FIT_TOKENS`] (4096) per reference — pre-existing, errs
//!   **low** for a long prompt or an extreme-aspect reference, and untouched here.
//! * If a `Cached` request sheds at the bound, its allocator bound was installed for the cached
//!   figure before the layouts were known and stays there: higher than the prefill run needs,
//!   never lower.
//!
//! # Everything numeric here is DERIVED, never measured
//!
//! [`derived`] publishes a closed-form estimate of resident weights and of the warm activation
//! transient for every tier at every preset. It is built from **parameter counts × dtype width** and
//! from a **structural count of the live tensors** in this crate's own ported forward — nothing in
//! this file is an on-device observation, and this provider therefore registers **no**
//! [`mlx_gen::gen_core::ActivationMemoryRegistration`]: that carrier's contract is explicit that
//! "providers publish only real on-device measurements … no registration means unmeasured", and
//! filing a derivation there would launder an estimate into evidence. The epic's terminal
//! measurement story owns the real anchor; until then `activation_memory_bytes_1024` answers `None`
//! for `qwen_image_2_1` and callers fall back to the asset-facts + generic-headroom estimate path,
//! where the estimate safety margin is applied.
//!
//! None of these numbers are copied from the 2512 `qwen_image` route. That route's DiT is ~3× this
//! one and its text tower is a different architecture; its measured anchor is not evidence here.
//!
//! # The decode transient is priced for MLX's *pipelined* evaluation (sc-24114)
//!
//! The first revision of this model counted the decoder's structurally live full-resolution maps
//! (three) and priced the untiled 2048² decode at 6.75 GiB. The memory campaign then hard-stopped
//! every 2048² cell above 100 GB, and one traced run showed why: MLX commits every full-res decoder
//! op as its own Metal command buffer and keeps ten in flight ahead of the GPU, each pinning its
//! input and output map, so the free-running untiled decode holds **25** maps — 56.6 GiB measured
//! against 56.25 derived ([`derived::VAE_PIPELINED_DECODE_MAPS`]) — and the allocator then pools
//! every freed map up to the device's working-set line (64.7 GiB cached, 109.9 GB footprint).
//! The DiT step carries the same in-flight term on top of its structural count
//! ([`derived::DIT_LIVE_HIDDEN_TENSORS`] + [`derived::MLX_MAX_ACTIVE_TASKS`]). Three things
//! changed, and every published number follows from them:
//!
//! * the **default decode is bounded** (512/64) wherever the untiled decode's pipelined transient
//!   exceeds the bounded transient that replaces it — every area above 512², so the fitted 1024²
//!   grid and every upstream preset — through [`default_decode_is_bounded`], which
//!   [`crate::pipeline::decode_tiling`] applies whenever nothing forces tiling (tiling is a
//!   preferred memory optimization; bitwise parity with candle is not a requirement). The bounded
//!   decode's own peak at a preset is the head's global attention
//!   ([`derived::VAE_HEAD_ATTENTION_MATRICES`]), which no tiling touches;
//! * every request installs [`AllocatorBounds`]: a **cache limit** of the request's transient
//!   budget, so freed buffers above it return to the OS and the process footprint tracks active
//!   memory, and an MLX **memory limit** of resident + budget as *uncredited* defence in depth —
//!   it makes the eval loop drain in-flight work when active memory passes the budget, but a
//!   retired command buffer's arrays are released one autorelease-pool drain later, so it only
//!   trims the pipelined set (17 maps measured at 1024² against 25 free-running), and the table
//!   does not count on it;
//! * the table's `activation_bytes` is the free-running untiled transient, `tiled_activation_bytes`
//!   the bounded one, and `default_activation_bytes` the one the default path runs — the number a
//!   consumer's floor must be built from.
//!
//! The 25-map and 6-matrix figures are the two derived numbers that have been held against an
//! observation; that makes them checked derivations, not measurements, and neither is filed as
//! evidence. The reference route adds a third term: every condition image is VAE-**encoded** at
//! the fitted 1024² grid inside the heavy phase, and the encoder's 96-channel full-resolution
//! stage under the same 25-map pipeline ([`derived::vae_encode_activation_bytes`]) is 9.38 GiB —
//! above the bounded decode's 6.06, so it is the request peak of a few-reference request at a
//! preset (the ten-reference denoise, 10.58 GiB, overtakes it). Not modelled: the text-conditioning phase itself (~1.7 GiB in the traced T2I runs,
//! whatever the target size), which is below the decode at every size from 1024² up.
//!
//! With every area above 512² decoding bounded, the default-path activation is monotonic in area,
//! and the largest-**area** preset (2400×1792, not the 2048² default) carries the largest
//! default-path peak: [`derived::default_path_peak_max_bytes`] is the number a consumer floor is
//! built from. The admissible domain reaches 2752² off every preset, where the head's attention
//! alone is 19.56 GiB — [`derived::admissible_square_peak_bytes`] states that number.

use std::path::Path;

use mlx_gen::asset_facts::{projected_safetensors_bytes, ResidentProjection};
#[cfg(test)]
use mlx_gen::gen_core::MemoryBehaviorRoute;
#[cfg(test)]
use mlx_gen::gen_core::MemoryStrategySupport;
use mlx_gen::gen_core::{
    self, adapter_stack_resident_bytes, AdapterResidencyMode, ComponentLifetimes,
    Error as CoreError, MemoryAssetFacts, MemoryBehaviorFixture, MemoryComponentKind,
    MemoryFormulaVariable, MemoryMode, MemoryProviderContract, MemoryResidentComponent,
    MemoryRunContext, MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, PrefixKvCacheMode,
    ResidentRequestMemory, Result as CoreResult, RouteMemoryRuntimeFacts,
};
use mlx_gen::{LoadSpec, WeightsSource};

use crate::config::{MAX_REFERENCE_IMAGES, PRESETS};
use crate::model::{MODEL_ID, TURBO_MODEL_ID};
use crate::pipeline::{DECODE_OVERLAP, DECODE_TILE_EDGE};
use crate::quant::{Tier, GROUP_SIZE};

/// Content fingerprint of this contract. Load shape is a separate typed axis on
/// [`mlx_gen::gen_core::MemoryCalibrationIdentity`], so it is deliberately absent from the string.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "qwen-image-2-1-mlx-derived-2026-09-22-v1";
/// The distilled Turbo id's own calibration identity (sc-25906). The derived model shares the base
/// checkpoint's parameter counts and joint-token arithmetic, but it prices a different checkpoint —
/// a bf16 autoencoder where the base ships f32 ([`derived::TURBO_VAE_BYTES`]) — and a record built
/// against one id must not satisfy the other's handshake. Named after the Candle twin's Turbo
/// identity, with this backend's own value: the two backends never share calibration evidence.
pub const TURBO_MEMORY_CALIBRATION_FINGERPRINT: &str =
    "qwen-image-2-1-turbo-mlx-derived-2026-10-13-v1";

/// The calibration identity `variant`'s contract carries.
pub const fn calibration_fingerprint(variant: crate::model::Variant) -> &'static str {
    match variant {
        crate::model::Variant::Base => MEMORY_CALIBRATION_FINGERPRINT,
        crate::model::Variant::Turbo => TURBO_MEMORY_CALIBRATION_FINGERPRINT,
    }
}

/// The decode tile edges this route publishes — **derived defaults, pending the epic-end
/// campaign**, not a measured ladder. 512 is the crate's shipped default ([`DECODE_TILE_EDGE`]) and
/// the neighbours bracket it on the same 64-px overlap; 768 and 640 are published on the strength
/// of the 2512 route's measured ladder (same 16x autoencoder family, same overlap), not on a run of
/// this VAE. The terminal story's measurement campaign is what turns these into a measured ladder;
/// until then the domain is deliberately narrow so a caller cannot select a geometry no sibling has
/// ever exercised, and nothing here claims a measurement.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 384, 256];

// ================================================================================================
// Derived model.
// ================================================================================================

/// The closed-form memory model for `qwen_image_2_1` — **derived estimates, never measurements**.
///
/// Every constant below is either a parameter count taken from the *tensor headers* of the frozen
/// snapshot ([`crate::UPSTREAM_HF_REVISION`] — counting parameters, not observing memory) or a
/// structural count of live tensors read off this crate's own forward. They are named individually
/// so the terminal measurement story can replace them one at a time instead of re-deriving the
/// whole table.
///
/// # The distilled Turbo checkpoint (sc-25906)
///
/// `Qwen/Qwen-Image-2.1-Turbo` ([`crate::UPSTREAM_TURBO_HF_REVISION`]) shares the base
/// checkpoint's transformer config and shard sizes and the same Qwen3-VL tower, so every DiT and
/// tower count below is its own too. It differs in one component: **its autoencoder ships bf16**
/// where the base ships f32, and MLX holds a VAE at its on-disk dtype. **Exactly one derived
/// quantity follows the variant — the autoencoder's resident bytes** ([`derived::TURBO_VAE_BYTES`],
/// half of [`derived::VAE_BYTES`]) — and with it the totals built on the resident set: the
/// resident total, the staged floor (the DiT + VAE pair no longer outweighs the tower, so the
/// **tower** binds at every Turbo tier), the peak totals and the tier tree. Those are the
/// `*_for(variant, …)` functions: [`derived::resident_weights_for`],
/// [`derived::default_path_peak_max_bytes_for`], [`derived::admissible_square_peak_bytes_for`],
/// [`derived::table_for`] and [`derived::tier_tree_bytes`].
///
/// **Every activation and transient term is the base checkpoint's, unchanged, for both ids**: the
/// denoise (the same network at the same dtype), the decode head and tail, the reference encode,
/// and therefore the request budget the allocator bounds are built from. A bf16 decode stream
/// *may* be cheaper than the f32 one these terms were derived (and, for two of them, checked)
/// against — the head's attention matrices would be half as wide — but each `ChannelNorm` of this
/// VAE still widens to f32, the bounded decode's tile term is already known to run low against
/// its one f32 trace, and nothing has been measured on a bf16 VAE. Pricing Turbo lower on that
/// reasoning would under-estimate in the direction admission cannot afford, so it is deliberately
/// **not claimed** until the terminal story measures it. Every Turbo number is derived and
/// unmeasured; the un-suffixed functions are the base checkpoint's and are unchanged.
pub mod derived {
    use super::{PrefixKvCacheMode, Tier, GROUP_SIZE};
    use crate::config::SizePreset;
    use crate::model::Variant;

    /// Marker every published derived number carries into a report or a story description.
    pub const PROVENANCE: &str =
        "derived (parameter counts x dtype + structural activation model); \
                                  NOT measured on device";

    // ── Parameter counts, from the frozen snapshot's safetensors headers ────────────────────────
    //
    // Verified against the frozen snapshot's headers (`UPSTREAM_HF_REVISION`
    // 790c92633540aa0cb11d9abf19eb46d861714758) on 2026-09-22 by
    // `tiers::derived_parameter_counts_match_the_frozen_snapshot` (header reads only): the
    // loaded `model.language_model.*` tower prices 15_136_811_008 B, `transformer/`
    // 14_230_249_472 B and `vae/` 1_350_961_616 B at bf16/bf16/f32 — exactly what
    // `resident_weights(Tier::Bf16)` derives from the four counts below. That test stays
    // `#[ignore]`d only because it needs the 31 GB snapshot on disk; re-run it on any pin bump.

    /// Parameters in the DiT's 232 group-quantizable 2-D `Linear` weights.
    pub const DIT_LINEAR_PARAMS: u64 = 7_115_112_448;
    /// Bytes the DiT's 65 one-dimensional RMSNorm scales occupy at bf16 (never quantized).
    pub const DIT_DENSE_BYTES: u64 = 24_576;
    /// Parameters in the language tower's 252 group-quantizable decoder `Linear` weights.
    pub const LM_LINEAR_PARAMS: u64 = 6_945_767_424;
    /// Parameters in the language tower's token embedding — dense at every tier.
    pub const LM_EMBEDDING_PARAMS: u64 = 622_329_856;
    /// Bytes the language tower's 145 one-dimensional norm scales occupy at bf16.
    pub const LM_DENSE_NORM_BYTES: u64 = 616_448;
    /// Resident bytes of the RGBA autoencoder. The released file ships **f32** and MLX loads at the
    /// on-disk dtype, so this is the stored size and it does not vary with the tier.
    pub const VAE_BYTES: u64 = 1_350_961_616;

    /// Width of one bf16 element.
    pub const BF16_WIDTH: u64 = 2;
    /// Width of one f32 element.
    pub const F32_WIDTH: u64 = 4;

    /// Parameters of the RGBA autoencoder: the base checkpoint's stored f32 bytes over the f32
    /// width (`1_350_961_616 / 4` = 337 740 404). The Turbo checkpoint's autoencoder is the same
    /// architecture (`AutoencoderKLQwenImage21`), so this is its parameter count too.
    pub const VAE_PARAMS: u64 = VAE_BYTES / F32_WIDTH;
    /// Resident bytes of the **Turbo** checkpoint's autoencoder — **derived**: [`VAE_PARAMS`] at
    /// bf16, the dtype `Qwen/Qwen-Image-2.1-Turbo` ships its `vae/` in and therefore the dtype
    /// MLX holds it at (`337_740_404 · 2` = 675 480 808). Consistent with the released file's
    /// 675 508 656 B ([`TURBO_VAE_FILE_BYTES`]): the 27 848 B between them is its safetensors
    /// header.
    pub const TURBO_VAE_BYTES: u64 = VAE_PARAMS * BF16_WIDTH;

    /// Resident bytes of `variant`'s autoencoder at the dtype MLX loads it in.
    pub const fn vae_bytes(variant: Variant) -> u64 {
        match variant {
            Variant::Base => VAE_BYTES,
            Variant::Turbo => TURBO_VAE_BYTES,
        }
    }

    /// Resident bytes of a group-quantized weight block: `params · bits / 8` codes plus one bf16
    /// scale and one bf16 bias per group of [`GROUP_SIZE`] (`params / group · 4`). This is exactly
    /// the arithmetic `mlx_gen::asset_facts::ResidentProjection::GroupQuantized` applies, so the
    /// derived table and the on-disk pricing cannot drift.
    pub const fn packed_bytes(params: u64, bits: u32) -> u64 {
        params * bits as u64 / 8 + (params / GROUP_SIZE as u64) * 4
    }

    const fn component_bytes(params: u64, bits: Option<i32>) -> u64 {
        match bits {
            None => params * BF16_WIDTH,
            Some(bits) => packed_bytes(params, bits as u32),
        }
    }

    /// Derived resident weight bytes of one tier, decomposed the way the memory contract's asset
    /// facts are.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ResidentWeights {
        /// The Qwen3 language tower actually loaded (`model.language_model.*`). The checkpoint's
        /// `lm_head` and `model.visual.*` ride along on disk but are never materialized here.
        pub conditioning: u64,
        /// The single-stream DiT.
        pub transformer: u64,
        /// The RGBA autoencoder.
        pub decoder: u64,
    }

    impl ResidentWeights {
        /// Everything resident at once — the `Resident` offload policy.
        pub const fn resident_total(self) -> u64 {
            self.conditioning + self.transformer + self.decoder
        }

        /// The `Sequential` floor: the text encoder is dropped before the DiT and VAE are loaded,
        /// so the peak is `max(tower, DiT + VAE)` — **never the sum**.
        pub const fn sequential_floor(self) -> u64 {
            let heavy = self.transformer + self.decoder;
            if self.conditioning > heavy {
                self.conditioning
            } else {
                heavy
            }
        }
    }

    /// Derived resident weights of the **base** checkpoint's `tier`.
    pub const fn resident_weights(tier: Tier) -> ResidentWeights {
        resident_weights_for(Variant::Base, tier)
    }

    /// Derived resident weights of `variant`'s `tier`. The tower and the DiT are the same counts
    /// for both checkpoints; only the autoencoder's bytes differ ([`vae_bytes`]).
    ///
    /// For the Turbo checkpoint the halved VAE flips the staged floor's binding term: the DiT +
    /// VAE pair (13.88 / 7.67 / 4.36 GiB at bf16 / q8 / q4) falls below the tower (14.10 / 8.03 /
    /// 4.80 GiB), so [`ResidentWeights::sequential_floor`] is the **tower** at every Turbo tier,
    /// where the heavy pair binds at every base tier. Derived, not measured.
    pub const fn resident_weights_for(variant: Variant, tier: Tier) -> ResidentWeights {
        ResidentWeights {
            conditioning: component_bytes(LM_LINEAR_PARAMS, tier.text_encoder_bits())
                + LM_EMBEDDING_PARAMS * BF16_WIDTH
                + LM_DENSE_NORM_BYTES,
            transformer: component_bytes(DIT_LINEAR_PARAMS, tier.transformer_bits())
                + DIT_DENSE_BYTES,
            decoder: vae_bytes(variant),
        }
    }

    // ── Tier trees on disk ──────────────────────────────────────────────────────────────────────
    //
    // File sizes of the two pinned releases, read from the Hub's file listings at
    // `UPSTREAM_HF_REVISION` / `UPSTREAM_TURBO_HF_REVISION` (file facts, not observations of
    // memory). They are what `tier_tree_bytes` derives a converted tier's file sizes from.

    /// `transformer/`'s two released shards — identical for both checkpoints.
    pub const TRANSFORMER_FILE_BYTES: u64 = 9_968_332_504 + 4_261_951_904;
    /// The base checkpoint's `text_encoder/`: four shards.
    pub const BASE_TEXT_ENCODER_FILE_BYTES: u64 =
        4_998_056_552 + 4_915_962_464 + 4_915_962_496 + 2_704_357_976;
    /// The Turbo checkpoint's `text_encoder/model.safetensors`: one file.
    pub const TURBO_TEXT_ENCODER_FILE_BYTES: u64 = 17_534_340_584;
    /// The base checkpoint's `vae/diffusion_pytorch_model.safetensors` (f32).
    pub const BASE_VAE_FILE_BYTES: u64 = 1_350_989_512;
    /// The Turbo checkpoint's `vae/diffusion_pytorch_model.safetensors` (bf16).
    pub const TURBO_VAE_FILE_BYTES: u64 = 675_508_656;

    /// Data-region bytes of a packed component, derived from its dense source: the source's own
    /// data region with every packed `Linear`'s dense weight (`linear_params · dense_width`)
    /// replaced by its packed triple ([`packed_bytes`]). Everything the converter does not pack
    /// rides through verbatim, so this is exact — `tests/turbo_tiers.rs` holds it against the
    /// files the converter writes.
    pub const fn packed_component_payload_bytes(
        source_payload: u64,
        linear_params: u64,
        dense_width: u64,
        bits: u32,
    ) -> u64 {
        source_payload - linear_params * dense_width + packed_bytes(linear_params, bits)
    }

    /// Derived weight-file sizes of one installable tier's snapshot tree.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TierTree {
        /// `transformer/`'s safetensors (two shards dense, one `model.safetensors` packed).
        pub transformer: u64,
        /// `text_encoder/`'s safetensors — the whole checkpoint, including the `lm_head` and
        /// `model.visual.*` tensors no render loads, which is why it exceeds
        /// [`ResidentWeights::conditioning`].
        pub text_encoder: u64,
        /// `vae/diffusion_pytorch_model.safetensors`, copied verbatim into every tier.
        pub vae: u64,
    }

    impl TierTree {
        /// The three weight components together. The tokenizer/processor/scheduler trees,
        /// configs, `LICENSE`, `README.md`, `CHANGES.md` and `SHA256SUMS` add a few MB on top.
        pub const fn weight_bytes(self) -> u64 {
            self.transformer + self.text_encoder + self.vae
        }
    }

    /// **Derived** weight-file sizes of `variant`'s `tier` tree, for comparison against a
    /// published tier's blobs.
    ///
    /// [`Tier::Bf16`] is the released snapshot itself, so its row is the release's file sizes
    /// exactly. A packed tier's `vae` is that same file (exact — the VAE is copied, never cast),
    /// and its `transformer` / `text_encoder` are [`packed_component_payload_bytes`] over the
    /// released file sizes at bf16. Those two are exact in their tensor data and approximate only
    /// in the safetensors header, which the converter rewrites (the source size includes the
    /// release's headers, and a packed file names two more tensors per packed `Linear`): tens of
    /// kB against gigabytes, so compare to within 1 MiB. Not measured: no tier of the Turbo
    /// checkpoint had been converted when this was written.
    pub const fn tier_tree_bytes(variant: Variant, tier: Tier) -> TierTree {
        let (text_encoder, vae) = match variant {
            Variant::Base => (BASE_TEXT_ENCODER_FILE_BYTES, BASE_VAE_FILE_BYTES),
            Variant::Turbo => (TURBO_TEXT_ENCODER_FILE_BYTES, TURBO_VAE_FILE_BYTES),
        };
        TierTree {
            transformer: match tier.transformer_bits() {
                None => TRANSFORMER_FILE_BYTES,
                Some(bits) => packed_component_payload_bytes(
                    TRANSFORMER_FILE_BYTES,
                    DIT_LINEAR_PARAMS,
                    BF16_WIDTH,
                    bits as u32,
                ),
            },
            text_encoder: match tier.text_encoder_bits() {
                None => text_encoder,
                Some(bits) => packed_component_payload_bytes(
                    text_encoder,
                    LM_LINEAR_PARAMS,
                    BF16_WIDTH,
                    bits as u32,
                ),
            },
            vae,
        }
    }

    // ── Activation transient ────────────────────────────────────────────────────────────────────

    /// Pixels one latent token covers on each axis: the VAE's 16× spatial scale (the DiT's latents
    /// are unpatched, `patch_size == 1`).
    pub const PIXELS_PER_TOKEN: u64 = 16;
    /// The DiT's joint hidden width (`num_attention_heads · attention_head_dim`).
    pub const DIT_INNER: u64 = 4096;
    /// `mlp_ratio`: the gated FFN's intermediate width is `DIT_INNER · DIT_MLP_RATIO`.
    pub const DIT_MLP_RATIO: u64 = 3;

    /// Live `[S, inner]`-shaped tensors at the DiT's per-block high-water mark, counted off
    /// [`crate::transformer`]'s forward. The FFN is the wider of the two peaks:
    ///
    /// * the residual `x`, the normalised+modulated `h` → 2
    /// * `gate_layer(h)` and `proj(h)`, each `inner · mlp_ratio` wide → `2 · DIT_MLP_RATIO` = 6
    /// * their product, reused in place, and `out(...)` → 1
    /// * the four per-token modulation rows (`scale1`, `gate1`, `scale2`, `gate2`) held across the
    ///   whole block → 4
    ///
    /// (The attention peak — `x`, `h`, q/k/v, the two RoPE half-planes and the SDPA output — counts
    /// 8, so the FFN's 13 dominates.) **A structural count, not a measurement**, and only the
    /// synchronous floor: [`dit_activation_bytes`] adds one `[S, inner]` output per in-flight
    /// command buffer ([`MLX_MAX_ACTIVE_TASKS`] plus the one being scheduled) for MLX's pipelined
    /// evaluation — 24 tensors in all, 3.05 GiB at 2048² against the 2.77–3.02 GiB three traced
    /// runs measured for the denoise.
    pub const DIT_LIVE_HIDDEN_TENSORS: u64 = 13;

    /// Bytes per RoPE table entry pair (`cos` + `sin`, both f32, `head_dim / 2` wide):
    /// `2 · 64 · 4`.
    pub const DIT_ROPE_BYTES_PER_TOKEN: u64 = 512;

    /// **Structurally** live full-resolution feature maps at the VAE decoder's tail, each
    /// `full_res_channels · H · W` f32: the residual input, the residual branch's output, and the
    /// `norm_out`/`conv_out` input. The decoder is f32 throughout. This is what a *synchronous*
    /// executor holds; on MLX it is only the floor of [`VAE_PIPELINED_DECODE_MAPS`] — see there.
    pub const VAE_LIVE_FULL_RES_MAPS: u64 = 3;
    /// Channels the decoder's last stage runs at full output resolution — the same
    /// `full_res_channels` `gen_core::tiling::VaeTiling::QWEN_IMAGE_2_1` declares.
    pub const VAE_FULL_RES_CHANNELS: u64 = 144;
    /// Width of one decoder element (the released VAE ships and loads f32).
    pub const VAE_ELEMENT_WIDTH: u64 = 4;
    /// Channels the **encoder**'s first stage runs at full input resolution (`base_dim` = 96 in
    /// `vae/config.json`; the decoder's 144 is `decoder_base_dim`). The reference route encodes
    /// every condition image here, at the fitted 1024² grid.
    pub const VAE_ENCODE_FULL_RES_CHANNELS: u64 = 96;

    // ── MLX's pipelined evaluation (sc-24114) ───────────────────────────────────────────────────
    //
    // MLX does not execute a graph synchronously. `eval` walks the tape and commits one Metal
    // command buffer per op whose outputs exceed `max_mb_per_buffer` (40–50 MB) — every full-res
    // decoder op at any shipped preset — and keeps committing ahead of the GPU until
    // `MAX_ACTIVE_TASKS` (10, `mlx/transforms.cpp`) command buffers are in flight OR active memory
    // exceeds the allocator's *memory limit*. An in-flight op pins its input and its output until
    // its command buffer retires, so the decode's live set is NOT the structural 3 maps: it is the
    // structural set plus two maps for each of the ten in-flight ops and the one being scheduled.
    //
    // Measured on 2026-09-23 (2048², bf16, one untiled decode, `MLX_MAX_OPS_PER_BUFFER` unset):
    // active memory rose from 29.66 GiB to a 86.29 GiB peak — a 56.63 GiB transient against the
    // 56.25 GiB `VAE_PIPELINED_DECODE_MAPS` derives (0.7% apart) — while the "3 live maps" model
    // said 6.75 GiB. The allocator then kept 64.68 GiB of that in its cache (nothing bounded it
    // below the ~0.95 × recommendedMaxWorkingSetSize gc line), for a 109.85 GB process footprint.
    //
    // The memory limit is NOT credited against this. `mlx/transforms.cpp` waits only while command
    // buffers are in flight, and a retired buffer's arrays are released when its completion
    // closure is destroyed — one autorelease-pool drain later — so once the structural set plus
    // the lagging releases sit above the limit the loop proceeds one op at a time without ever
    // getting back under it. Measured the same day at 1024² untiled with the limit at resident
    // + 4.9 GiB: a 9.67 GiB transient (17 maps) against 14.06 GiB (25 maps) free-running.

    /// Command buffers MLX keeps in flight before its eval loop waits for the GPU
    /// (`MAX_ACTIVE_TASKS` in `mlx/transforms.cpp`; there is no runtime knob).
    pub const MLX_MAX_ACTIVE_TASKS: u64 = 10;
    /// Full-resolution maps one in-flight decoder op pins: its input and its output.
    pub const MLX_MAPS_PER_INFLIGHT_OP: u64 = 2;
    /// Full-res maps the untiled decode allocates under MLX's pipelined evaluation: the structural
    /// set plus an input/output pair for the ten in-flight ops and the one being scheduled,
    /// `3 + 2 · (10 + 1)` = 25. This is the number the table prices the untiled decode at and the
    /// one the campaign observed.
    pub const VAE_PIPELINED_DECODE_MAPS: u64 =
        VAE_LIVE_FULL_RES_MAPS + MLX_MAPS_PER_INFLIGHT_OP * (MLX_MAX_ACTIVE_TASKS + 1);
    /// Slack above the derived transient in the request-scoped allocator bounds: kernel workspace
    /// (Winograd transforms at the 288-channel half-resolution stage, SDPA scratch) that no map
    /// count carries. 1 GiB.
    pub const MLX_EVAL_SLACK_BYTES: u64 = 1 << 30;

    /// Conditioning tokens the published table assumes — a full 256-token prompt through the T2I
    /// template. The request-time estimate takes the real count.
    ///
    /// **The generator's own budget uses this bound too**, while the engine admits up to 1024 text
    /// rows under the cache's priced bound and 4096 in general. Where the denoise binds (ten
    /// references at a preset), each row past 256 adds one joint token (197 120 B at bf16,
    /// 393 728 B at the packed tiers' f32) plus its retained conditioning (16 384 B per row at
    /// the f32 it is held in, against the 2 MiB the 256 bf16-priced rows carry), so a long
    /// prompt's cache-shed budget is low by — derived, sc-25909 —
    /// 158.4 MiB at bf16 / 302.4 MiB at q8·q4 for 1024 rows (inside the 1 GiB
    /// `MLX_EVAL_SLACK_BYTES`), and 783.9 MiB at bf16 / 1 503.9 MiB at q8·q4 for 4096 rows (bf16
    /// inside the slack; **q8 / q4 outside it, by 0.47 GiB**); a negative branch adds 14 / 62 MiB.
    /// Pre-existing and recorded, not changed here: moving it would move every published figure.
    pub const TABLE_CONDITIONING_TOKENS: u64 = 256;

    /// Latent tokens **one reference image** contributes to the joint sequence.
    ///
    /// A reference is **not** admitted at the request's own geometry: `reference::prepare` fits
    /// every condition image to [`crate::config::OUTPUT_RESOLUTION`] (upstream's
    /// `output_resolution` default) before it reaches the vision tower and the VAE, so its latent
    /// grid is `(1024/16)² = 4096` tokens whatever the target size. Pricing references at the
    /// target's own token count — which an earlier revision of this module did — overstates the
    /// worst-case joint sequence by more than 3x at the largest preset, which is a consumer
    /// refusing requests that would in fact have fitted.
    pub const REFERENCE_FIT_TOKENS: u64 = (crate::config::OUTPUT_RESOLUTION as u64
        / PIXELS_PER_TOKEN)
        * (crate::config::OUTPUT_RESOLUTION as u64 / PIXELS_PER_TOKEN);

    /// Latent tokens one image of `width × height` contributes to the joint sequence.
    pub const fn image_tokens(width: u32, height: u32) -> u64 {
        (width as u64 / PIXELS_PER_TOKEN) * (height as u64 / PIXELS_PER_TOKEN)
    }

    /// The joint sequence length the DiT attends over: the conditioning tokens, the target image,
    /// and [`REFERENCE_FIT_TOKENS`] per reference image.
    ///
    /// **Reference images are extra image tokens, nothing else** — they enter as additional
    /// `Segment::Image` blocks of the joint layout. They are priced at the **fitted** 1024² grid,
    /// not at the target's geometry: see [`REFERENCE_FIT_TOKENS`]. This is the quantity a consumer
    /// must gate on, and it grows with the reference count independently of the target size.
    pub const fn joint_tokens(
        width: u32,
        height: u32,
        conditioning_tokens: u64,
        reference_count: u32,
    ) -> u64 {
        prefix_tokens(conditioning_tokens, reference_count) + image_tokens(width, height)
    }

    /// Tokens of the block-causal **prefix** of the joint sequence: the conditioning tokens and
    /// [`REFERENCE_FIT_TOKENS`] per reference image — everything [`joint_tokens`] counts except
    /// the target image. It does not change between denoise steps, which is what makes its K/V
    /// cacheable, and it is the only length the cache scales with.
    pub const fn prefix_tokens(conditioning_tokens: u64, reference_count: u32) -> u64 {
        conditioning_tokens + reference_count as u64 * REFERENCE_FIT_TOKENS
    }

    // ── Prefix KV cache (sc-25905) ──────────────────────────────────────────────────────────────
    //
    // DERIVED, never measured: the exact element count of the tensors `PrefixKvCache` stores
    // (`crate::transformer`) times the width the DiT computes in. `tests/kv_admission.rs` holds
    // every function here to the bytes a real cache reports on the tiny fixture.

    /// Transformer blocks of the DiT (`num_layers`): the cache stores one `(k, v)` pair per block.
    pub const DIT_BLOCKS: u64 = 32;

    /// Bytes per element the DiT **computes** in on `tier` — and therefore the width of every
    /// cached K and V.
    ///
    /// This is `QwenImage21Transformer::compute_dtype` stated per tier: the transformer casts its
    /// inputs to `img_in`'s dense weight dtype, and falls back to **f32** when that Linear is
    /// packed (a quantized base has no dense weight to follow). So:
    ///
    /// * [`Tier::Bf16`] — the released checkpoints ship the DiT in bf16 → 2 bytes;
    /// * [`Tier::Q8`] / [`Tier::Q4`] — every Linear is packed → f32 → **4 bytes**. A packed tier's
    ///   cache is twice the dense tier's, not smaller.
    ///
    /// `tests/kv_admission.rs` holds the packed rows to a loaded packed transformer's own
    /// `compute_dtype`. The dense row is the released checkpoints' stored dtype: a dense snapshot
    /// stored wider (the f32 miniature fixture) computes wider, and its real cache is then above
    /// this price — which the generator detects and sheds rather than run (see
    /// [`prefix_kv_cache_model_bytes`]).
    pub const fn dit_compute_width(tier: Tier) -> u64 {
        match tier.transformer_bits() {
            None => BF16_WIDTH,
            Some(_) => F32_WIDTH,
        }
    }

    /// **Priced** text rows per prompt branch: an upper bound, not an estimate.
    ///
    /// The cache covers the real text rows of each branch — the chat wrapper, one
    /// `<imageN><|vision_start|>…<|vision_end|>` group per reference (the pad slots themselves are
    /// replaced by the reference's latents and counted there), and the prompt — and nothing caps
    /// those below the tokenizer's 4096. 1024 is the bound priced: about 700 English words after
    /// the wrapper and ten reference groups. **Chosen, not measured** — the released tokenizer is
    /// not in this repository, so no prompt corpus was tokenized against it. A branch past the
    /// bound is not refused and not under-priced: the request runs prefill
    /// (`PrefixKvCacheReport::overflow`).
    ///
    /// Deliberately not [`TABLE_CONDITIONING_TOKENS`]: that 256 is the cache-shed model's
    /// assumption and stays what it was.
    pub const PREFIX_KV_CACHE_CONDITIONING_TOKENS: u64 = 1024;

    /// **Priced** latent tokens per reference image: the largest grid `reference::prepare` can
    /// fit one to on the released checkpoints — not the square [`REFERENCE_FIT_TOKENS`].
    ///
    /// A reference of ratio `r` is fitted to `(32·round(32·√r), 32·round(32/√r))` px
    /// (`calculate_dimensions` at 1024², each side rounded half-to-even onto the 32-px grid), i.e.
    /// `4·m·n` tokens with `m·n` near 1024 but not equal to it: rounding the short side **up**
    /// adds up to half a 32-px row along the whole long side. The Qwen3-VL processor then refuses
    /// a fit whose sides are more than 200:1 (and one outside its `[256², 4096²]` pixel budget,
    /// which never binds here). The maximum over every remaining ratio is the 13120×96 fit
    /// (`m = 410`, `n = 3`, reached just past `32/√r = 2.5`, e.g. an 819×5 source):
    /// `820 · 6 = 4920` tokens, 20% above the square fit.
    /// `memory_strategy::tests::the_priced_reference_bound_is_the_largest_fitted_grid` searches
    /// the ratios and holds this constant to the result.
    pub const PREFIX_KV_CACHE_REFERENCE_TOKENS: u64 = 4920;

    /// The prefix length one prompt branch is **priced** at for `reference_count` references:
    /// [`PREFIX_KV_CACHE_CONDITIONING_TOKENS`] plus [`PREFIX_KV_CACHE_REFERENCE_TOKENS`] each.
    pub const fn prefix_kv_cache_priced_prefix_tokens(reference_count: u32) -> u64 {
        PREFIX_KV_CACHE_CONDITIONING_TOKENS
            + reference_count as u64 * PREFIX_KV_CACHE_REFERENCE_TOKENS
    }

    /// Bytes of the K and V tensors one prefix cache stores for a transformer of `blocks` blocks
    /// and joint width `inner`, over `prefix_tokens`, at `element_width` bytes per element:
    /// two tensors per block, each `[1, prefix_tokens, heads, head_dim]`. Exact tensor arithmetic
    /// — it is `PrefixKvCache::nbytes` for any model shape.
    pub const fn prefix_kv_cache_tensor_bytes(
        blocks: u64,
        inner: u64,
        prefix_tokens: u64,
        element_width: u64,
    ) -> u64 {
        2 * blocks * prefix_tokens * inner * element_width
    }

    /// Prompt branches one request evaluates: the positive one, and the negative one under true
    /// CFG. Each keeps its own cache — a different prompt is a different prefix.
    const fn prompt_branches(use_negative: bool) -> u64 {
        if use_negative {
            2
        } else {
            1
        }
    }

    /// Everything the caches of one request hold, for **any** model shape: per prompt branch,
    /// the K/V over that branch's prefix ([`prefix_kv_cache_tensor_bytes`]) plus the target
    /// block's RoPE rows the cache keeps for its decodes (`cos` + `sin`, f32,
    /// `[target_tokens, head_dim / 2]` each). `branch_prefix_tokens` has one entry per branch.
    ///
    /// The one arithmetic behind both sides of the generator's check: the **priced** figure is
    /// this over [`prefix_kv_cache_priced_prefix_tokens`] at [`dit_compute_width`], the **actual**
    /// one is this over each branch's real `JointLayout::prefix_len` at the loaded transformer's
    /// own compute dtype. A `Cached` request whose actual figure exceeds its priced one runs
    /// prefill.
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
            total
                + prefix_kv_cache_tensor_bytes(blocks, inner, *prefix_tokens, element_width)
                + rope
        })
    }

    /// **Priced** bytes of prefix K/V one request holds across its denoise loop with the cache on,
    /// on the released checkpoints at `tier`: one cache per prompt branch over
    /// [`prefix_kv_cache_priced_prefix_tokens`], at [`dit_compute_width`]. An upper bound on what
    /// a cached render reports (`GenerationReport::prefix_kv_cache`).
    ///
    /// Per prefix token: 0.5 MiB at bf16, **1 MiB at q8 / q4**. At bf16: 0.5 GiB for the text
    /// bound, 2.40 GiB more per reference, 24.5 GiB at ten references. At q8 / q4: 1.0, 4.80 and
    /// 49.0 GiB. All doubled when `use_negative`.
    pub const fn prefix_kv_cache_bytes(
        tier: Tier,
        reference_count: u32,
        use_negative: bool,
    ) -> u64 {
        prompt_branches(use_negative)
            * prefix_kv_cache_tensor_bytes(
                DIT_BLOCKS,
                DIT_INNER,
                prefix_kv_cache_priced_prefix_tokens(reference_count),
                dit_compute_width(tier),
            )
    }

    /// What a request is **priced** above its cache-shed budget when the cache is on:
    /// [`prefix_kv_cache_bytes`] plus the target block's RoPE rows each branch's cache keeps
    /// ([`DIT_ROPE_BYTES_PER_TOKEN`] per target token — 8.2 MiB at the largest preset, per
    /// branch). The number a consumer adds to a request's cache-shed demand, and the number the
    /// generator holds a cached render to.
    ///
    /// The surcharge is additive on the whole request budget, not folded into the denoise term:
    /// the first evaluation of a branch runs the full joint sequence (the prefill forward the
    /// shed budget already prices) **while** materializing the cache, and a reference request's
    /// lazy VAE encodes materialize inside that same evaluation.
    pub const fn prefix_kv_cache_demand_bytes(
        tier: Tier,
        width: u32,
        height: u32,
        reference_count: u32,
        use_negative: bool,
    ) -> u64 {
        prefix_kv_cache_bytes(tier, reference_count, use_negative)
            + prompt_branches(use_negative) * image_tokens(width, height) * DIT_ROPE_BYTES_PER_TOKEN
    }

    /// Derived DiT activation transient for a joint sequence of `tokens` on `tier`, at the width
    /// the DiT computes in there ([`dit_compute_width`]: bf16 on the dense tier, **f32 on q8 /
    /// q4**).
    ///
    /// Linear in `tokens`, hence linear in image **area** — which is the shape the MLX image lane
    /// has consistently shown above 1024². The structural [`DIT_LIVE_HIDDEN_TENSORS`] plus one
    /// `[S, inner]` output per in-flight command buffer ([`MLX_MAX_ACTIVE_TASKS`]): every
    /// per-block op at a preset writes more than `max_mb_per_buffer`, so each is its own command
    /// buffer and the pipeline keeps ten outputs allocated ahead of the GPU, plus the one it is
    /// scheduling. Every one of those `[S, inner]` tensors — the residual stream, the modulated
    /// hidden state, q / k / v, the FFN halves and the four per-token modulation rows — is held at
    /// the compute width; only the RoPE table ([`DIT_ROPE_BYTES_PER_TOKEN`]) is f32 on every tier.
    /// The `true_cfg` negative branch runs sequentially over the same buffers, so it does not
    /// double this; it doubles only the resident conditioning, which [`activation_bytes`] accounts
    /// for separately.
    ///
    /// sc-25909: until this revision the hidden tensors were priced at bf16 on every tier, so a
    /// packed tier's denoise was priced at half its width — at ten references and 2048², 10.57 GiB
    /// against the 21.12 GiB the f32 tensors hold. The bf16 tier's figure is unchanged. The one
    /// recorded observation agrees in direction: sc-24114's 2048² two-step records (SceneWorks
    /// `docs/calibration/sc-24114/`) put the denoise transient at 3.02 GiB on bf16 and 5.28 GiB on
    /// both q8 and q4 — above the 3.05 GiB the bf16-width model priced the packed tiers at, and
    /// below the 6.10 GiB priced here.
    pub const fn dit_activation_bytes(tier: Tier, tokens: u64) -> u64 {
        tokens
            * DIT_INNER
            * (DIT_LIVE_HIDDEN_TENSORS + MLX_MAX_ACTIVE_TASKS + 1)
            * dit_compute_width(tier)
            + tokens * DIT_ROPE_BYTES_PER_TOKEN
    }

    /// Bytes of one full-resolution decoder map at `width × height`.
    pub const fn full_res_map_bytes(width: u32, height: u32) -> u64 {
        VAE_FULL_RES_CHANNELS * width as u64 * height as u64 * VAE_ELEMENT_WIDTH
    }

    /// `[h·w, h·w]` f32 matrices live in the decode **head**'s global attention: the mid-block's
    /// single-head self-attention spans every latent position with `head_dim` = 1152, far past
    /// the fused SDPA kernel's head width, so MLX materialises the score matrix — `q·kᵀ`, its
    /// scaling and the softmax output — and, because every one of them is its own command buffer
    /// whose arrays are released only when its completion closure is destroyed at the next pool
    /// drain, the same three again. Six matrices of `image_tokens²` elements; at 2048² each is
    /// 1 GiB. The head runs once, untiled, **before**
    /// the tail, so it competes with the tail for the decode peak rather than adding to it.
    ///
    /// Measured 2026-09-23 on the bounded 2048² path: a 5.55 GiB decode transient against the
    /// 6.06 GiB this term derives (the tile maps are 0.15 GiB each and cannot reach it); an
    /// earlier run with a 1.4 GiB tighter memory limit showed 3.96 GiB, the limit engaged.
    pub const VAE_HEAD_ATTENTION_MATRICES: u64 = 6;

    /// The decode head's attention transient at `width × height`:
    /// [`VAE_HEAD_ATTENTION_MATRICES`] `[tokens, tokens]` f32 matrices.
    pub const fn vae_head_attention_bytes(width: u32, height: u32) -> u64 {
        let tokens = image_tokens(width, height);
        VAE_HEAD_ATTENTION_MATRICES * tokens * tokens * VAE_ELEMENT_WIDTH
    }

    const fn max(a: u64, b: u64) -> u64 {
        if a > b {
            a
        } else {
            b
        }
    }

    /// Derived VAE decode transient for one untiled `width × height` decode: the larger of the
    /// head's attention matrices and the tail's [`VAE_PIPELINED_DECODE_MAPS`] full-res maps (the
    /// tail, at every size from 512² up).
    pub const fn vae_decode_activation_bytes(width: u32, height: u32) -> u64 {
        max(
            vae_head_attention_bytes(width, height),
            VAE_PIPELINED_DECODE_MAPS * full_res_map_bytes(width, height),
        )
    }

    /// Derived VAE decode transient when the decode is bounded: the head runs once at full latent
    /// extent (its attention matrices are the peak at every preset), then the full-resolution tail
    /// runs one `tile_edge²` tile at a time behind a per-tile `eval` (so the pipelined set is a
    /// tile's, [`VAE_PIPELINED_DECODE_MAPS`] maps of `tile_edge²`); plus the blended RGBA f32
    /// output canvas the tiles are folded into, which is live through both. `overlap` shapes the
    /// tile grid, not the tile the tail decodes — `gen_core::tiling::split_spatial` cuts
    /// `tile_edge`-wide tiles at a `tile_edge − overlap` stride — so it does not enter the bytes.
    ///
    /// **Known err-low where the tile term binds.** Measured 2026-09-23 at 1024² through the
    /// bounded default (nine 512/64 tiles): a 4.98 GiB decode transient against the 3.53 GiB this
    /// derives — the up-block 3 → 4 transition inside a tile (a 576-channel nearest-upsampled map,
    /// the 288-channel conv and shortcut outputs) is wider than the 144-channel steady state the
    /// map count prices. It never reaches the head term at a preset (5.55 measured against 6.06
    /// derived at 2048², the tail hidden under it), so no floor moves; the request budget's 1 GiB
    /// slack and the memory limit absorbed it (37.2 GB footprint peak at 1024²).
    pub const fn tiled_vae_decode_activation_bytes(
        width: u32,
        height: u32,
        tile_edge: u32,
        _overlap: u32,
    ) -> u64 {
        max(
            vae_head_attention_bytes(width, height),
            VAE_PIPELINED_DECODE_MAPS * full_res_map_bytes(tile_edge, tile_edge),
        ) + 4 * width as u64 * height as u64 * VAE_ELEMENT_WIDTH
    }

    /// Derived VAE **encode** transient for one `width × height` condition image — the reference
    /// route's `vae.encode_mode` in the heavy phase: [`VAE_PIPELINED_DECODE_MAPS`] maps of the
    /// encoder's [`VAE_ENCODE_FULL_RES_CHANNELS`]-channel full-resolution stage, f32. The pipeline
    /// depth, not the reference count, bounds the live set: every reference's encode is lazy and
    /// materializes inside the first denoise step's eval, ten command buffers at a time whatever
    /// the count. The encoder's mid-block attention runs at the 64² latent (6 × 4096² × 4 B =
    /// 384 MiB) and never reaches this term.
    ///
    /// **Derived, err-high.** The one trace (2026-09-23, two 1024²-fitted references, 2048²
    /// target, two steps, `QWEN_IMAGE_2_1_EDIT_CASES=2:2048x2048:2`) put the whole heavy-phase
    /// transient — the lazy reference encodes materializing inside the denoise evals — at
    /// 5.64 GiB (peak_active 35.41 over 29.77 GiB resident), against the 9.38 GiB this term
    /// derives: the encoder's elementwise ops donate their input buffers where the decoder's
    /// residual structure cannot, so fewer than 25 maps are ever allocated. The 25-map figure is
    /// kept as the stated upper bound rather than fitted to one observation.
    pub const fn vae_encode_activation_bytes(width: u32, height: u32) -> u64 {
        VAE_PIPELINED_DECODE_MAPS
            * VAE_ENCODE_FULL_RES_CHANNELS
            * width as u64
            * height as u64
            * VAE_ELEMENT_WIDTH
    }

    /// The warm activation high-water mark of one request **with the prefix KV cache shed**: the
    /// largest of the denoise, decode and — with references — the fitted-1024² reference encode
    /// peaks, plus the conditioning that stays resident across all of them. The cache is priced on
    /// top of this, per request, by [`prefix_kv_cache_demand_bytes`]; it is never part of this
    /// function, the table or a floor.
    ///
    /// `use_negative` doubles the retained conditioning (the positive and negative embeddings are
    /// both alive for the whole denoise). `tile_edge` is the bounded-decode tile, `None` for the
    /// untiled decode; [`super::default_decode_is_bounded`] is the policy that picks between them
    /// when a request does not force tiling. `tier` sets the denoise term's width
    /// ([`dit_activation_bytes`]); the decode and encode terms are the f32 autoencoder's on every
    /// tier.
    pub const fn activation_bytes(
        tier: Tier,
        width: u32,
        height: u32,
        conditioning_tokens: u64,
        reference_count: u32,
        use_negative: bool,
        tile_edge: Option<u32>,
    ) -> u64 {
        let tokens = joint_tokens(width, height, conditioning_tokens, reference_count);
        let denoise = dit_activation_bytes(tier, tokens);
        let decode = match tile_edge {
            Some(edge) => tiled_vae_decode_activation_bytes(width, height, edge, 64),
            None => vae_decode_activation_bytes(width, height),
        };
        let encode = if reference_count > 0 {
            vae_encode_activation_bytes(
                crate::config::OUTPUT_RESOLUTION,
                crate::config::OUTPUT_RESOLUTION,
            )
        } else {
            0
        };
        let branches = if use_negative { 2 } else { 1 };
        // Known, deliberate err-low (sc-25909): the retained conditioning is the text tower's
        // **f32** output on every tier, priced here at bf16 — `rows · 4096 · 2` bytes short per
        // branch: 2 MiB at the 256-row table bound, 8 MiB at the 1024-row cache bound, doubled
        // with a negative branch. At most 16 MiB, under 1.6 % of `MLX_EVAL_SLACK_BYTES`; widening
        // it would move every bf16 figure this module publishes, so it is recorded, not changed.
        // The larger approximation is the 256-row assumption itself (see `TABLE_CONDITIONING_TOKENS`).
        let retained = branches * conditioning_tokens * DIT_INNER * BF16_WIDTH;
        retained + max(max(denoise, decode), encode)
    }

    /// The transient one request is **budgeted** at with the prefix KV cache shed —
    /// [`activation_bytes`] for the decode the request will actually run (forced tile, else the
    /// default policy) plus [`MLX_EVAL_SLACK_BYTES`]. [`request_transient_budget_bytes_for`] is
    /// the number [`super::AllocatorBounds`] hands MLX as the request's cache limit and, on top
    /// of the resident set, as its memory limit — this figure for a prefill render, this plus the
    /// cache for a cached one; the runtime is held to it rather than merely estimated by it.
    ///
    /// `tier` is the loaded tier: a packed tier's denoise is priced at f32
    /// ([`dit_activation_bytes`]), so its budget is above the bf16 tier's wherever the denoise is
    /// the largest term (ten references at a preset, or three and more at 2048²).
    pub fn request_transient_budget_bytes(
        tier: Tier,
        width: u32,
        height: u32,
        conditioning_tokens: u64,
        reference_count: u32,
        use_negative: bool,
        forced_tile_edge: Option<u32>,
    ) -> u64 {
        let tile_edge = forced_tile_edge.or_else(|| {
            super::default_decode_is_bounded(width, height).then_some(super::DECODE_TILE_EDGE)
        });
        activation_bytes(
            tier,
            width,
            height,
            conditioning_tokens,
            reference_count,
            use_negative,
            tile_edge,
        ) + MLX_EVAL_SLACK_BYTES
    }

    /// [`request_transient_budget_bytes`] for the prefix-KV-cache mode the request runs
    /// (sc-25905): the cache-shed budget at `tier` for [`PrefixKvCacheMode::Prefill`], and that
    /// plus [`prefix_kv_cache_demand_bytes`] at `tier` for [`PrefixKvCacheMode::Cached`].
    ///
    /// `conditioning_tokens` is the cache-shed model's argument and prices only the shed part;
    /// the cache surcharge always uses its own bounds.
    ///
    /// This is the transient the generator bounds a request to on top of its resident set, for
    /// the mode it is about to run ([`super::AllocatorBounds::enter_retaining`]) — a cached
    /// render never runs under the prefill budget.
    #[allow(clippy::too_many_arguments)]
    pub fn request_transient_budget_bytes_for(
        kv_cache: PrefixKvCacheMode,
        tier: Tier,
        width: u32,
        height: u32,
        conditioning_tokens: u64,
        reference_count: u32,
        use_negative: bool,
        forced_tile_edge: Option<u32>,
    ) -> u64 {
        let shed = request_transient_budget_bytes(
            tier,
            width,
            height,
            conditioning_tokens,
            reference_count,
            use_negative,
            forced_tile_edge,
        );
        match kv_cache {
            PrefixKvCacheMode::Prefill => shed,
            PrefixKvCacheMode::Cached => {
                shed + prefix_kv_cache_demand_bytes(
                    tier,
                    width,
                    height,
                    reference_count,
                    use_negative,
                )
            }
        }
    }

    /// One published row of the derived table: a tier at a preset.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TableRow {
        pub tier: Tier,
        pub preset: SizePreset,
        /// Weights held at once under the `Resident` policy.
        pub resident_weight_bytes: u64,
        /// `max(tower, DiT + VAE)` under the `Sequential` policy.
        pub sequential_weight_floor_bytes: u64,
        /// Warm transient at [`TABLE_CONDITIONING_TOKENS`], no references, no negative branch,
        /// untiled decode ([`VAE_PIPELINED_DECODE_MAPS`] maps).
        pub activation_bytes: u64,
        /// The same with bounded decode engaged at the shipped 512/64 geometry.
        pub tiled_activation_bytes: u64,
        /// Whether the **default** decode at this preset is the bounded one
        /// ([`super::default_decode_is_bounded`]).
        pub default_decode_bounded: bool,
    }

    impl TableRow {
        /// The transient the default path runs at this preset: `tiled_activation_bytes` where the
        /// default decode is bounded, else `activation_bytes`.
        pub const fn default_activation_bytes(self) -> u64 {
            if self.default_decode_bounded {
                self.tiled_activation_bytes
            } else {
                self.activation_bytes
            }
        }

        /// Derived request peak under `Sequential` + bounded decode — the configuration a memory-
        /// constrained host runs.
        pub const fn bounded_peak_bytes(self) -> u64 {
            self.sequential_weight_floor_bytes + self.tiled_activation_bytes
        }

        /// Derived request peak under `Resident` + **untiled** decode — what a caller that forces
        /// the single pass above the threshold pays. Not the default path at any preset.
        pub const fn resident_peak_bytes(self) -> u64 {
            self.resident_weight_bytes + self.activation_bytes
        }

        /// Derived request peak under `Resident` on the **default** path — the number a
        /// consumer's floor should be built from.
        pub const fn default_peak_bytes(self) -> u64 {
            self.resident_weight_bytes + self.default_activation_bytes()
        }
    }

    /// The default-path activation of `tier` at `width × height` under the table's assumptions
    /// ([`TABLE_CONDITIONING_TOKENS`], no references, no negative branch): the decode the policy
    /// picks ([`super::default_decode_is_bounded`]) against the denoise at `tier`'s width.
    pub fn default_activation_bytes_at(tier: Tier, width: u32, height: u32) -> u64 {
        activation_bytes(
            tier,
            width,
            height,
            TABLE_CONDITIONING_TOKENS,
            0,
            false,
            super::default_decode_is_bounded(width, height).then_some(super::DECODE_TILE_EDGE),
        )
    }

    /// The preset whose default-path peak is the largest on `tier`: the largest-**area** preset,
    /// 2400×1792, on every tier, because with every preset decoding bounded the peak there is the
    /// decode head's attention (quadratic in the token count, 6.31 GiB against 6.0 at the 2048²
    /// default) and the canvas; the denoise (linear in area — 3.16 GiB at bf16, 6.25 GiB at the
    /// packed tiers' f32) is below it there. (At the 2048² default a packed tier's f32 denoise,
    /// 6.10 GiB, overtakes that preset's 6.06 GiB bounded decode, still below 2400×1792's.)
    pub fn default_path_peak_max_preset(tier: Tier) -> SizePreset {
        crate::config::PRESETS
            .into_iter()
            .max_by_key(|preset| default_activation_bytes_at(tier, preset.width, preset.height))
            .expect("the preset table is non-empty")
    }

    /// The largest default-path request peak of `tier` over the **preset table** — the number a
    /// consumer floor is built from: `resident + default_activation_bytes` at
    /// [`default_path_peak_max_preset`]. Since every area above 512² decodes bounded, the
    /// default-path activation is monotonic in area (head attention + canvas + denoise all grow
    /// with it), so the largest-area preset binds and no sub-preset geometry can exceed it; the
    /// single-pass region (≤ 512², 3.52 GiB) is far below.
    ///
    /// The *admissible* domain is wider than the presets: `Capabilities::max_size` admits any
    /// side up to 2752 on the 32-px grid, and at 2752² (7.57 Mpx, no preset) the head's
    /// attention alone is 19.56 GiB — see [`admissible_square_peak_bytes`]. The floor rule is
    /// stated on the presets, as the manifest's "at the 2048-square default preset" rule always
    /// was; a caller that admits off-preset geometry must price it from
    /// [`default_activation_bytes_at`].
    pub fn default_path_peak_max_bytes(tier: Tier) -> u64 {
        default_path_peak_max_bytes_for(Variant::Base, tier)
    }

    /// [`default_path_peak_max_bytes`] for `variant` — the number a consumer floor for that
    /// engine id is built from: `variant`'s resident weights plus the **same** default-path
    /// activation. For the Turbo checkpoint that is the base figure less the autoencoder's
    /// resident difference ([`VAE_BYTES`] − [`TURBO_VAE_BYTES`]) and nothing else. Derived, not
    /// measured.
    pub fn default_path_peak_max_bytes_for(variant: Variant, tier: Tier) -> u64 {
        let preset = default_path_peak_max_preset(tier);
        resident_weights_for(variant, tier).resident_total()
            + default_activation_bytes_at(tier, preset.width, preset.height)
    }

    /// The default-path peak of `tier` at the largest admissible square, `max_side²` — off every
    /// preset, published so the gap to the preset-based floor is a stated number, not a surprise.
    pub fn admissible_square_peak_bytes(tier: Tier) -> u64 {
        admissible_square_peak_bytes_for(Variant::Base, tier)
    }

    /// [`admissible_square_peak_bytes`] for `variant`: its resident weights, the same activation.
    pub fn admissible_square_peak_bytes_for(variant: Variant, tier: Tier) -> u64 {
        let side = super::admission_geometry().max_side;
        resident_weights_for(variant, tier).resident_total()
            + default_activation_bytes_at(tier, side, side)
    }

    /// The full derived table: every tier at every upstream preset, densest tier first.
    pub fn table() -> Vec<TableRow> {
        table_for(Variant::Base)
    }

    /// [`table`] for `variant`: its resident weights and staged floor beside the same activation
    /// columns. Every Turbo row is derived and unmeasured.
    pub fn table_for(variant: Variant) -> Vec<TableRow> {
        let mut rows = Vec::with_capacity(Tier::ALL.len() * crate::config::PRESETS.len());
        for tier in Tier::ALL {
            let weights = resident_weights_for(variant, tier);
            for preset in crate::config::PRESETS {
                rows.push(TableRow {
                    tier,
                    preset,
                    resident_weight_bytes: weights.resident_total(),
                    sequential_weight_floor_bytes: weights.sequential_floor(),
                    activation_bytes: activation_bytes(
                        tier,
                        preset.width,
                        preset.height,
                        TABLE_CONDITIONING_TOKENS,
                        0,
                        false,
                        None,
                    ),
                    tiled_activation_bytes: activation_bytes(
                        tier,
                        preset.width,
                        preset.height,
                        TABLE_CONDITIONING_TOKENS,
                        0,
                        false,
                        Some(super::DECODE_TILE_EDGE),
                    ),
                    default_decode_bounded: super::default_decode_is_bounded(
                        preset.width,
                        preset.height,
                    ),
                });
            }
        }
        rows
    }
}

// ================================================================================================
// Default decode policy and the request-scoped allocator bounds (sc-24114).
// ================================================================================================

/// The provider's automatic decode policy: whether a `width × height` request that does not force
/// tiling (`GenerationMemory::tile_vae_decode`) decodes bounded at the shipped 512/64 geometry.
///
/// **Tiling is a memory optimization and is preferred wherever it saves memory** (product decision
/// on sc-24114: bitwise parity with the candle lane is not required, the renders must look the
/// same, which the tiling parity tests establish at ≤ 2/255 mean). So: `true` wherever the
/// untiled decode's pipelined transient ([`derived::vae_decode_activation_bytes`], 25 full-res
/// maps) exceeds the bounded transient that replaces it
/// ([`derived::tiled_vae_decode_activation_bytes`] at [`DECODE_TILE_EDGE`]/[`DECODE_OVERLAP`]:
/// 25 maps of one 512² tile, or the head's attention matrices where those are larger, plus the
/// RGBA canvas). The two are equal at exactly 512² and the untiled cost grows 14.4 kB/px against
/// the bounded cost's 16 B/px, so every area above 512² — the fitted 1024² grid (14.06 GiB
/// untiled vs 3.52 bounded) and every upstream preset (56.25 vs 6.06 at 2048²) — decodes
/// bounded; at and below 512² the decode is the exact single pass, which is also where the tiler
/// itself would run one tile. Tier-independent by construction: the seam is a property of the
/// geometry, and a q4 render must not diverge from a bf16 one at the same size.
///
/// The shared `GenerationMemory` field only *forces* tiling; `false` (and an absent block) means
/// "the provider's own threshold applies", so there is no request-level way to ask for an untiled
/// decode above the threshold. That is deliberate: the untiled transient at a preset is a
/// multiple of every tier's resident set.
pub const fn default_decode_is_bounded(width: u32, height: u32) -> bool {
    derived::vae_decode_activation_bytes(width, height)
        > derived::tiled_vae_decode_activation_bytes(
            width,
            height,
            DECODE_TILE_EDGE,
            DECODE_OVERLAP,
        )
}

/// Request-scoped MLX allocator bounds (sc-24114). Two knobs, both restored on drop:
///
/// * **cache limit** (`mlx_rs::memory::set_cache_limit`): the allocator returns freed buffers
///   above it to the OS immediately instead of pooling them up to ~0.95 × the device's
///   recommended working set. Set to the request's transient budget, the process footprint the OS
///   (and the campaign's ceiling) sees tracks `active + budget` instead of growing to the pool
///   line — the untiled 2048² decode left 64.68 GiB pooled with the limit unset. This is the knob
///   the footprint numbers rest on.
/// * **memory limit** (`mlx_rs::memory::set_memory_limit`): MLX's eval loop drains in-flight
///   command buffers while active memory is above it. Set to the resident set plus the budget it
///   is **defence in depth that the derived table does not credit**: a retired command buffer's
///   arrays are released one autorelease-pool drain after it completes, so the loop cannot get
///   back under the limit once the lagging releases exceed the budget, and it then proceeds one op
///   at a time (17 maps measured at 1024² untiled against 25 free-running). It cannot fail a
///   request: with nothing in flight it never waits.
///
/// Neither changes a single computed value: the memory limit only reorders when work is committed
/// and the cache limit only decides where a dead buffer goes.
pub struct AllocatorBounds {
    previous_memory_limit: usize,
    previous_cache_limit: usize,
}

impl AllocatorBounds {
    /// Bound the allocator for one request: memory limit `resident + transient_budget`, cache limit
    /// `transient_budget`. `resident_bytes` is the larger of what is active now (a warm resident
    /// pair) and the tier's derived resident set (a staged request enters with nothing loaded).
    ///
    /// Both limits are process-global, and a harness may already have lowered one — the memory
    /// cap `mlx_gen::memory::apply_memory_cap_env` installs, a caller's own cache bound — so each
    /// is installed as `min(previous, request)`: a request can only ever tighten what it found.
    pub fn enter(resident_bytes: u64, transient_budget_bytes: u64) -> Self {
        Self::enter_retaining(resident_bytes, transient_budget_bytes, 0)
    }

    /// [`Self::enter`] for a request that also **holds** `retained_bytes` of live arrays for the
    /// length of its denoise loop — the prefix KV caches (sc-25905). The memory limit is
    /// `resident + transient_budget + retained`; the cache limit stays `transient_budget`: the
    /// caches are live arrays the request owns, not freed buffers, so they raise how much may be
    /// active and leave how much dead memory the allocator may pool where it was.
    pub fn enter_retaining(
        resident_bytes: u64,
        transient_budget_bytes: u64,
        retained_bytes: u64,
    ) -> Self {
        let resident = resident_bytes.max(mlx_rs::memory::get_active_memory() as u64);
        let memory_limit = usize::try_from(
            resident
                .saturating_add(transient_budget_bytes)
                .saturating_add(retained_bytes),
        )
        .unwrap_or(usize::MAX);
        let cache_limit = usize::try_from(transient_budget_bytes).unwrap_or(usize::MAX);
        let (previous_memory_limit, previous_cache_limit) = Self::current();
        mlx_rs::memory::set_memory_limit(memory_limit.min(previous_memory_limit));
        mlx_rs::memory::set_cache_limit(cache_limit.min(previous_cache_limit));
        Self {
            previous_memory_limit,
            previous_cache_limit,
        }
    }

    /// The limits currently installed, `(memory, cache)`, for tests and traces.
    pub fn current() -> (usize, usize) {
        let cache = mlx_rs::memory::set_cache_limit(0);
        mlx_rs::memory::set_cache_limit(cache);
        (mlx_rs::memory::get_memory_limit(), cache)
    }
}

impl Drop for AllocatorBounds {
    fn drop(&mut self) {
        mlx_rs::memory::set_memory_limit(self.previous_memory_limit);
        mlx_rs::memory::set_cache_limit(self.previous_cache_limit);
    }
}

// ================================================================================================
// The prefix KV cache as a request-selected execution domain (sc-25905).
// ================================================================================================

/// The prefix-KV-cache modes both engine ids implement, declared on
/// `Capabilities::execution` so the shared request floor admits them and a planner can discover
/// them.
pub const PREFIX_KV_CACHE_MODES: [PrefixKvCacheMode; 2] = PrefixKvCacheMode::ALL;

/// The mode one request runs: its `GenerationMemory::prefix_kv_cache`, or
/// [`PrefixKvCacheMode::Prefill`] when the request selects nothing.
///
/// The unset default is the path that holds no cache, on purpose. A request with no selection was
/// admitted — if it was admitted at all — against a budget that does not price the cache, and at
/// ten references the cache is 20 GiB per prompt branch; running it uninvited would put a request
/// that fitted yesterday over its budget today. The caller that owns the budget opts in.
pub fn prefix_kv_cache_for(req: &mlx_gen::GenerationRequest) -> PrefixKvCacheMode {
    req.memory
        .and_then(|memory| memory.prefix_kv_cache)
        .unwrap_or(PrefixKvCacheMode::Prefill)
}

/// `GenerationWarning::code` of the warning a render carries when a `Cached` selection ran
/// prefill because its real caches exceeded the priced bound (`PrefixKvCacheReport::overflow`).
pub const PREFIX_KV_CACHE_OVERFLOW_WARNING: &str = "prefix_kv_cache_shed_over_priced_bound";

/// Whether a `Cached` request's real caches exceed what it was priced at — `Some` means the
/// generator must run prefill.
///
/// Both sides are [`derived::prefix_kv_cache_model_bytes`] over the **loaded** transformer's own
/// shape, so they compare directly whatever the checkpoint's size: `actual` from each branch's
/// real prefix length at the transformer's compute dtype, `priced` from
/// [`derived::prefix_kv_cache_priced_prefix_tokens`] at [`derived::dit_compute_width`] for the
/// loaded `tier`. On the released checkpoints `priced` is exactly
/// [`derived::prefix_kv_cache_demand_bytes`] — the number the consumer admitted.
///
/// Three things can put a request past its price, and all three shed rather than fail: a prompt
/// branch with more text rows than [`derived::PREFIX_KV_CACHE_CONDITIONING_TOKENS`], a checkpoint
/// whose fitted reference grid exceeds [`derived::PREFIX_KV_CACHE_REFERENCE_TOKENS`], and a
/// checkpoint that computes wider than its tier is priced at.
pub fn prefix_kv_cache_overflow(
    provider_id: &str,
    config: &crate::config::TransformerConfig,
    compute_dtype: mlx_rs::Dtype,
    tier: Tier,
    branch_prefix_tokens: &[u64],
    reference_count: u32,
    target_tokens: u64,
) -> mlx_gen::Result<Option<gen_core::PrefixKvCacheOverflow>> {
    let element_width = match compute_dtype {
        mlx_rs::Dtype::Float32 => derived::F32_WIDTH,
        mlx_rs::Dtype::Bfloat16 | mlx_rs::Dtype::Float16 => derived::BF16_WIDTH,
        other => {
            return Err(mlx_gen::Error::Msg(format!(
                "{provider_id}: the prefix KV cache cannot be priced at compute dtype {other:?}"
            )))
        }
    };
    let bytes = |width: u64, prefixes: &[u64]| {
        derived::prefix_kv_cache_model_bytes(
            config.num_layers as u64,
            (config.num_attention_heads * config.attention_head_dim) as u64,
            config.attention_head_dim as u64,
            width,
            prefixes,
            target_tokens,
        )
    };
    let actual_bytes = bytes(element_width, branch_prefix_tokens);
    let priced_prefixes = vec![
        derived::prefix_kv_cache_priced_prefix_tokens(reference_count);
        branch_prefix_tokens.len()
    ];
    let priced_bytes = bytes(derived::dit_compute_width(tier), &priced_prefixes);
    Ok(
        (actual_bytes > priced_bytes).then_some(gen_core::PrefixKvCacheOverflow {
            actual_bytes,
            priced_bytes,
        }),
    )
}

// ================================================================================================
// Admission geometry — what a consumer must gate on.
// ================================================================================================

/// The geometry envelope `qwen_image_2_1` reports to its consumer contract so SceneWorks can admit
/// or refuse a request **without silently shrinking it** (sc-24112).
///
/// A caller that only knows `max_size` cannot bound this route: the joint sequence the DiT attends
/// over grows with the reference count as well as the target area, and the DiT transient is linear
/// in that sequence. These fields make both axes explicit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionGeometry {
    /// Longest side any preset uses (`Capabilities::max_size`).
    pub max_side: u32,
    /// Largest preset **area** in pixels — the real driver, and **not** `max_side²` nor the square
    /// preset: 2752×1536 is the *widest* (4.23 Mpx) and 2048×2048 the *default* (4.19 Mpx), but the
    /// 4:3 2400×1792 preset is the largest by area (4.30 Mpx). A consumer that budgeted from
    /// `max_size` or from the default preset would under-budget the real worst case.
    pub max_preset_area: u64,
    /// Latent tokens the largest-area preset contributes.
    pub max_target_image_tokens: u64,
    /// Most reference images the joint layout accepts ([`MAX_REFERENCE_IMAGES`]).
    pub max_reference_images: u32,
    /// Latent tokens **one** reference adds — [`derived::REFERENCE_FIT_TOKENS`], the fitted 1024²
    /// grid every condition image is resized to, **not** the target's own token count. References
    /// are extra image-token blocks; there is no separate reference budget.
    pub tokens_per_max_reference: u64,
    /// The worst-case joint sequence: the largest-area target plus
    /// [`Self::max_reference_images`] fitted references, plus the conditioning tokens the published
    /// table assumes.
    pub max_joint_tokens: u64,
    /// Pixels one latent token covers on each axis.
    pub pixels_per_token: u64,
    /// Images one request may ask for (`Capabilities::max_count`); they render sequentially, so
    /// this multiplies time rather than peak.
    pub max_batch: u32,
}

/// The route's admission envelope, derived from the frozen presets and the joint-layout limit.
pub fn admission_geometry() -> AdmissionGeometry {
    let max_side = PRESETS
        .iter()
        .map(|p| p.width.max(p.height))
        .max()
        .unwrap_or(0);
    let widest = PRESETS
        .iter()
        .copied()
        .max_by_key(|p| p.width as u64 * p.height as u64)
        .expect("the preset table is non-empty");
    let target_tokens = derived::image_tokens(widest.width, widest.height);
    AdmissionGeometry {
        max_side,
        max_preset_area: widest.width as u64 * widest.height as u64,
        max_target_image_tokens: target_tokens,
        max_reference_images: MAX_REFERENCE_IMAGES as u32,
        tokens_per_max_reference: derived::REFERENCE_FIT_TOKENS,
        max_joint_tokens: derived::joint_tokens(
            widest.width,
            widest.height,
            derived::TABLE_CONDITIONING_TOKENS,
            MAX_REFERENCE_IMAGES as u32,
        ),
        pixels_per_token: derived::PIXELS_PER_TOKEN,
        max_batch: crate::model::descriptor().capabilities.max_count,
    }
}

// ================================================================================================
// Contract.
// ================================================================================================

/// Architecture axes, read from this crate's frozen config types rather than re-parsed here.
///
/// `activation_dtype_width` is the denoise phase's width on `tier` (the axis's contract), through
/// the one source every derived DiT term reads ([`derived::dit_compute_width`]): bf16 on the
/// dense tier, f32 on q8 / q4 (sc-25909; it was published as bf16 on every tier).
fn architecture_facts(tier: Tier) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    use mlx_gen::architecture_facts as af;
    let dit = crate::config::TransformerConfig::production();
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: af::axis(dit.num_attention_heads),
        head_dim: af::axis(dit.attention_head_dim),
        transformer_blocks: af::axis(dit.num_layers),
        // `patch_size == 1`: the 2.1 latents are unpatched, so a latent token IS a latent cell.
        patch_size: af::axis(1),
        latent_channels: af::axis(dit.out_channels),
        vae_spatial_scale: af::axis(derived::PIXELS_PER_TOKEN as usize),
        // Structurally absent: a still-image autoencoder with no temporal axis in this route.
        vae_temporal_scale: None,
        activation_dtype_width: Some(match derived::dit_compute_width(tier) {
            derived::BF16_WIDTH => mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
            _ => mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH,
        }),
        attention_score_budget_elements: None,
    }
}

/// Bytes the resolved tier's components occupy once loaded, read from the snapshot's own tensor
/// headers.
///
/// Public so the ignored real-weights test can hold [`derived::resident_weights`]'s hand-entered
/// parameter counts to what the frozen snapshot actually contains — header reads only, no tensor
/// data.
///
/// Each component is priced at what **its** loader materializes:
///
/// * a **packed** tier is already in its resident form on disk, so it prices
///   [`ResidentProjection::Stored`]; a **dense** snapshot with a Q4/Q8 request is quantized at load,
///   so it prices [`ResidentProjection::GroupQuantized`] at the tier's bit-width — one width for
///   every packable component, because a tier is a whole-pipeline contract (the earlier Q8 tower
///   floor on the q4 tier was withdrawn; `Tier::text_encoder_bits == Tier::transformer_bits`);
/// * the language tower prices the loaded `model.language_model.*` prefix only. The checkpoint's
///   untied `lm_head` and the whole `model.visual.*` tower are on disk but materialized by nothing
///   on this route, so they are [`ResidentProjection::Omit`] — charging them would bill ~2.4 GB of
///   weights no render touches;
/// * the VAE prices `Stored`: MLX loads it at the on-disk dtype, f32 for the base checkpoint and
///   bf16 for the distilled Turbo one, so the same rule prices both;
/// * a LoRA/LoKr stack (sc-24156) is an overlay, never a base component: it prices into
///   `overlay_bytes` (the residual factors plus any materialized LyCORIS delta), never into
///   `base_bytes`.
pub fn asset_facts(spec: &LoadSpec, root: &Path) -> CoreResult<MemoryAssetFacts> {
    asset_declaration(spec, root).map(|(facts, _)| facts)
}

/// [`asset_facts`] plus the typed adapter overlay components its `overlay_bytes` sums — one
/// computation, so the aggregate and the component axis cannot disagree.
fn asset_declaration(
    spec: &LoadSpec,
    root: &Path,
) -> CoreResult<(MemoryAssetFacts, Vec<MemoryResidentComponent>)> {
    let tier = resolved_tier(spec, root)?;
    let load_time_quant = crate::quant::installed_tier(root)? == Tier::Bf16;
    let projection = |bits: Option<i32>| -> ResidentProjection {
        match (load_time_quant, bits) {
            (true, Some(bits)) => ResidentProjection::GroupQuantized {
                bits,
                group_size: GROUP_SIZE as usize,
            },
            _ => ResidentProjection::Stored,
        }
    };
    let transformer = projected_safetensors_bytes(root.join("transformer"), |_| {
        projection(tier.transformer_bits())
    })?;
    let te_projection = projection(tier.text_encoder_bits());
    let conditioning = projected_safetensors_bytes(root.join("text_encoder"), |header| {
        if header.name.starts_with(crate::loader::TEXT_ENCODER_PREFIX) {
            te_projection
        } else {
            ResidentProjection::Omit
        }
    })?;
    let decoder = projected_safetensors_bytes(root.join("vae"), |_| ResidentProjection::Stored)?;
    // Which DiT Linears are packed, as an input-width multiple: none (bf16), every width the
    // load-time `QwenImage21Transformer::quantize` can group (a multiple of 32 — it packs at
    // `GROUP_SIZE` when it divides, else at 32), or only `GROUP_SIZE` multiples on a pre-quantized
    // tier (the converter leaves every other width dense).
    let dit_pack_multiple = tier.transformer_bits().map(|_| {
        if load_time_quant {
            LOAD_TIME_PACK_MULTIPLE
        } else {
            GROUP_SIZE as u64
        }
    });
    let overlays = resident_overlay_components(spec, dit_pack_multiple)?;
    let overlay_bytes = overlays
        .iter()
        .try_fold(0_u64, |total, component| {
            total.checked_add(component.resident_bytes)
        })
        .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: overlay byte sum overflow")))?;
    Ok((
        MemoryAssetFacts {
            // The base model only. The shared validator requires `base_bytes` to equal the three
            // base components and to EXCLUDE `overlay_bytes`; the overlay reaches the resident
            // total and every predicted peak through the typed auxiliary components instead
            // (`MemoryProviderContract::total_resident_bytes` / `predicted_peak_from_base`).
            base_bytes: conditioning
                .saturating_add(transformer)
                .saturating_add(decoder),
            conditioning_bytes: conditioning,
            transformer_bytes: transformer,
            decoder_bytes: decoder,
            overlay_bytes,
        },
        overlays,
    ))
}

/// Stable provider-local ids for the adapter overlays [`resident_overlay_components`] declares.
const ADAPTER_RESIDUALS_COMPONENT_ID: &str = "qwen_image_2_1.adapters.forward_residuals";
const ADAPTER_DELTAS_COMPONENT_ID: &str = "qwen_image_2_1.adapters.materialized_deltas";

/// Width of a materialized LyCORIS `[out, in]` delta: the shared install reconstructs it at bf16.
const MATERIALIZED_DELTA_ELEMENT_BYTES: u64 = 2;

/// The smallest group `QwenImage21Transformer::quantize` falls back to: a load-time Q4/Q8 packs
/// every Linear whose input width is a multiple of this and leaves the rest dense.
const LOAD_TIME_PACK_MULTIPLE: u64 = 32;

/// The adapter stack `load_heavy` installs beside the DiT (sc-24156), priced the way it is held.
///
/// * **The factors.** `apply_qwen_image_2_1_adapters` keeps every file's factors on the
///   `AdaptableLinear`s as forward-time residuals, never folded into the base, so they are priced
///   through the shared [`adapter_stack_resident_bytes`] at [`AdapterResidencyMode::Additive`]. A
///   `None` from it means a requested source could not be sized; this fails closed on it rather
///   than declaring a zero the shared validator would wave through.
/// * **The materialized deltas.** The shared LyCORIS install does not keep every LoKr/LoHa as
///   factors. Over a **dense** Linear it reconstructs each LoKr module's full `[out, in]` bf16
///   delta and holds that; over a **packed** one a linear LoKr stays structured (the small
///   Kronecker factors, vec-trick residual), but a tucker (`lokr_t2`) LoKr and every LoHa still
///   materialize. Each such delta is as large as the Linear's own dense weight, so they are priced
///   from the files' headers ([`materialized_delta_bytes`]) against which Linears the resolved
///   tier actually packs (`dit_pack_multiple`, `None` for a dense DiT).
///
/// A materialized module's factors stay priced too: whether the install releases them after the
/// reconstruction is not a contract this crate owns, and the error is in the conservative direction.
fn resident_overlay_components(
    spec: &LoadSpec,
    dit_pack_multiple: Option<u64>,
) -> CoreResult<Vec<MemoryResidentComponent>> {
    let mut components = Vec::new();
    let residuals = adapter_stack_resident_bytes(&spec.adapters, AdapterResidencyMode::Additive)
        .ok_or_else(|| {
            CoreError::Unsupported(format!(
                "{MODEL_ID}: an adapter stack was requested but at least one source could not be \
                 sized; refusing to declare a zero the shared validator would wave through"
            ))
        })?;
    push_overlay(&mut components, ADAPTER_RESIDUALS_COMPONENT_ID, residuals);
    let mut deltas = 0_u64;
    for adapter in &spec.adapters {
        deltas = deltas
            .checked_add(materialized_delta_bytes(&adapter.path, dit_pack_multiple)?)
            .ok_or_else(|| {
                CoreError::Msg(format!("{MODEL_ID}: materialized delta bytes overflow"))
            })?;
    }
    push_overlay(&mut components, ADAPTER_DELTAS_COMPONENT_ID, deltas);
    Ok(components)
}

/// Record one adapter overlay, skipping a zero: the shared validator refuses a declared component
/// with zero bytes, and a component that measured zero is not evidence of residency anyway.
fn push_overlay(into: &mut Vec<MemoryResidentComponent>, id: &str, resident_bytes: u64) {
    mlx_gen::request_scope::push_unbounded_overlay(
        into,
        id,
        MemoryComponentKind::AdapterStack,
        resident_bytes,
    );
}

/// Bytes of the full `[out, in]` bf16 deltas the shared LyCORIS install materializes for the adapter
/// file at `path`, read from its safetensors headers (no tensor data).
///
/// A module materializes when it is a **LoHa** (no deferred form exists), a **tucker** LoKr
/// (`lokr_t2`, no 2-D matrix form), or a LoKr whose target Linear is **dense** — every target when
/// `pack_multiple` is `None`, otherwise a target whose input width (`c·d` of the `[a,c] ⊗ [b,d]`
/// factors) is not a multiple of it. A linear LoKr over a packed Linear stays structured and costs
/// nothing beyond its factors; a LoRA file carries no LyCORIS keys and prices zero here. A module
/// whose factor set cannot describe a delta fails closed — the install refuses it too.
fn materialized_delta_bytes(path: &Path, pack_multiple: Option<u64>) -> CoreResult<u64> {
    use gen_core::weightsmeta::{
        safetensors_path_tensor_headers, split_factor_key, LOHA_TP_SUFFIXES, LOKR_TP_SUFFIXES,
    };
    use std::collections::BTreeMap;

    type Factors<'a> = BTreeMap<&'a str, &'a [usize]>;
    let headers = safetensors_path_tensor_headers(path)?;
    let mut lokr: BTreeMap<&str, Factors<'_>> = BTreeMap::new();
    let mut loha: BTreeMap<&str, Factors<'_>> = BTreeMap::new();
    for header in &headers {
        if let Some((module, factor)) = split_factor_key(&header.name, &LOKR_TP_SUFFIXES) {
            lokr.entry(module)
                .or_default()
                .insert(factor, header.shape.as_slice());
        } else if let Some((module, factor)) = split_factor_key(&header.name, &LOHA_TP_SUFFIXES) {
            loha.entry(module)
                .or_default()
                .insert(factor, header.shape.as_slice());
        }
    }

    let refuse = |module: &str, what: &str| {
        CoreError::Unsupported(format!(
            "{MODEL_ID}: adapter {} module `{module}` {what}; its materialized delta cannot be \
             priced",
            path.display()
        ))
    };
    fn numel(shape: &[usize]) -> u64 {
        shape.iter().map(|&d| d as u64).product()
    }
    // A low-rank pair `a [p, r] · b [r, q, k…]` reconstructs `[p, q, k…]`.
    fn low_rank(a: &[usize], b: &[usize]) -> Option<u64> {
        Some((*a.first()? as u64).saturating_mul(numel(b.get(1..)?)))
    }
    // A tucker triple `einsum(t [i, j, k…], a [i, p], b [j, q]) → [p, q, k…]`.
    fn tucker(t: &[usize], a: &[usize], b: &[usize]) -> Option<u64> {
        Some(
            (*a.get(1)? as u64)
                .saturating_mul(*b.get(1)? as u64)
                .saturating_mul(numel(t.get(2..)?)),
        )
    }

    let mut elements = 0_u64;
    for (&module, f) in &lokr {
        // Each factor's element count, and its column count (`c` / `d`) where it has a 2-D form.
        let (w1, w1_cols) = match (f.get("lokr_w1"), f.get("lokr_w1_a"), f.get("lokr_w1_b")) {
            (Some(w), _, _) => (Some(numel(w)), w.get(1).copied()),
            (None, Some(a), Some(b)) => (low_rank(a, b), b.get(1).copied()),
            _ => (None, None),
        };
        let w1 = w1.ok_or_else(|| refuse(module, "has no complete w1 factor"))?;
        let (w2, w2_cols) = match (
            f.get("lokr_w2"),
            f.get("lokr_t2"),
            f.get("lokr_w2_a"),
            f.get("lokr_w2_b"),
        ) {
            (Some(w), _, _, _) => (Some(numel(w)), w.get(1).copied()),
            (None, Some(t), Some(a), Some(b)) => (tucker(t, a, b), None),
            (None, None, Some(a), Some(b)) => (low_rank(a, b), b.get(1).copied()),
            _ => (None, None),
        };
        let w2 = w2.ok_or_else(|| refuse(module, "has no complete w2 factor"))?;
        // The shared install defers exactly a 2-D (non-tucker) LoKr over a packed base.
        let target_is_packed = match (pack_multiple, w1_cols, w2_cols) {
            (Some(multiple), Some(c), Some(d)) => {
                ((c as u64) * (d as u64)).is_multiple_of(multiple)
            }
            _ => false,
        };
        let structured = target_is_packed
            && !f.contains_key("lokr_t2")
            && f.values().all(|shape| shape.len() == 2);
        if structured {
            continue;
        }
        // `kron(w1, w2)` holds `|w1| · |w2|` elements, reshaped to the base's `[out, in]`.
        elements = elements.saturating_add(w1.saturating_mul(w2));
    }
    for (&module, f) in &loha {
        // `ΔW = (w1_a·w1_b) ⊙ (w2_a·w2_b)`: one `[out, in]` delta, sized by the first pair.
        let (Some(a), Some(b)) = (f.get("hada_w1_a"), f.get("hada_w1_b")) else {
            return Err(refuse(module, "has no complete hada_w1 pair"));
        };
        let delta = match f.get("hada_t1") {
            Some(t) => tucker(t, a, b),
            None => low_rank(a, b),
        }
        .ok_or_else(|| refuse(module, "has a malformed hada_w1 pair"))?;
        elements = elements.saturating_add(delta);
    }
    Ok(elements.saturating_mul(MATERIALIZED_DELTA_ELEMENT_BYTES))
}

/// The tier this load resolves to: the installed tier of a packed snapshot, or the requested tier
/// of a dense one. Refuses a request the snapshot cannot serve, by the same rule
/// [`crate::quant::needs_load_time_quant`] applies at load.
fn resolved_tier(spec: &LoadSpec, root: &Path) -> CoreResult<Tier> {
    crate::quant::needs_load_time_quant(root, spec.quantize)?;
    match crate::quant::installed_tier(root)? {
        Tier::Bf16 => Tier::from_selected(spec.quantize).ok_or_else(|| {
            // Unreachable in practice — `needs_load_time_quant` refused a non-affine request one
            // line up — but the refusal wording stays the shared one.
            CoreError::Unsupported(spec.quantize.map_or_else(
                || format!("{MODEL_ID}: a dense snapshot resolves to the bf16 tier"),
                crate::quant::non_affine_quant_refusal,
            ))
        }),
        installed => Ok(installed),
    }
}

/// Constrained score-element budget for block-causal chunked attention (rung 3).
pub const ATTENTION_CHUNK_SIZE: u32 =
    gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
/// Default bounded transformer window (rung 4): 1 block materialized at a time.
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
/// Published bounded transformer window ladder (divisors of `DIT_BLOCKS = 32` strictly below 32).
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 16];

/// Whether `spec` can stream the 32-block DiT trunk window by window.
pub(crate) fn is_streamable_spec(spec: &LoadSpec) -> bool {
    matches!(spec.load_shape, mlx_gen::LoadShape::DeferredMaterialization)
        && matches!(spec.weights, WeightsSource::Dir(_))
}

/// Resolve the block-causal attention score budget for `req`.
pub(crate) fn attention_budget_for(
    req: &mlx_gen::GenerationRequest,
) -> mlx_gen::attention::AttentionBudget {
    let memory = req.memory.unwrap_or_default();
    if memory.chunk_attention {
        let budget = memory
            .attention_chunk_size
            .map(u64::from)
            .unwrap_or(gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET);
        mlx_gen::attention::AttentionBudget::from_score_elements(budget, true)
    } else {
        mlx_gen::attention::AttentionBudget::UNBOUNDED
    }
}

/// Resolve the DiT block window for `req` against the loaded contract.
///
/// * `Ok(None)` — resident DiT (`EagerMaterialization`).
/// * `Ok(Some(window))` — streamed DiT (`DeferredMaterialization`): the admitted bounded window
///   when `stream_transformer_blocks` is set, or an all-covering `num_blocks` window when the
///   request does not select rung 4.
pub(crate) fn resolve_window_size(
    req: &mlx_gen::GenerationRequest,
    contract: &MemoryProviderContract,
    num_blocks: usize,
) -> mlx_gen::Result<Option<usize>> {
    let requested = req
        .memory
        .is_some_and(|memory| memory.stream_transformer_blocks);
    if requested && !contract.lifecycle.transformer_window_materialization {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{}: bounded transformer residency requires DeferredMaterialization and directory weights",
            contract.provider_id
        )));
    }
    if !contract.lifecycle.transformer_window_materialization {
        return Ok(None);
    }
    if requested {
        let memory = req.memory.expect("requested checked");
        if memory.transformer_window_component.unwrap_or_default()
            != gen_core::TransformerComponent::Dit
        {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{}: only the DiT transformer window is implemented",
                contract.provider_id
            )));
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if !TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{}: transformer_window_size={window} is outside published candidates {TRANSFORMER_WINDOW_SIZES:?}",
                contract.provider_id
            )));
        }
        return Ok(Some(window as usize));
    }
    Ok(Some(num_blocks))
}

const DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const QWEN_IMAGE_2_1_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const QWEN_IMAGE_2_1_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];

const QWEN_IMAGE_2_1_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];

/// Declarative [`gen_core::RouteMemoryContractSpec`] for `qwen_image_2_1` and
/// `qwen_image_2_1_turbo`.
pub(crate) fn memory_contract_spec(provider_id: &str) -> gen_core::RouteMemoryContractSpec {
    let variant =
        crate::model::Variant::from_id(provider_id).unwrap_or(crate::model::Variant::Base);
    let fingerprint = calibration_fingerprint(variant);
    let arch = architecture_facts(Tier::Bf16);
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::StandardMlx,
        backend: gen_core::RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: QWEN_IMAGE_2_1_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: QWEN_IMAGE_2_1_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: QWEN_IMAGE_2_1_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: true,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Fixed(fingerprint),
            production_default: gen_core::RouteCalibrationSource::Fixed(fingerprint),
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::StaticDynamicWidth {
            facts: gen_core::RouteStaticArchitectureFacts {
                attention_heads: arch.attention_heads,
                head_dim: arch.head_dim,
                transformer_blocks: arch.transformer_blocks,
                patch_size: arch.patch_size,
                latent_channels: arch.latent_channels,
                vae_spatial_scale: arch.vae_spatial_scale,
                vae_temporal_scale: arch.vae_temporal_scale,
                activation_dtype_width: None,
            },
            width: gen_core::RouteStaticActivationWidth::FromEffectiveQuant {
                bf16: mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
                quantized: mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH,
            },
        },
        phase_facts: Some(gen_core::RoutePhaseFactsSpec {
            staged_weights: gen_core::StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn route_for(provider_id: &str) -> CoreResult<gen_core::RouteRecord> {
    match crate::model::Variant::from_id(provider_id) {
        Some(crate::model::Variant::Base) => Ok(crate::model::route_base()),
        Some(crate::model::Variant::Turbo) => Ok(crate::model::route_turbo()),
        None => Err(CoreError::Unsupported(format!(
            "{provider_id}: not a Qwen-Image 2.1 MLX memory provider"
        ))),
    }
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    runtime_facts_unlabelled(provider_id, spec)
        .map_err(|error| crate::model::labelled_core(provider_id, error))
}

fn runtime_facts_unlabelled(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let Some(variant) = crate::model::Variant::from_id(provider_id) else {
        return Err(CoreError::Unsupported(format!(
            "{provider_id}: not a Qwen-Image 2.1 MLX memory provider"
        )));
    };
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(CoreError::Msg(format!(
            "{provider_id}: memory facts require a snapshot directory"
        )));
    };
    // A contract is never priced for a snapshot the id would refuse to load (sc-25906): the same
    // base/Turbo refusal `load` raises — for a dense snapshot or a converted tier of one, which
    // carries the same signals — reached through the memory registration too.
    crate::model::Schedule::load(variant, root)?;
    let tier = resolved_tier(spec, root)?;
    let (facts, overlays) = asset_declaration(spec, root)?;
    let include_overlay_variable = (!overlays.is_empty()).then_some(true);
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts,
        resident_components: overlays,
        replace_resident_components: true,
        include_overlay_variable,
        resolved_quant_override: Some(tier.selected_quant()),
        ..Default::default()
    })
}

/// The executable contract for a real load — [`weights_free_memory_strategy_contract`] plus the
/// exact on-disk component inventory.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    // E3 (sc-25909): every refusal priced here names the id it was asked for.
    route_for(provider_id)?
        .memory_contract_for_route(spec)
        .map_err(|error| crate::model::labelled_core(provider_id, error))
}

/// Declaration-equivalent contract with no asset facts — the registry conformance surface. It
/// carries the same shape, calibration identity and strategy classification as the loaded contract
/// so nothing can mistake an unpriced surface for evidence.
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    route_for(provider_id)?.weights_free_memory_contract(spec)
}

fn validate_decode(id: &str, edge: Option<u32>, overlap: Option<u32>) -> CoreResult<()> {
    mlx_gen::request_scope::validate_r2_decode_domain(
        id,
        &mlx_gen::gen_core::QWEN_IMAGE_2_1_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

/// The Qwen-Image-2.1 MLX memory profile (sc-27307): requested tier, this route's own gate inside
/// the shared pipeline, and one phased text-to-image fixture per implemented optimized rung.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    gates: gen_core::MemoryProfileGates::within(route_gate),
    fixtures: gen_core::MemoryProfileFixtures::routes(&[
        gen_core::MemoryFixtureRoute::TEXT_TO_IMAGE
            .with_phases(gen_core::MemoryFixturePhases::Always),
    ])
    .implemented_only(),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: gen_core::MemoryNumericTier,
) -> CoreResult<()> {
    // E3 (sc-25909): the id the contract was priced for — the base or the Turbo one.
    let id = contract.provider_id.as_str();
    if !matches!(context.mode, MemoryMode::TextToImage) {
        return Err(CoreError::Unsupported(format!(
            "{id}: this story's route is text-to-image; got {:?}",
            context.mode
        )));
    }
    // References are PRICED, not refused: sc-24110 advertises Reference/MultiReference on this
    // route, and each condition image is an extra joint-sequence block worth
    // `derived::REFERENCE_FIT_TOKENS`. The only reference gate here is the count the joint
    // layout can express; the per-image validation (geometry, grid agreement, the 1..=10 bound
    // as a request error) is `crate::reference`'s, and it must stay there so a bad reference is
    // a request refusal rather than a memory refusal.
    if context.geometry.reference_count as usize > MAX_REFERENCE_IMAGES {
        return Err(CoreError::Unsupported(format!(
            "{id}: {} reference images exceed the {MAX_REFERENCE_IMAGES} the joint layout \
             can express",
            context.geometry.reference_count
        )));
    }
    if context.use_pid {
        return Err(CoreError::Unsupported(format!(
            "{id}: there is no PiD decoder on this route"
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            id,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

/// The provider safety check: the shared handshake, then this route's own gate. It can reject,
/// never swap in a different strategy or tier.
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
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn component_lifetimes(provider_id: &str) -> CoreResult<ComponentLifetimes> {
    let residency = match provider_id {
        MODEL_ID => crate::model::route_base().structure.residency,
        TURBO_MODEL_ID => crate::model::route_turbo().structure.residency,
        other => {
            return Err(CoreError::Unsupported(format!(
                "unknown Qwen-Image 2.1 memory provider {other}"
            )));
        }
    };
    Ok(ComponentLifetimes::from_residency_surface(&residency))
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        registered_execution,
    )
}

/// [`registered_prepare_execution`] for the distilled Turbo id (sc-25900).
pub(crate) fn registered_prepare_turbo_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        TURBO_MODEL_ID,
        spec,
        contract,
        context,
        registered_execution,
    )
}

fn registered_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: gen_core::MemoryNumericTier,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn prepare_execution_for(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn prepare_execution_with_cleanup(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let lifetimes = component_lifetimes(provider_id)?;
    let use_pid = context.use_pid;
    let selection_memory = contract.generation_memory(&context.selection);
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety_check(spec, contract, context),
        cleanup,
        provider_id,
        contract,
        context,
        move |plan| {
            if use_pid {
                return Err(CoreError::Unsupported(format!(
                    "{provider_id}: there is no PiD decoder on this route"
                )));
            }
            if let Some(memory) = selection_memory.filter(|memory| memory.tile_vae_decode) {
                validate_decode(provider_id, memory.decode_tile_edge, memory.decode_overlap)?;
            }
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(crate::config::TransformerConfig::production().num_layers)
        },
    )
}

/// The shared-ladder registration pair this provider publishes.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: |spec| memory_strategy_contract(MODEL_ID, spec),
    safety_check,
};

/// Execution registration for the base Qwen-Image 2.1 provider (`SW-7014`).
pub const MEMORY_EXECUTION_REGISTRATION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };

/// [`MEMORY_REGISTRATION`] for the distilled Turbo id (sc-25900) — the same contract, priced from
/// the Turbo snapshot on disk.
pub const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: TURBO_MODEL_ID,
    contract: |spec| memory_strategy_contract(TURBO_MODEL_ID, spec),
    safety_check,
};

/// Execution registration for the distilled Turbo Qwen-Image 2.1 provider (`SW-7014`).
pub const TURBO_MEMORY_EXECUTION_REGISTRATION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: TURBO_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_turbo_execution,
    };

#[cfg(test)]
mod tests {
    use super::derived::*;
    use super::*;
    use mlx_gen::Quant;

    const GIB: f64 = (1_u64 << 30) as f64;

    #[test]
    fn derived_weight_totals_reconstruct_the_frozen_bf16_snapshot() {
        let bf16 = resident_weights(Tier::Bf16);
        // The pinned `*.safetensors.index.json` totals for the two sharded components, and the
        // stored size of the single-file VAE. If a future pin changes these, the derivation is the
        // thing that must be re-derived — not silently rescaled.
        assert_eq!(bf16.transformer, 14_230_249_472);
        assert_eq!(bf16.conditioning, 15_136_811_008);
        assert_eq!(bf16.decoder, 1_350_961_616);
        assert_eq!(bf16.resident_total(), 30_718_022_096);
    }

    #[test]
    fn packed_bytes_matches_the_shared_resident_projection_arithmetic() {
        // `params · bits / 8` codes plus one bf16 scale + one bf16 bias per group of 64.
        for params in [64_u64, 4096 * 4096, DIT_LINEAR_PARAMS] {
            for bits in [4_u32, 8] {
                assert_eq!(
                    packed_bytes(params, bits),
                    params * bits as u64 / 8 + params / 16,
                    "params {params} at Q{bits}"
                );
            }
        }
    }

    /// The tier ladder is strictly monotone in every component that packs — the tower included,
    /// since a q4 tier runs a q4 tower — and the VAE never moves.
    #[test]
    fn the_derived_tier_ladder_is_strictly_monotone_in_every_packable_component() {
        let bf16 = resident_weights(Tier::Bf16);
        let q8 = resident_weights(Tier::Q8);
        let q4 = resident_weights(Tier::Q4);

        assert!(q8.transformer < bf16.transformer);
        assert!(q4.transformer < q8.transformer);
        assert!(q8.conditioning < bf16.conditioning);
        assert!(
            q4.conditioning < q8.conditioning,
            "a q4 tier runs a q4 tower: {} must be below {}",
            q4.conditioning,
            q8.conditioning
        );
        assert_eq!(bf16.decoder, q4.decoder, "the all-conv VAE never packs");
        assert!(q4.resident_total() < q8.resident_total());
        assert!(q8.resident_total() < bf16.resident_total());

        // The numbers this PR publishes, to 0.01 GiB. They are DERIVED, and pinning them here is
        // what makes a silent change to the derivation visible in review.
        for (tier, resident, floor) in [
            (Tier::Bf16, 28.61, 14.51),
            (Tier::Q8, 16.33, 8.30),
            (Tier::Q4, 9.78, 4.99),
        ] {
            let w = resident_weights(tier);
            assert!(
                (w.resident_total() as f64 / GIB - resident).abs() < 0.01,
                "{tier:?} resident {:.3} GiB != {resident}",
                w.resident_total() as f64 / GIB
            );
            assert!(
                (w.sequential_floor() as f64 / GIB - floor).abs() < 0.01,
                "{tier:?} sequential floor {:.3} GiB != {floor}",
                w.sequential_floor() as f64 / GIB
            );
        }
    }

    /// Staging makes the floor `max`, never the sum — and at Q4 the *text encoder* is the binding
    /// term, which is the finding that justified packing the tower at all.
    #[test]
    fn the_sequential_floor_is_a_max_and_the_heavy_pair_binds_at_every_tier() {
        for tier in Tier::ALL {
            let w = resident_weights(tier);
            assert!(w.sequential_floor() < w.resident_total());
            assert_eq!(
                w.sequential_floor(),
                w.conditioning.max(w.transformer + w.decoder)
            );
        }
        // The DiT + VAE pair binds the staged floor at EVERY tier, because both sides of the max
        // shrink together — which is the point of a whole-pipeline tier. (Under the withdrawn Q8
        // text-encoder floor the tower stayed at 8.03 GiB and became the binding term at q4, so the
        // q4 floor barely moved off q8's: 8.03 instead of 4.99. That is what the floor cost.)
        for tier in Tier::ALL {
            let w = resident_weights(tier);
            assert!(
                w.transformer + w.decoder > w.conditioning,
                "{tier:?}: the heavy pair binds the staged floor ({} vs tower {})",
                w.transformer + w.decoder,
                w.conditioning
            );
            assert_eq!(w.sequential_floor(), w.transformer + w.decoder);
        }
    }

    #[test]
    fn activation_is_linear_in_area_and_covers_every_preset() {
        // The DiT term is exactly linear in token count, hence in area.
        let a = dit_activation_bytes(Tier::Bf16, image_tokens(1024, 1024));
        let b = dit_activation_bytes(Tier::Bf16, image_tokens(2048, 1024));
        let c = dit_activation_bytes(Tier::Bf16, image_tokens(2048, 2048));
        assert_eq!(b, 2 * a);
        assert_eq!(c, 4 * a);

        let rows = table();
        assert_eq!(rows.len(), Tier::ALL.len() * PRESETS.len());
        for preset in PRESETS {
            let tiers: Vec<_> = rows.iter().filter(|r| r.preset == preset).collect();
            assert_eq!(tiers.len(), Tier::ALL.len(), "{} coverage", preset.ratio);
            for row in tiers {
                assert!(row.activation_bytes > 0);
                assert!(
                    row.tiled_activation_bytes < row.activation_bytes,
                    "{} {:?}: bounded decode must lower the transient",
                    preset.ratio,
                    row.tier
                );
                assert!(row.bounded_peak_bytes() < row.resident_peak_bytes());
            }
        }
        // The tiers differ in their activation only through the DiT's compute width (sc-25909):
        // the untiled column is the f32 decode's 25 maps on every tier, and q8 / q4 price their
        // f32 denoise identically — so where the denoise binds (the 2048² bounded column, below)
        // the two packed tiers agree with each other and sit above the bf16 tier.
        for preset in PRESETS {
            let at = |tier| {
                *rows
                    .iter()
                    .find(|r| r.preset == preset && r.tier == tier)
                    .unwrap()
            };
            let (bf16, q8, q4) = (at(Tier::Bf16), at(Tier::Q8), at(Tier::Q4));
            assert_eq!(
                bf16.activation_bytes, q8.activation_bytes,
                "{}",
                preset.ratio
            );
            assert_eq!(q8.activation_bytes, q4.activation_bytes, "{}", preset.ratio);
            assert_eq!(
                q8.tiled_activation_bytes, q4.tiled_activation_bytes,
                "{}",
                preset.ratio
            );
            assert!(
                q8.tiled_activation_bytes >= bf16.tiled_activation_bytes,
                "{}",
                preset.ratio
            );
        }
    }

    #[test]
    fn references_enter_as_extra_image_tokens_and_the_envelope_reports_them() {
        let g = admission_geometry();
        assert_eq!(g.max_side, 2752);
        // The 4:3 2400x1792 preset, NOT the 2752-wide one and NOT the 2048 square default.
        assert_eq!(g.max_preset_area, 2400 * 1792);
        assert!(g.max_preset_area > 2752 * 1536);
        assert!(g.max_preset_area > 2048 * 2048);
        assert_eq!(g.max_target_image_tokens, 150 * 112);
        assert_eq!(g.max_reference_images, 10);
        // `reference::prepare` FITS every condition image to `OUTPUT_RESOLUTION` (1024) before the
        // vision tower and the VAE see it, so one reference is 64x64 latent tokens whatever the
        // target size — NOT the target's 150x112.
        //
        // *Mutation that reds this:* `tokens_per_max_reference: target_tokens` (what this module
        // published before the fix pass), which overstates the envelope by 3.4x.
        assert_eq!(g.tokens_per_max_reference, REFERENCE_FIT_TOKENS);
        assert_eq!(g.tokens_per_max_reference, 64 * 64);
        assert_eq!(g.pixels_per_token, 16);
        assert_eq!(g.max_batch, 8);
        assert_eq!(
            g.max_joint_tokens,
            TABLE_CONDITIONING_TOKENS + 150 * 112 + 10 * 64 * 64,
            "the largest-area target plus ten FITTED references"
        );
        assert_eq!(g.max_joint_tokens, 58_016, "256 + 16_800 + 10 x 4_096");
        // A reference adds a fixed block, so the transient grows linearly in the count at a rate
        // the target size does not change — the quantity a consumer must gate on.
        let bare = dit_activation_bytes(Tier::Bf16, joint_tokens(2048, 2048, 0, 0));
        let one = dit_activation_bytes(Tier::Bf16, joint_tokens(2048, 2048, 0, 1));
        let ten = dit_activation_bytes(Tier::Bf16, joint_tokens(2048, 2048, 0, 10));
        assert_eq!(
            one - bare,
            dit_activation_bytes(Tier::Bf16, REFERENCE_FIT_TOKENS)
        );
        assert_eq!(ten - bare, 10 * (one - bare));
        assert!(
            ten < 11 * bare,
            "fitted references are cheaper than target-sized ones"
        );
    }

    /// The decode and denoise models against the on-device observations this module was corrected
    /// from (sc-24114, bf16, 2026-09-23): a free-running untiled 2048² decode took active memory
    /// from 29.66 GiB to 86.29 GiB — a 56.63 GiB transient — the bounded 2048² decode 5.55 GiB,
    /// and the two-step 2048² denoise 2.77–3.02 GiB. The earlier "3 live maps" model priced the
    /// untiled decode at 6.75 GiB; the pipelined model prices it within 1% of the observation,
    /// the bounded default at its head's 6 GiB of attention matrices, and the denoise at 3.05 GiB.
    ///
    /// *Mutation that reds this:* `VAE_PIPELINED_DECODE_MAPS = VAE_LIVE_FULL_RES_MAPS` (the old
    /// synchronous model), dropping `MLX_MAX_ACTIVE_TASKS` from `dit_activation_bytes`, or pricing
    /// the tile at `(edge + overlap)²`.
    #[test]
    fn the_decode_and_denoise_models_reproduce_the_measured_transients() {
        const MEASURED_UNTILED_2048_GIB: f64 = 56.63;
        const MEASURED_BOUNDED_2048_GIB: f64 = 5.55;
        const MEASURED_DENOISE_2048_GIB: [f64; 2] = [2.77, 3.02];
        let map = full_res_map_bytes(2048, 2048) as f64 / GIB;
        assert!(
            (map - 2.25).abs() < 0.001,
            "one 2048² map is 2.25 GiB, got {map}"
        );
        assert_eq!(VAE_PIPELINED_DECODE_MAPS, 25);

        let untiled = vae_decode_activation_bytes(2048, 2048) as f64 / GIB;
        assert!((untiled - 56.25).abs() < 0.01, "{untiled}");
        assert!(
            (untiled - MEASURED_UNTILED_2048_GIB).abs() / MEASURED_UNTILED_2048_GIB < 0.02,
            "free-running untiled decode: derived {untiled:.2} GiB vs measured \
             {MEASURED_UNTILED_2048_GIB} GiB"
        );
        let bounded =
            tiled_vae_decode_activation_bytes(2048, 2048, super::DECODE_TILE_EDGE, 64) as f64 / GIB;
        assert!((bounded - 6.06).abs() < 0.01, "{bounded}");
        let head = vae_head_attention_bytes(2048, 2048) as f64 / GIB;
        assert!((head - 6.0).abs() < 0.001, "{head}");
        assert!(
            bounded >= MEASURED_BOUNDED_2048_GIB
                && (bounded - MEASURED_BOUNDED_2048_GIB) / MEASURED_BOUNDED_2048_GIB < 0.10,
            "bounded decode: derived {bounded:.2} GiB vs measured {MEASURED_BOUNDED_2048_GIB} GiB"
        );

        let denoise = dit_activation_bytes(
            Tier::Bf16,
            joint_tokens(2048, 2048, TABLE_CONDITIONING_TOKENS, 0),
        ) as f64
            / GIB;
        assert!((denoise - 3.05).abs() < 0.01, "{denoise}");
        assert!(
            denoise > MEASURED_DENOISE_2048_GIB[0] * 0.95
                && denoise < MEASURED_DENOISE_2048_GIB[1] * 1.05,
            "DiT step: derived {denoise:.2} GiB vs measured {MEASURED_DENOISE_2048_GIB:?}"
        );
        // At the presets the bounded decode (its head) is above the DiT step, so the default
        // transient IS the bounded decode plus the retained conditioning.
        let row = table()
            .into_iter()
            .find(|r| r.tier == Tier::Bf16 && r.preset.width == 2048 && r.preset.height == 2048)
            .unwrap();
        assert!(row.default_decode_bounded);
        assert!((row.tiled_activation_bytes as f64 / GIB - 6.06).abs() < 0.01);
        assert!((row.activation_bytes as f64 / GIB - 56.25).abs() < 0.01);
        assert!(
            (row.default_peak_bytes() as f64 / GIB - 34.67).abs() < 0.01,
            "bf16 default peak at 2048²: {:.3} GiB",
            row.default_peak_bytes() as f64 / GIB
        );
        assert!((row.resident_peak_bytes() as f64 / GIB - 84.86).abs() < 0.01);
        // The rule the consumer floors are built from: the default-path peak per tier at the
        // default preset, to 0.01 GiB.
        // sc-25909: at q8 / q4 the f32 denoise (6.10 GiB) overtakes the 6.06 GiB bounded decode
        // at this preset, so their default peaks are 0.04 GiB above the bf16-width figures
        // (22.40 / 15.85) this test pinned before.
        for (tier, peak) in [(Tier::Bf16, 34.67), (Tier::Q8, 22.44), (Tier::Q4, 15.89)] {
            let row = table()
                .into_iter()
                .find(|r| r.tier == tier && r.preset.width == 2048 && r.preset.height == 2048)
                .unwrap();
            assert!(
                (row.default_peak_bytes() as f64 / GIB - peak).abs() < 0.01,
                "{tier:?} default peak {:.3} GiB != {peak}",
                row.default_peak_bytes() as f64 / GIB
            );
        }
    }

    /// The default decode policy: bounded wherever the untiled transient exceeds the bounded one
    /// it replaces — every area above 512², so the fitted 1024² grid and every upstream preset —
    /// and the exact single pass at or below 512²; the budget the allocator bounds are set from
    /// follows the same choice.
    ///
    /// *Mutation that reds this:* `>=` in `default_decode_is_bounded` (512² would tile as one
    /// tile), a threshold on the resident set (which left 1024² single-pass), or a threshold at the
    /// default preset's own area.
    #[test]
    fn the_default_decode_is_bounded_wherever_it_saves_memory() {
        // At exactly 512² the tile IS the image: untiled 3.52 GiB vs bounded 3.52 + canvas.
        let untiled_512 = vae_decode_activation_bytes(512, 512);
        let bounded_512 = tiled_vae_decode_activation_bytes(512, 512, DECODE_TILE_EDGE, 64);
        assert_eq!(
            bounded_512 - untiled_512,
            4 * 512 * 512 * 4,
            "the canvas only"
        );
        assert!((untiled_512 as f64 / GIB - 3.52).abs() < 0.01);
        assert!(!default_decode_is_bounded(512, 512));
        assert!(!default_decode_is_bounded(256, 1024));
        // One grid step more and the single pass costs more than the tiles.
        assert!(default_decode_is_bounded(544, 512));
        assert!(default_decode_is_bounded(512, 544));
        // The fitted 1024² grid: 14.06 GiB untiled against 3.52 + 0.02 (canvas) bounded.
        assert!((vae_decode_activation_bytes(1024, 1024) as f64 / GIB - 14.06).abs() < 0.01);
        assert!(
            (tiled_vae_decode_activation_bytes(1024, 1024, DECODE_TILE_EDGE, 64) as f64 / GIB
                - 3.53)
                .abs()
                < 0.01
        );
        assert!(default_decode_is_bounded(1024, 1024));
        assert!(default_decode_is_bounded(1056, 1024));
        for preset in PRESETS {
            assert!(
                default_decode_is_bounded(preset.width, preset.height),
                "{} decodes bounded by default",
                preset.ratio
            );
        }
        assert!(table().iter().all(|row| row.default_decode_bounded));

        // The budget is the default path's transient plus the slack; a forced tile overrides it.
        let bounded = request_transient_budget_bytes(Tier::Bf16, 2048, 2048, 256, 0, false, None);
        assert_eq!(
            bounded,
            activation_bytes(
                Tier::Bf16,
                2048,
                2048,
                256,
                0,
                false,
                Some(super::DECODE_TILE_EDGE)
            ) + MLX_EVAL_SLACK_BYTES
        );
        let untiled = request_transient_budget_bytes(Tier::Bf16, 1024, 1024, 256, 0, false, None);
        assert_eq!(
            untiled,
            activation_bytes(
                Tier::Bf16,
                1024,
                1024,
                256,
                0,
                false,
                Some(super::DECODE_TILE_EDGE)
            ) + MLX_EVAL_SLACK_BYTES,
            "1024² decodes bounded by default"
        );
        assert_eq!(
            request_transient_budget_bytes(Tier::Bf16, 512, 512, 256, 0, false, None),
            activation_bytes(Tier::Bf16, 512, 512, 256, 0, false, None) + MLX_EVAL_SLACK_BYTES,
            "512² is the single pass"
        );
        let forced =
            request_transient_budget_bytes(Tier::Bf16, 1024, 1024, 256, 0, false, Some(256));
        assert_eq!(
            forced,
            activation_bytes(Tier::Bf16, 1024, 1024, 256, 0, false, Some(256))
                + MLX_EVAL_SLACK_BYTES
        );
        assert!(forced < untiled);
        // Ten fitted references raise the denoise term, never the decode term.
        assert!(
            request_transient_budget_bytes(Tier::Bf16, 2048, 2048, 256, 10, false, None) > bounded,
            "references are joint tokens and price into the budget"
        );
    }

    /// A `Resident` selection through the registered scope leaves the request with no memory
    /// block, so the provider's own threshold decides: bounded at the default preset, untiled at
    /// a small size. A `BoundedDecode` selection forces the tile it admitted at any size.
    ///
    /// *Mutation that reds this:* `ResidentRequestMemory::ExplicitResident` together with a
    /// `decode_tiling` that treats `tile_vae_decode: false` as "untiled".
    #[test]
    fn a_resident_selection_defers_to_the_default_decode_policy() {
        use gen_core::{GenerationRequest, MemoryRunOutcome};

        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let scoped = |strategy: MemoryStrategy, edge: u32, tile: Option<u32>| {
            let mut context = mlx_gen::gen_core::standard_memory_behavior_context(
                &contract,
                strategy,
                mlx_gen::request_scope::loaded_tier(&spec),
                MemoryBehaviorRoute {
                    mode: MemoryMode::TextToImage,
                    reference_count: 0,
                    use_pid: false,
                    has_phases: true,
                    overlay: None,
                },
            )
            .unwrap();
            context.geometry.width = edge;
            context.geometry.height = edge;
            context.geometry.batch = 1;
            context.selection.parameters.decode_tile_edge = tile;
            context.selection.parameters.decode_overlap = tile.map(|_| DECODE_OVERLAP);
            let mut request = GenerationRequest {
                prompt: "a red fox".into(),
                width: edge,
                height: edge,
                ..Default::default()
            };
            match registered_prepare_execution(&spec, &contract, &context).unwrap() {
                Some(mut handle) => {
                    handle.apply_to_request(&mut request).unwrap();
                    handle.finish(MemoryRunOutcome::Complete).unwrap();
                }
                None => assert_eq!(strategy, MemoryStrategy::Resident),
            }
            (request.memory, crate::pipeline::decode_tiling(&request))
        };

        let (memory, tiling) = scoped(MemoryStrategy::Resident, 2048, None);
        assert_eq!(
            memory, None,
            "a resident selection preserves the load defaults"
        );
        let spatial = tiling
            .expect("the default preset decodes bounded")
            .spatial
            .unwrap();
        assert_eq!((spatial.tile_px, spatial.overlap_px), (512, 64));

        let (memory, tiling) = scoped(MemoryStrategy::Resident, 512, None);
        assert_eq!(memory, None);
        assert!(
            tiling.is_none(),
            "below the threshold the decode is untiled"
        );

        let (memory, tiling) = scoped(MemoryStrategy::BoundedDecode, 512, Some(256));
        assert!(memory.unwrap().tile_vae_decode);
        let spatial = tiling
            .expect("a bounded selection forces tiling")
            .spatial
            .unwrap();
        assert_eq!((spatial.tile_px, spatial.overlap_px), (256, 64));
    }

    /// The allocator bounds install `resident + budget` / `budget`, never above a limit a harness
    /// already lowered, and restore the previous limits on drop, so a request never leaks its
    /// bounds into the next one.
    ///
    /// *Mutation that reds this:* installing the request's limits unconditionally (the first
    /// revision), which raised a harness's `MLX_GEN_MEMORY_CAP_GIB` cap for the request.
    #[test]
    fn allocator_bounds_are_installed_for_the_request_and_restored_after_it() {
        // Host-independent: the CI Mac's default limit (0.95 x memsize, ~7 GB on an 8 GB
        // runner) is below the 31 GiB this request asks for, so everything is asserted against
        // the limits read back before `enter`, never against an absolute number.
        let (memory_before, cache_before) = AllocatorBounds::current();
        let active = mlx_rs::memory::get_active_memory();
        {
            let _bounds = AllocatorBounds::enter(28 << 30, 3 << 30);
            let (memory, cache) = AllocatorBounds::current();
            assert_eq!(cache, cache_before.min(3 << 30));
            // `resident` is the larger of the argument and what was active at entry.
            let requested_min = (28 << 30) + (3 << 30);
            let requested_max = requested_min + active;
            assert!(
                memory >= memory_before.min(requested_min) && memory <= memory_before.min(requested_max),
                "installed {memory} outside min({memory_before}, {requested_min}..={requested_max})"
            );
        }
        assert_eq!(AllocatorBounds::current(), (memory_before, cache_before));

        // A harness that lowered either limit keeps it: the request only ever tightens.
        mlx_rs::memory::set_memory_limit(20 << 30);
        mlx_rs::memory::set_cache_limit(1 << 30);
        {
            let _bounds = AllocatorBounds::enter(28 << 30, 3 << 30);
            assert_eq!(AllocatorBounds::current(), (20 << 30, 1 << 30));
        }
        assert_eq!(AllocatorBounds::current(), (20 << 30, 1 << 30));
        mlx_rs::memory::set_memory_limit(memory_before);
        mlx_rs::memory::set_cache_limit(cache_before);
        assert_eq!(AllocatorBounds::current(), (memory_before, cache_before));
    }

    /// The consumer-floor number: with every area above 512² decoding bounded, the default-path
    /// activation is monotonic in area and the largest-**area** preset (2400×1792 — not the 2048²
    /// default, not the 2752-wide one) binds, through the decode head's attention (6.31 GiB) plus
    /// the canvas. The accessor equals that preset's default peak, is at least every preset's,
    /// and is above the whole single-pass region; the off-preset 2752² admissible square is
    /// stated separately.
    ///
    /// *Mutation that reds this:* building the accessor from the 2048² default preset, or from
    /// the untiled decode.
    #[test]
    fn the_default_path_peak_maximum_binds_at_the_largest_area_preset() {
        // 2400×1792 and its 3:4 twin tie by construction (same area, same token count).
        let binding = default_path_peak_max_preset(Tier::Bf16);
        assert_eq!(binding.width * binding.height, 2400 * 1792);
        let activation = default_activation_bytes_at(Tier::Bf16, 2400, 1792) as f64 / GIB;
        assert!((activation - 6.37).abs() < 0.01, "{activation}");
        assert!((vae_head_attention_bytes(2400, 1792) as f64 / GIB - 6.31).abs() < 0.01);
        for (tier, expected) in [(Tier::Bf16, 34.99), (Tier::Q8, 22.71), (Tier::Q4, 16.15)] {
            let binding = default_path_peak_max_preset(tier);
            assert_eq!(binding.width * binding.height, 2400 * 1792, "{tier:?}");
            let max = default_path_peak_max_bytes(tier);
            assert!(
                (max as f64 / GIB - expected).abs() < 0.01,
                "{tier:?}: {:.3} GiB != {expected}",
                max as f64 / GIB
            );
            for row in table().into_iter().filter(|r| r.tier == tier) {
                assert!(
                    max >= row.default_peak_bytes(),
                    "{tier:?} {}: floor source below a preset's default peak",
                    row.preset.ratio
                );
                assert!(
                    row.preset.width * row.preset.height < 2400 * 1792
                        || max == row.default_peak_bytes()
                );
            }
            // The single-pass region tops out at 512²: 3.52 GiB, below the presets' 6.37.
            assert!(
                max > resident_weights(tier).resident_total()
                    + default_activation_bytes_at(tier, 512, 512)
            );
        }
        // The floors a consumer derives with its `ceil(peak GiB x 1.25)` rule.
        let floors: Vec<u64> = [Tier::Bf16, Tier::Q8, Tier::Q4]
            .into_iter()
            .map(|tier| (default_path_peak_max_bytes(tier) as f64 / GIB * 1.25).ceil() as u64)
            .collect();
        assert_eq!(floors, [44, 29, 21]);
        // The admissible 2752² square is off every preset and 13 GiB above: a stated number.
        let square = admissible_square_peak_bytes(Tier::Bf16) as f64 / GIB;
        assert!((square - 48.28).abs() < 0.01, "{square}");
        assert!((vae_head_attention_bytes(2752, 2752) as f64 / GIB - 19.56).abs() < 0.01);
    }

    /// The reference route's encode term: 25 pipelined maps of the encoder's 96-channel
    /// full-resolution stage at the fitted 1024² grid, 9.38 GiB — above the presets' bounded
    /// decode, so it is the request peak of a few-reference request at a preset (the denoise
    /// overtakes it near ten), and below the 1024² untiled decode, so it never moves the floor.
    ///
    /// *Mutation that reds this:* dropping the encode term from `activation_bytes`, or pricing it
    /// at the decoder's 144 channels.
    #[test]
    fn a_reference_request_is_priced_at_the_pipelined_encode_of_the_fitted_grid() {
        let encode = vae_encode_activation_bytes(1024, 1024) as f64 / GIB;
        assert!((encode - 9.375).abs() < 0.001, "{encode}");
        let plain = activation_bytes(
            Tier::Bf16,
            2048,
            2048,
            256,
            0,
            false,
            Some(DECODE_TILE_EDGE),
        );
        let one = activation_bytes(
            Tier::Bf16,
            2048,
            2048,
            256,
            1,
            false,
            Some(DECODE_TILE_EDGE),
        );
        let ten = activation_bytes(
            Tier::Bf16,
            2048,
            2048,
            256,
            10,
            false,
            Some(DECODE_TILE_EDGE),
        );
        assert!((plain as f64 / GIB - 6.06).abs() < 0.01);
        assert_eq!(
            one,
            256 * DIT_INNER * BF16_WIDTH + vae_encode_activation_bytes(1024, 1024),
            "one reference: the encode binds"
        );
        // The encode term itself does not grow with the count — the pipeline depth bounds it —
        // but ten fitted references make the joint sequence 57.6k tokens, where the denoise
        // (10.58 GiB) overtakes the encode.
        assert_eq!(
            ten,
            256 * DIT_INNER * BF16_WIDTH
                + dit_activation_bytes(Tier::Bf16, joint_tokens(2048, 2048, 256, 10)),
            "ten references: the denoise binds"
        );
        assert!(ten > one);
        assert!(
            activation_bytes(Tier::Bf16, 1024, 1024, 256, 10, false, None)
                == 256 * DIT_INNER * BF16_WIDTH + vae_decode_activation_bytes(1024, 1024),
            "a forced single pass at 1024² still binds over ten references"
        );
        assert!(
            request_transient_budget_bytes(Tier::Bf16, 2048, 2048, 256, 1, false, None) > plain
        );
    }

    #[test]
    fn the_contract_declares_all_five_rungs_with_deferred_block_streaming() {
        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let eager = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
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
        assert_eq!(
            eager.calibration.as_ref().unwrap().fingerprint,
            MEMORY_CALIBRATION_FINGERPRINT
        );
        gen_core_testkit::assert_memory_contract_facts_conform(&eager);
        assert!(weights_free_memory_strategy_contract("qwen_image", &spec).is_err());

        for id in [MODEL_ID, TURBO_MODEL_ID] {
            let deferred_spec = spec
                .clone()
                .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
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
                vec![gen_core::TransformerComponent::Dit]
            );
            assert!(deferred.lifecycle.transformer_window_materialization);
            assert!(deferred
                .formula
                .uses(MemoryFormulaVariable::TransformerWindowSize));
            gen_core_testkit::assert_memory_contract_facts_conform(&deferred);
        }
    }

    #[test]
    fn bounded_attention_and_transformer_residency_safety_and_execution_handles_conform() {
        for id in [MODEL_ID, TURBO_MODEL_ID] {
            let deferred_spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()))
                .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
            let contract = weights_free_memory_strategy_contract(id, &deferred_spec).unwrap();
            for strategy in [
                MemoryStrategy::BoundedAttention,
                MemoryStrategy::BoundedTransformerResidency,
            ] {
                let mut context = gen_core::standard_memory_behavior_context(
                    &contract,
                    strategy,
                    gen_core::MemoryNumericTier {
                        precision: mlx_gen::Precision::Bf16,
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
                context.selection.parameters.decode_tile_edge =
                    Some(crate::pipeline::DECODE_TILE_EDGE);
                context.selection.parameters.decode_overlap = Some(DECODE_OVERLAP);
                context.selection.parameters.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
                if strategy == MemoryStrategy::BoundedTransformerResidency {
                    context.selection.parameters.transformer_window_size =
                        Some(TRANSFORMER_WINDOW_SIZE);
                    context.selection.parameters.transformer_window_component =
                        Some(gen_core::TransformerComponent::Dit);
                }
                assert_eq!(
                    safety_check(&deferred_spec, &contract, &context),
                    MemorySafetyDecision::Accept,
                    "{id} {strategy:?} must accept published parameters"
                );
                let mut handle = prepare_execution_with_cleanup(
                    id,
                    &deferred_spec,
                    &contract,
                    &context,
                    mlx_gen::request_scope::MlxScopeCleanup::None,
                )
                .unwrap()
                .expect("opens execution handle");
                let mut request = mlx_gen::GenerationRequest {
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
                        resolve_window_size(&request, &contract, derived::DIT_BLOCKS as usize)
                            .unwrap(),
                        Some(TRANSFORMER_WINDOW_SIZE as usize)
                    );
                }
                handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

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

    /// No tier promotes any component, so no tier's receipt carries a floor.
    ///
    /// *Mutation that reds this:* returning a non-empty `component_precision_floors` from
    /// `loaded_tier` for any selection.
    #[test]
    fn no_tier_records_a_component_precision_floor() {
        let dir = WeightsSource::Dir("/qwen-image-2-1".into());
        for quant in [None, Some(Quant::Q8), Some(Quant::Q4)] {
            let mut spec = LoadSpec::new(dir.clone());
            if let Some(quant) = quant {
                spec = spec.with_quant(quant);
            }
            assert!(
                mlx_gen::request_scope::loaded_tier(&spec)
                    .component_precision_floors
                    .is_empty(),
                "{quant:?}: a whole-pipeline tier promotes nothing"
            );
        }
    }

    /// References are **priced**, not refused: sc-24110 advertises them on this route, so a memory
    /// refusal would make every reference render impossible. The count the joint layout cannot
    /// express is still refused, and PiD and a crossed tier still are.
    ///
    /// *Mutation that reds this:* restoring the `reference_count != 0` refusal in `safety_check`.
    #[test]
    fn references_are_priced_and_only_pid_tier_and_over_count_are_refused() {
        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(
            safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Accept
        );

        for count in [1_u32, MAX_REFERENCE_IMAGES as u32] {
            let mut referenced = fixture.context.clone();
            referenced.geometry.reference_count = count;
            referenced.has_reference = true;
            assert_eq!(
                safety_check(&spec, &contract, &referenced),
                MemorySafetyDecision::Accept,
                "{count} references must be admitted at the derived peak, not refused"
            );
        }
        let mut too_many = fixture.context.clone();
        too_many.geometry.reference_count = MAX_REFERENCE_IMAGES as u32 + 1;
        too_many.has_reference = true;
        let over = safety_check(&spec, &contract, &too_many);
        assert!(
            matches!(over, MemorySafetyDecision::Reject { .. }),
            "{over:?}"
        );

        let mut pid = fixture.context.clone();
        pid.use_pid = true;
        assert!(matches!(
            safety_check(&spec, &contract, &pid),
            MemorySafetyDecision::Reject { .. }
        ));

        // A Q4 admission against a bf16-loaded generator must not pass.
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
            .expect("this provider publishes a prepared execution handle");
        let mut executing = transparent.clone();
        handle.apply_to_request(&mut executing).expect(
            "the admitted transparent-reference request must pass the execution's geometry gate",
        );
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        // 3. ...and it is priced with exactly one fitted reference block.
        let bare = joint_tokens(2048, 2048, 0, 0);
        let one = joint_tokens(2048, 2048, 0, transparent.memory_reference_count());
        assert_eq!(
            one - bare,
            REFERENCE_FIT_TOKENS,
            "a transparent reference costs one fitted block, like every other reference"
        );
    }

    #[test]
    fn bounded_decode_publishes_a_domain_and_refuses_everything_outside_it() {
        assert!(DECODE_TILE_EDGES.contains(&DECODE_TILE_EDGE));
        for edge in DECODE_TILE_EDGES {
            assert!(validate_decode(MODEL_ID, Some(*edge), Some(DECODE_OVERLAP)).is_ok());
        }
        assert!(validate_decode(MODEL_ID, Some(1024), Some(DECODE_OVERLAP)).is_err());
        assert!(validate_decode(MODEL_ID, Some(DECODE_TILE_EDGE), Some(96)).is_err());
        assert!(validate_decode(MODEL_ID, None, Some(DECODE_OVERLAP)).is_err());
        assert!(validate_decode(MODEL_ID, Some(DECODE_TILE_EDGE), None).is_err());
    }

    /// This route publishes no activation anchor. The registration carrier is measurement-only by
    /// contract, and everything in [`derived`] is an estimate.
    #[test]
    fn no_activation_anchor_is_registered_for_a_derived_model() {
        let registry = crate::provider_registry().unwrap();
        assert_eq!(
            registry.activation_memory_bytes_1024(MODEL_ID).unwrap(),
            None,
            "a derived estimate must not be filed as a measured anchor"
        );
        assert!(PROVENANCE.contains("NOT measured"));
    }

    // ── The distilled Turbo checkpoint (sc-25906) ───────────────────────────────────────────────

    /// The Turbo id carries its own calibration identity, on the constant and on the contract.
    ///
    /// *Mutations that red this:* giving `TURBO_MEMORY_CALIBRATION_FINGERPRINT` the base value;
    /// wiring the base constant into the Turbo contract.
    #[test]
    fn the_turbo_id_has_its_own_calibration_identity() {
        assert_ne!(
            TURBO_MEMORY_CALIBRATION_FINGERPRINT,
            MEMORY_CALIBRATION_FINGERPRINT
        );
        assert_eq!(
            TURBO_MEMORY_CALIBRATION_FINGERPRINT,
            "qwen-image-2-1-turbo-mlx-derived-2026-10-13-v1"
        );
        // The base identity did not move.
        assert_eq!(
            MEMORY_CALIBRATION_FINGERPRINT,
            "qwen-image-2-1-mlx-derived-2026-09-22-v1"
        );
        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let fingerprint = |id: &str| {
            weights_free_memory_strategy_contract(id, &spec)
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint
        };
        assert_eq!(fingerprint(MODEL_ID), MEMORY_CALIBRATION_FINGERPRINT);
        assert_eq!(
            fingerprint(TURBO_MODEL_ID),
            TURBO_MEMORY_CALIBRATION_FINGERPRINT
        );
    }

    /// The Turbo resident table differs from the base one in exactly the autoencoder — bf16 where
    /// the base ships f32 — and no base number moves. Every figure is derived from the parameter
    /// counts; the released file sizes are held against them as file facts.
    ///
    /// *Mutation that reds this:* `vae_bytes(Variant::Turbo)` returning the base `VAE_BYTES`.
    #[test]
    fn the_turbo_resident_table_prices_a_bf16_autoencoder() {
        use crate::model::Variant;

        assert_eq!(VAE_PARAMS * F32_WIDTH, VAE_BYTES, "the f32 file divides");
        assert_eq!(VAE_PARAMS, 337_740_404);
        assert_eq!(TURBO_VAE_BYTES, 675_480_808);
        // The released files are the derived tensor bytes plus a safetensors header.
        for (file, tensors) in [
            (BASE_VAE_FILE_BYTES, VAE_BYTES),
            (TURBO_VAE_FILE_BYTES, TURBO_VAE_BYTES),
        ] {
            assert!(file > tensors && file - tensors < 64 * 1024, "{file}");
        }

        for tier in Tier::ALL {
            let base = resident_weights(tier);
            assert_eq!(resident_weights_for(Variant::Base, tier), base);
            let turbo = resident_weights_for(Variant::Turbo, tier);
            assert_eq!(
                turbo.conditioning, base.conditioning,
                "{tier:?}: same tower"
            );
            assert_eq!(turbo.transformer, base.transformer, "{tier:?}: same DiT");
            assert_eq!(turbo.decoder, VAE_PARAMS * BF16_WIDTH, "{tier:?}");
            assert_eq!(
                turbo.decoder * 2,
                base.decoder,
                "{tier:?}: bf16 is half of f32"
            );
            assert_eq!(
                base.resident_total() - turbo.resident_total(),
                VAE_PARAMS * (F32_WIDTH - BF16_WIDTH),
                "{tier:?}: the only difference is the VAE's element width"
            );
            // The halved VAE flips the staged floor's binding term to the tower.
            assert!(
                turbo.conditioning > turbo.transformer + turbo.decoder,
                "{tier:?}: the tower binds the Turbo staged floor"
            );
            assert_eq!(turbo.sequential_floor(), turbo.conditioning);
        }

        // The published DERIVED Turbo numbers, to 0.01 GiB.
        for (tier, resident, floor) in [
            (Tier::Bf16, 27.98, 14.10),
            (Tier::Q8, 15.70, 8.03),
            (Tier::Q4, 9.15, 4.80),
        ] {
            let w = resident_weights_for(Variant::Turbo, tier);
            assert!(
                (w.resident_total() as f64 / GIB - resident).abs() < 0.01,
                "{tier:?} resident {:.3} GiB != {resident}",
                w.resident_total() as f64 / GIB
            );
            assert!(
                (w.sequential_floor() as f64 / GIB - floor).abs() < 0.01,
                "{tier:?} sequential floor {:.3} GiB != {floor}",
                w.sequential_floor() as f64 / GIB
            );
        }
        assert_eq!(
            resident_weights_for(Variant::Turbo, Tier::Bf16).resident_total(),
            30_042_541_288
        );
    }

    /// **The Turbo checkpoint's only derived difference from the base one is the autoencoder's
    /// resident bytes.** Every activation column of its table is the base table's, and its peak
    /// totals are the base totals less exactly `VAE_BYTES − TURBO_VAE_BYTES` — no decode or
    /// denoise term is priced lower on the unmeasured assumption that a bf16 stream is cheaper.
    ///
    /// *Mutations that red this:* any variant-dependent activation term (e.g. `table_for`
    /// halving the Turbo `tiled_activation_bytes`); `default_path_peak_max_bytes_for` ignoring
    /// the variant's resident set.
    #[test]
    fn the_turbo_activation_and_transient_terms_are_the_base_checkpoints() {
        use crate::model::Variant;

        let vae_saving = VAE_BYTES - TURBO_VAE_BYTES;
        assert_eq!(vae_saving, VAE_PARAMS * (F32_WIDTH - BF16_WIDTH));

        assert_eq!(table_for(Variant::Base), table());
        let turbo_table = table_for(Variant::Turbo);
        assert_eq!(turbo_table.len(), table().len());
        for (turbo, base) in turbo_table.iter().zip(table()) {
            assert_eq!((turbo.tier, turbo.preset), (base.tier, base.preset));
            // Every activation column, and the decode policy, unchanged.
            assert_eq!(turbo.activation_bytes, base.activation_bytes);
            assert_eq!(turbo.tiled_activation_bytes, base.tiled_activation_bytes);
            assert_eq!(turbo.default_decode_bounded, base.default_decode_bounded);
            assert_eq!(
                turbo.default_activation_bytes(),
                base.default_activation_bytes()
            );
            // The resident columns follow the variant's weights.
            let weights = resident_weights_for(Variant::Turbo, turbo.tier);
            assert_eq!(turbo.resident_weight_bytes, weights.resident_total());
            assert_eq!(
                turbo.sequential_weight_floor_bytes,
                weights.sequential_floor()
            );
            // So every peak built on the resident set differs by the VAE saving and nothing else.
            assert_eq!(
                base.default_peak_bytes() - turbo.default_peak_bytes(),
                vae_saving
            );
            assert_eq!(
                base.resident_peak_bytes() - turbo.resident_peak_bytes(),
                vae_saving
            );
        }

        for (tier, gib) in [(Tier::Bf16, 34.35), (Tier::Q8, 22.08), (Tier::Q4, 15.53)] {
            let peak = default_path_peak_max_bytes_for(Variant::Turbo, tier);
            assert_eq!(
                peak,
                default_path_peak_max_bytes(tier) - vae_saving,
                "{tier:?}"
            );
            assert_eq!(
                default_path_peak_max_bytes_for(Variant::Base, tier),
                default_path_peak_max_bytes(tier)
            );
            assert!(
                (peak as f64 / GIB - gib).abs() < 0.01,
                "{tier:?} Turbo default-path peak {:.3} GiB != {gib}",
                peak as f64 / GIB
            );
            assert_eq!(
                admissible_square_peak_bytes_for(Variant::Turbo, tier),
                admissible_square_peak_bytes(tier) - vae_saving,
                "{tier:?}"
            );
            assert_eq!(
                admissible_square_peak_bytes_for(Variant::Base, tier),
                admissible_square_peak_bytes(tier)
            );
        }
    }

    /// The derived tier-tree sizes: the bf16 row is the release itself, a packed row is the
    /// release's file sizes with each packed `Linear`'s bf16 bytes replaced by its packed triple,
    /// and the VAE file is carried through unchanged at every tier.
    #[test]
    fn tier_tree_sizes_are_derived_from_the_release_file_sizes() {
        use crate::model::Variant;

        // The release files against the parameter counts: the gap is safetensors headers (the
        // DiT's two shards), or the unloaded `lm_head` + `model.visual.*` (the tower).
        assert_eq!(
            TRANSFORMER_FILE_BYTES - resident_weights(Tier::Bf16).transformer,
            34_936
        );
        // One file or four shards, the same tensors: the two releases differ by header bytes only.
        assert_eq!(
            TURBO_TEXT_ENCODER_FILE_BYTES - BASE_TEXT_ENCODER_FILE_BYTES,
            1_096
        );
        assert!(BASE_TEXT_ENCODER_FILE_BYTES > resident_weights(Tier::Bf16).conditioning);

        for variant in [Variant::Base, Variant::Turbo] {
            let bf16 = tier_tree_bytes(variant, Tier::Bf16);
            assert_eq!(bf16.transformer, TRANSFORMER_FILE_BYTES);
            let mut previous = bf16;
            for tier in [Tier::Q8, Tier::Q4] {
                let bits = tier.transformer_bits().unwrap() as u32;
                let tree = tier_tree_bytes(variant, tier);
                assert_eq!(
                    tree.transformer,
                    resident_weights_for(variant, tier).transformer + 34_936,
                    "{variant:?} {tier:?}: the packed DiT plus the release's header bytes"
                );
                assert_eq!(
                    bf16.text_encoder - tree.text_encoder,
                    LM_LINEAR_PARAMS * BF16_WIDTH - packed_bytes(LM_LINEAR_PARAMS, bits),
                    "{variant:?} {tier:?}: only the decoder projections shrink"
                );
                assert_eq!(
                    tree.vae, bf16.vae,
                    "{variant:?} {tier:?}: the VAE is copied"
                );
                assert!(tree.weight_bytes() < previous.weight_bytes());
                previous = tree;
            }
        }
        assert_eq!(
            tier_tree_bytes(Variant::Base, Tier::Bf16).vae,
            BASE_VAE_FILE_BYTES
        );

        // The Turbo trees, exactly — DERIVED from the release's file sizes, not read off a
        // converted tier.
        assert_eq!(
            tier_tree_bytes(Variant::Turbo, Tier::Bf16),
            TierTree {
                transformer: 14_230_284_408,
                text_encoder: 17_534_340_584,
                vae: 675_508_656,
            }
        );
        assert_eq!(
            tier_tree_bytes(Variant::Turbo, Tier::Q8),
            TierTree {
                transformer: 7_559_866_488,
                text_encoder: 11_022_683_624,
                vae: 675_508_656,
            }
        );
        assert_eq!(
            tier_tree_bytes(Variant::Turbo, Tier::Q4),
            TierTree {
                transformer: 4_002_310_264,
                text_encoder: 7_549_799_912,
                vae: 675_508_656,
            }
        );
    }

    /// The Turbo id registers no measured anchor either: its whole model is derived.
    #[test]
    fn no_activation_anchor_is_registered_for_the_turbo_id() {
        let registry = crate::provider_registry().unwrap();
        assert_eq!(
            registry
                .activation_memory_bytes_1024(TURBO_MODEL_ID)
                .unwrap(),
            None,
            "a derived estimate must not be filed as a measured anchor"
        );
    }

    // ── sc-25905: the prefix KV cache, priced per request ───────────────────────────────────────

    /// Bytes per cached element on each tier, stated here rather than read from the function
    /// under test: the released DiT is bf16 dense, and a packed DiT computes in f32.
    const TIER_WIDTHS: [(Tier, u64); 3] = [(Tier::Bf16, 2), (Tier::Q8, 4), (Tier::Q4, 4)];

    /// One prompt branch's **priced** cache bytes, derived here from the tensors the cache
    /// stores: K and V (2) for every block of the production DiT, each
    /// `[1, prefix_tokens, heads, head_dim]`, over the priced prefix — 1024 text rows plus 4920
    /// tokens per reference.
    fn derived_branch_kv_bytes(reference_count: u32, element_width: u64) -> u64 {
        let cfg = crate::config::TransformerConfig::production();
        let inner = (cfg.num_attention_heads * cfg.attention_head_dim) as u64;
        let prefix_tokens = 1024 + reference_count as u64 * 4920;
        2 * cfg.num_layers as u64 * prefix_tokens * inner * element_width
    }

    /// One prompt branch's target RoPE rows: `cos` and `sin` (2), `[target_tokens, head_dim / 2]`
    /// each, f32 (4 bytes).
    fn derived_branch_rope_bytes(width: u32, height: u32) -> u64 {
        let cfg = crate::config::TransformerConfig::production();
        let target_tokens = (width as u64 / 16) * (height as u64 / 16);
        2 * target_tokens * (cfg.attention_head_dim as u64 / 2) * 4
    }

    /// One request's cache-shed budget, derived here from the shapes and widths — not by calling
    /// the function under test — at `dit_width` bytes per DiT hidden element: the retained
    /// conditioning (256 rows × 4096, bf16 as the model prices it, per branch) plus the largest
    /// of the denoise (24 live `[S, 4096]` tensors at `dit_width` plus the f32 RoPE rows, over
    /// 256 text + target + 4096 per reference), the bounded 512/64 decode (six `[t, t]` f32
    /// head matrices or 25 f32 144-channel 512² tile maps, plus the RGBA f32 canvas) and, with a
    /// reference, the encode (25 f32 96-channel 1024² maps); plus the 1 GiB slack. For geometries
    /// above 512² (the default decode is bounded there).
    fn derived_shed_budget(
        width: u32,
        height: u32,
        refs: u32,
        negative: bool,
        dit_width: u64,
    ) -> u64 {
        let (w, h) = (width as u64, height as u64);
        let target = (w / 16) * (h / 16);
        let tokens = 256 + target + refs as u64 * 64 * 64;
        let denoise = tokens * 4096 * (13 + 10 + 1) * dit_width + tokens * 2 * 64 * 4;
        let head = 6 * target * target * 4;
        let tile = 25 * 144 * 512 * 512 * 4;
        let decode = head.max(tile) + 4 * w * h * 4;
        let encode = if refs > 0 {
            25 * 96 * 1024 * 1024 * 4
        } else {
            0
        };
        let branches = if negative { 2 } else { 1 };
        branches * 256 * 4096 * 2 + denoise.max(decode).max(encode) + (1 << 30)
    }

    /// The story's first acceptance criterion, on every tier: with the cache on, a `k`-reference
    /// request's budget exceeds its cache-shed budget by exactly the derived cache bytes for its
    /// priced prefix (the K/V at the tier's compute width, plus the target RoPE rows the cache
    /// keeps), and by twice that when a negative branch runs; with the cache shed it is the
    /// pre-cache number, to the byte, on the bf16 tier — and on q8 / q4 the same derivation with
    /// the denoise at f32 (sc-25909), derived here from the shapes ([`derived_shed_budget`]).
    ///
    /// The geometries are chosen so a wrong token count cannot hide: at 2048² and 2400×1792 the
    /// target's own token count is neither bound.
    ///
    /// *Mutations that red this:* dropping the cache term from the cached budget; not doubling it
    /// under a negative branch; pricing the prefix at the target's tokens, or a reference at the
    /// target's token count or at the square 4096 instead of the 4920 bound; pricing the text at
    /// the table's 256 rows; pricing a packed tier at bf16; adding the cache to
    /// `request_transient_budget_bytes` (the shed column moves off its pinned value); pricing a
    /// packed tier's denoise at bf16 (the q8 / q4 shed budget at ten references falls back to
    /// the bf16 one).
    #[test]
    fn a_cached_request_is_budgeted_at_the_shed_budget_plus_its_derived_cache_bytes() {
        // (width, height, references, negative branch, the bf16 cache-shed budget before sc-25905
        // — unchanged by sc-25909, which moved only the packed tiers).
        const SHED: [(u32, u32, u32, bool, u64); 16] = [
            (2048, 2048, 0, false, 7_585_398_784),
            (2048, 2048, 0, true, 7_587_495_936),
            (2048, 2048, 1, false, 11_142_168_576),
            (2048, 2048, 1, true, 11_144_265_728),
            (2048, 2048, 2, false, 11_142_168_576),
            (2048, 2048, 2, true, 11_144_265_728),
            (2048, 2048, 10, false, 12_429_950_976),
            (2048, 2048, 10, true, 12_432_048_128),
            (2400, 1792, 0, false, 7_918_411_776),
            (2400, 1792, 0, true, 7_920_508_928),
            (2400, 1792, 1, false, 11_142_168_576),
            (2400, 1792, 1, true, 11_144_265_728),
            (2400, 1792, 2, false, 11_142_168_576),
            (2400, 1792, 2, true, 11_144_265_728),
            (2400, 1792, 10, false, 12_511_952_896),
            (2400, 1792, 10, true, 12_514_050_048),
        ];
        let cfg = crate::config::TransformerConfig::production();
        for (tier, element_width) in TIER_WIDTHS {
            assert_eq!(dit_compute_width(tier), element_width, "{tier:?}");
            for (width, height, references, negative, bf16_shed_before) in SHED {
                let tag =
                    format!("{tier:?} {width}x{height} refs={references} negative={negative}");
                // The derivation below reproduces the pinned bf16 figure exactly, so it is the
                // same model; on a packed tier it is that model at the f32 width.
                assert_eq!(
                    derived_shed_budget(width, height, references, negative, 2),
                    bf16_shed_before,
                    "{tag}: the in-test derivation is the pinned bf16 figure"
                );
                let shed_before =
                    derived_shed_budget(width, height, references, negative, element_width);
                let budget = |kv_cache| {
                    request_transient_budget_bytes_for(
                        kv_cache,
                        tier,
                        width,
                        height,
                        TABLE_CONDITIONING_TOKENS,
                        references,
                        negative,
                        None,
                    )
                };
                let shed = budget(PrefixKvCacheMode::Prefill);
                assert_eq!(shed, shed_before, "{tag}: the cache-shed budget");
                assert_eq!(
                    shed,
                    request_transient_budget_bytes(
                        tier,
                        width,
                        height,
                        TABLE_CONDITIONING_TOKENS,
                        references,
                        negative,
                        None
                    ),
                    "{tag}: prefill is the pre-cache budget function"
                );

                let branches = if negative { 2 } else { 1 };
                let kv = derived_branch_kv_bytes(references, element_width);
                let rope = derived_branch_rope_bytes(width, height);
                assert_eq!(
                    budget(PrefixKvCacheMode::Cached) - shed,
                    branches * (kv + rope),
                    "{tag}: the cached budget is the shed budget plus the derived cache bytes"
                );
                assert_eq!(
                    prefix_kv_cache_bytes(tier, references, negative),
                    branches * kv,
                    "{tag}: the priced K/V figure"
                );
                assert_eq!(
                    prefix_kv_cache_demand_bytes(tier, width, height, references, negative),
                    branches * (kv + rope),
                    "{tag}"
                );
                // The figure the generator holds a cached render to is this same number on the
                // released checkpoints' shape.
                let priced_prefixes = vec![1024 + references as u64 * 4920; branches as usize];
                assert_eq!(
                    prefix_kv_cache_model_bytes(
                        cfg.num_layers as u64,
                        (cfg.num_attention_heads * cfg.attention_head_dim) as u64,
                        cfg.attention_head_dim as u64,
                        element_width,
                        &priced_prefixes,
                        (width as u64 / 16) * (height as u64 / 16),
                    ),
                    prefix_kv_cache_demand_bytes(tier, width, height, references, negative),
                    "{tag}: the generator's priced figure is the consumer's"
                );
            }
        }

        // The figures the docs quote. bf16: 0.5 MiB per prefix token, so 0.5 GiB for the 1024-row
        // text bound, 2.40 GiB more per reference, 24.5 GiB at ten. q8 / q4: twice that.
        const MIB: u64 = 1 << 20;
        assert_eq!(prefix_kv_cache_bytes(Tier::Bf16, 0, false), 512 * MIB);
        assert_eq!(
            prefix_kv_cache_bytes(Tier::Bf16, 1, false),
            (512 + 2460) * MIB
        );
        assert_eq!(
            prefix_kv_cache_bytes(Tier::Bf16, 10, false),
            (512 + 24_600) * MIB
        );
        assert_eq!(
            prefix_kv_cache_bytes(Tier::Bf16, 10, true),
            2 * (512 + 24_600) * MIB
        );
        for packed in [Tier::Q8, Tier::Q4] {
            assert_eq!(prefix_kv_cache_bytes(packed, 0, false), 1024 * MIB);
            assert_eq!(
                prefix_kv_cache_bytes(packed, 10, false),
                2 * (512 + 24_600) * MIB
            );
        }
        // A forced decode tile changes the shed budget and leaves the surcharge alone.
        assert_eq!(
            request_transient_budget_bytes_for(
                PrefixKvCacheMode::Cached,
                Tier::Bf16,
                1024,
                1024,
                256,
                2,
                false,
                Some(256)
            ) - request_transient_budget_bytes(Tier::Bf16, 1024, 1024, 256, 2, false, Some(256)),
            derived_branch_kv_bytes(2, 2) + derived_branch_rope_bytes(1024, 1024)
        );
        // The shed model's prefix is the joint sequence less the target — one token accounting.
        assert_eq!(
            prefix_tokens(256, 10) + image_tokens(2400, 1792),
            joint_tokens(2400, 1792, 256, 10)
        );
        assert_eq!(DIT_BLOCKS as usize, cfg.num_layers);
        // The bounds are bounds: never below what the shed model assumes.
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
        let processor = mlx_llm::image::Qwen35ImageProcessor::default();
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
        // The witness the constant's doc names, and the square and 16:9 fits for scale.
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
    /// within bound, one token past it on either branch it is not, and a checkpoint that computes
    /// wider than its tier is priced at is over as soon as its real bytes exceed the priced ones.
    ///
    /// *Mutations that red this:* comparing with `>=` (the at-bound request sheds); checking only
    /// the positive branch; pricing the comparison at the model's own compute width instead of
    /// the tier's (the wide checkpoint is never caught); ignoring the reference bound.
    #[test]
    fn a_cached_request_past_its_priced_prefix_is_an_overflow() {
        use mlx_rs::Dtype;
        let cfg = crate::config::TransformerConfig::production();
        let target = image_tokens(2048, 2048);
        let check = |dtype, tier, prefixes: &[u64], references| {
            prefix_kv_cache_overflow(MODEL_ID, &cfg, dtype, tier, prefixes, references, target)
                .unwrap()
        };
        let per_token = |width: u64| 2 * 32 * 4096 * width;
        let rope = derived_branch_rope_bytes(2048, 2048);

        // Text-to-image: the bound is the 1024 text rows.
        assert_eq!(check(Dtype::Bfloat16, Tier::Bf16, &[1024], 0), None);
        assert_eq!(check(Dtype::Bfloat16, Tier::Bf16, &[12], 0), None);
        assert_eq!(
            check(Dtype::Bfloat16, Tier::Bf16, &[1025], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 1025 * per_token(2) + rope,
                priced_bytes: 1024 * per_token(2) + rope,
            })
        );
        // Two branches: the sum is what is held, so one long branch can be carried by a short one
        // — and is over only when the two together exceed the two priced.
        assert_eq!(check(Dtype::Bfloat16, Tier::Bf16, &[1025, 1023], 0), None);
        assert_eq!(
            check(Dtype::Bfloat16, Tier::Bf16, &[1024, 1025], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 2049 * per_token(2) + 2 * rope,
                priced_bytes: 2048 * per_token(2) + 2 * rope,
            })
        );
        // References: each is priced at 4920 tokens.
        assert_eq!(
            check(Dtype::Bfloat16, Tier::Bf16, &[1024 + 2 * 4920], 2),
            None
        );
        assert!(check(Dtype::Bfloat16, Tier::Bf16, &[1025 + 2 * 4920], 2).is_some());
        assert!(check(Dtype::Bfloat16, Tier::Bf16, &[1024 + 2 * 4920], 1).is_some());
        // A packed tier is priced at f32 and computes in f32: same token boundary.
        assert_eq!(check(Dtype::Float32, Tier::Q4, &[1024], 0), None);
        assert!(check(Dtype::Float32, Tier::Q8, &[1025], 0).is_some());
        // A dense checkpoint stored (so computed) in f32 under the bf16 tier's price: its real
        // cache is twice as wide, so it is over from half the priced prefix.
        assert_eq!(check(Dtype::Float32, Tier::Bf16, &[512], 0), None);
        assert_eq!(
            check(Dtype::Float32, Tier::Bf16, &[513], 0),
            Some(gen_core::PrefixKvCacheOverflow {
                actual_bytes: 513 * per_token(4) + rope,
                priced_bytes: 1024 * per_token(2) + rope,
            })
        );
        // A dtype nothing prices is an error, never a silent zero.
        // …naming the id that asked (E3, sc-25909).
        for id in [MODEL_ID, TURBO_MODEL_ID] {
            let err = prefix_kv_cache_overflow(id, &cfg, Dtype::Int32, Tier::Bf16, &[1], 0, target)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with(&format!("{id}: the prefix KV cache cannot be priced")),
                "{err}"
            );
        }
    }

    /// Floors and the published table are computed with the cache shed, and did not move: every
    /// number a consumer reads as "minimum to run" is pinned to its value before sc-25905, for
    /// both engine ids.
    ///
    /// *Mutation that reds this:* pricing the cache into `activation_bytes` (its `retained`
    /// term), `default_activation_bytes_at` or `table_for` — every row below moves by 128 MiB.
    #[test]
    fn floors_and_the_published_table_are_the_cache_shed_figures_and_did_not_move() {
        use crate::model::Variant;
        // (variant, tier, default-path peak maximum, admissible-square peak) before sc-25905.
        const FLOORS: [(Variant, Tier, u64, u64); 6] = [
            (Variant::Base, Tier::Bf16, 37_562_692_048, 51_846_408_656),
            (Variant::Base, Tier::Q8, 24_380_617_168, 38_664_333_776),
            (Variant::Base, Tier::Q4, 17_350_177_232, 31_633_893_840),
            (Variant::Turbo, Tier::Bf16, 36_887_211_240, 51_170_927_848),
            (Variant::Turbo, Tier::Q8, 23_705_136_360, 37_988_852_968),
            (Variant::Turbo, Tier::Q4, 16_674_696_424, 30_958_413_032),
        ];
        for (variant, tier, floor, admissible) in FLOORS {
            assert_eq!(
                default_path_peak_max_bytes_for(variant, tier),
                floor,
                "{variant:?} {tier:?}: the floor moved"
            );
            assert_eq!(
                admissible_square_peak_bytes_for(variant, tier),
                admissible,
                "{variant:?} {tier:?}"
            );
        }
        assert_eq!(
            default_activation_bytes_at(Tier::Bf16, 2400, 1792),
            6_844_669_952
        );
        // Every table row is its resident set plus the cache-shed activation, for both ids.
        for variant in [Variant::Base, Variant::Turbo] {
            for row in table_for(variant) {
                let (width, height) = (row.preset.width, row.preset.height);
                assert_eq!(
                    row.tiled_activation_bytes + MLX_EVAL_SLACK_BYTES,
                    request_transient_budget_bytes_for(
                        PrefixKvCacheMode::Prefill,
                        row.tier,
                        width,
                        height,
                        TABLE_CONDITIONING_TOKENS,
                        0,
                        false,
                        Some(DECODE_TILE_EDGE),
                    ),
                    "{variant:?} {:?} {width}x{height}",
                    row.tier
                );
                assert!(
                    row.default_peak_bytes() <= default_path_peak_max_bytes_for(variant, row.tier)
                );
            }
        }
        // The calibration identities name the default execution, which is unchanged.
        assert_eq!(
            MEMORY_CALIBRATION_FINGERPRINT,
            "qwen-image-2-1-mlx-derived-2026-09-22-v1"
        );
        assert_eq!(
            TURBO_MEMORY_CALIBRATION_FINGERPRINT,
            "qwen-image-2-1-turbo-mlx-derived-2026-10-13-v1"
        );
    }

    /// sc-25909: the DiT's activation is priced at the width it computes in on each tier — bf16
    /// on the dense tier, **f32 on q8 / q4** ([`dit_compute_width`], observed on a loaded packed
    /// transformer by `tests/kv_admission.rs`). Every bf16 figure is the one published before
    /// this change, to the byte; on the packed tiers only the figures the denoise binds move,
    /// each to the in-test derivation at f32; and the published architecture fact follows.
    ///
    /// *Mutations that red this:* `dit_activation_bytes` back at `BF16_WIDTH` (every packed row
    /// and the q8 / q4 architecture width fall back to the bf16 figures); pricing the bf16 tier
    /// at `dit_compute_width` of a packed tier (the bf16 literals move); a constant
    /// `activation_dtype_width`.
    #[test]
    fn packed_tiers_price_the_denoise_at_f32_and_no_bf16_figure_moved() {
        use crate::model::Variant;
        // (preset, untiled, bounded) — the activation columns before sc-25909, every tier.
        const BEFORE: [((u32, u32), u64, u64); 4] = [
            ((2048, 2048), 60_400_074_752, 6_511_656_960),
            ((2400, 1792), 61_933_617_152, 6_844_669_952),
            ((2528, 1696), 61_741_924_352, 6_802_589_056),
            ((2752, 1536), 60_871_933_952, 6_613_237_760),
        ];
        // The 2048² default preset's f32 denoise plus the retained conditioning, from the
        // shapes: (256 + 128·128) tokens × (24 · 4096 · 4 + 2 · 64 · 4) + 256 · 4096 · 2.
        let packed_2048 = (256 + 128 * 128) * (24 * 4096 * 4 + 2 * 64 * 4) + 256 * 4096 * 2;
        assert_eq!(packed_2048, 6_553_731_072);
        for variant in [Variant::Base, Variant::Turbo] {
            for row in table_for(variant) {
                let (w, h) = (row.preset.width, row.preset.height);
                let (_, untiled, bounded) = BEFORE
                    .into_iter()
                    .find(|(size, _, _)| *size == (w, h) || *size == (h, w))
                    .unwrap();
                let tag = format!("{variant:?} {:?} {w}x{h}", row.tier);
                // The untiled column is the f32 decode's on every tier.
                assert_eq!(row.activation_bytes, untiled, "{tag}");
                let expected = match row.tier {
                    Tier::Bf16 => bounded,
                    // Only at 2048² does the f32 denoise exceed the bounded decode.
                    Tier::Q8 | Tier::Q4 if (w, h) == (2048, 2048) => packed_2048,
                    Tier::Q8 | Tier::Q4 => bounded,
                };
                assert_eq!(row.tiled_activation_bytes, expected, "{tag}");
                assert_eq!(
                    default_activation_bytes_at(row.tier, w, h),
                    expected,
                    "{tag}"
                );
            }
        }
        // The denoise term itself: the hidden part doubles, the f32 RoPE rows do not.
        let tokens = joint_tokens(2048, 2048, 256, 10);
        let rope = tokens * 2 * 64 * 4;
        for packed in [Tier::Q8, Tier::Q4] {
            assert_eq!(
                dit_activation_bytes(packed, tokens) - rope,
                2 * (dit_activation_bytes(Tier::Bf16, tokens) - rope),
                "{packed:?}"
            );
        }
        // The published denoise width, per loaded tier.
        for (quant, width) in [
            (None, 2),
            (Some(mlx_gen::Quant::Q8), 4),
            (Some(mlx_gen::Quant::Q4), 4),
        ] {
            let mut spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
            spec.quantize = quant;
            for id in [MODEL_ID, TURBO_MODEL_ID] {
                let contract = weights_free_memory_strategy_contract(id, &spec).unwrap();
                assert_eq!(
                    contract.architecture_facts.activation_dtype_width,
                    Some(width),
                    "{id} {quant:?}"
                );
            }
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
        use mlx_gen::gen_core::{GenerationMemory, GenerationRequest};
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
            for descriptor in [crate::model::descriptor(), crate::model::descriptor_turbo()] {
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

    #[test]
    fn sw_7014_qwen_image_2_1_execution_registry_conforms() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("transformer")).unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()))
            .with_offload_policy(mlx_gen::OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::gen_core::LoadShape::DeferredMaterialization);
        let registry = crate::provider_registry().unwrap();
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }
}
