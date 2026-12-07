//! # candle-gen
//!
//! The **candle** tensor-backend core for SceneWorks generative inference — the Windows/CUDA
//! sibling of [`mlx-gen`](https://github.com/michaeltrefry/mlx-gen) (Apple MLX). Both crates
//! implement the **same** backend-neutral [`gen_core`] contract (epic 3720): the `Generator` /
//! `Trainer` / `Captioner` / `Transform` traits, the request/output types, and the explicit
//! provider registry. A platform catalog selects and registers the provider crates it ships.
//!
//! This crate owns the candle-specific seam: device/dtype selection across the CPU (default),
//! Metal (`metal` feature, Mac), and CUDA (`cuda` feature, Windows) backends, plus the
//! [`CandleError`] ⇄ [`gen_core::Error`] bridges that let a provider crate's
//! `Generator::generate` (whose signature is `gen_core::Result`) keep using `?` on the candle
//! `Result`s that do the actual tensor work.
//!
//! Beyond that seam this crate is the **shared commons** for the candle provider crates — the single
//! audited home for machinery that would otherwise be hand-copied across ~25 providers and drift. The
//! provider crates (`candle-gen-sdxl`, `-z-image`, `-flux`, `-wan`, `-ltx`, `-lens`, `-krea`, …) build
//! their `gen_core::Generator` / `Trainer` on top of these modules:
//!
//! - [`loader`] — sorted-`.safetensors` → unsafe-mmap [`VarBuilder`](candle_nn::VarBuilder) loading,
//!   the single concentrated `unsafe` mmap surface (sc-8999).
//! - [`weights`] — the non-`VarBuilder` safetensors key→[`Tensor`](candle_core::Tensor) weight map
//!   (dtype-coerce, duplicate-key policy, prefix-filtered reads) shared by the IP-Adapter / ControlNet /
//!   PuLID loads (sc-9044).
//! - [`seed`] — seed derivation + launch-portable CPU-first seeded-noise helpers, so every provider
//!   draws reproducible noise identically across providers and backends (sc-7792).
//! - [`sampler`] — the gen-core `LatentOps` impl over [`Tensor`](candle_core::Tensor) plus the unified
//!   curated / flow / two-stream (A/V) sampler drivers and schedule resolvers (epic 7114).
//! - [`train`] — the shared native training harness (LoRA/LoKr adapters, optimizers, LR schedules,
//!   dataset bucketing, manual gradient checkpointing, and the inference-side [`train::merge`] adapter
//!   reconstruction), epic 5164.
//! - [`quant`] — the MLX-packed → GGML repack seam that lets the candle lane consume the hosted MLX
//!   quant tiers directly (epic 9083).
//! - [`vae_tiling`] — the budgeted video-VAE tile/blend/accumulate driver shared by the wan/ltx
//!   decoders (sc-9006).
//! - [`gpu`] — the trusted-path `nvidia-smi` VRAM-budget probe (sc-9014).
//! - [`sync`] — poison-tolerant [`lock_recover`] for the shared generator/component caches (sc-9015).

// Re-export the backend-neutral contract so downstream provider crates resolve `gen_core::…`
// through `candle_gen::gen_core` (single gen-core resolution — see the skew gate). Mirrors how
// mlx-gen re-exports gen_core for mlx-gen-sdxl.
// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

pub use gen_core;
// Re-export the registration-constant macros so provider crates call `candle_gen::register_*!`
// (the candle twin of `mlx_gen::register_generators!`). They include the `Into::into` error bridge.
pub use gen_core::{
    register_captioner, register_generators, register_image_embedder, register_text_embedder,
    register_trainer,
};
// Re-export the candle backend so provider crates share this crate's exact candle build.
pub use candle_core;
pub use candle_nn;

/// Quantize an already-clamped/scaled `[0, 255]` float tensor to RGB8 with diffusers-compatible
/// nearest-even rounding. Candle's native `round` uses half-away ties, while MLX/PyTorch use
/// nearest-even; spelling the tie correction once keeps the two inference backends pixel-identical.
/// Video admission tracks this eager operation's live allocations in
/// `gen_core_family::candle_round_rgb8_live_bytes`.
pub fn round_rgb8(scaled: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
    let floor = scaled.floor()?;
    let is_tie = scaled.sub(&floor)?.eq(0.5)?;
    let parity = floor.sub(&floor.affine(0.5, 0.0)?.floor()?.affine(2.0, 0.0)?)?;
    let rounded = is_tie.where_cond(&floor.add(&parity)?, &scaled.round()?)?;
    rounded.to_dtype(candle_core::DType::U8)
}

// Shared sorted-`.safetensors` → unsafe-mmap loader (sc-8999 / F-019): the single audited home for
// the `list a snapshot component dir, sort deterministically, error-if-empty, unsafe-mmap into a
// VarBuilder` idiom that was hand-copied ~34 times across the provider crates. Holds the audited
// `unsafe` mmap seam (also aids sc-9048) and its SAFETY invariant; `scripts/check-workspace.py` rejects
// any production candle-gen mmap outside it (sc-27279).
pub mod loader;
pub use loader::{
    component_vb, load_one_tensor, load_one_tensor_sharded, load_path_mmap, load_sorted_mmap,
    mmap_safetensors, mmap_safetensors_multi, mmap_var_builder, resolve_weight_files,
    sorted_safetensors,
};

// Shared i32-overflow-safe scaled-dot-product attention (sc-9116 / epic 8979): the F-003 query-row
// chunking guard — hoisted from the per-crate flux2/chroma/lens/qwen-image copies — so the remaining
// audited DiT/VAE attention sites (sdxl/z-image/sd3/svd/scail2/ideogram/krea/lens-train + the
// chroma/flux2/qwen-image VAE mid-blocks) share ONE guarded copy. candle CUDA kernels index elements
// with i32; a scores tensor over `i32::MAX` silently corrupts its tail at large render sizes.
pub mod attention;
pub use attention::{
    sdpa_budgeted_bhsd, sdpa_budgeted_bhsd_materialized, sdpa_budgeted_flat,
    sdpa_budgeted_flat_materialized, sdpa_planned_bhsd, sdpa_planned_bhsd_key_prefix,
    sdpa_planned_bhsd_materialized, sdpa_planned_flat, sdpa_planned_flat_materialized,
    ATTN_SCORES_BUDGET,
};

// Shared interleaved-RoPE application + sinusoidal timestep embedding (sc-27286), hoisted from the
// byte-identical lens / qwen-image / flux2 / wan copies.
pub mod rope;

// Fused-attention dispatch (sc-26691, SW-6130): the one router the shared attention helpers above
// consult — FlashAttention-2 for unmasked bf16/f16 CUDA attention when the build enables
// `flash-attn` and the process-wide toggle is on, the materialized budgeted path for everything else —
// plus the toggle and the per-path call counters.
pub mod fused_attention;
mod reference_training_attention;
pub mod training_attention;
pub use fused_attention::{
    attention_path_counts, flash_attention_enabled, set_flash_attention_enabled,
    take_attention_path_counts, with_int8_attention, with_int8_attention_config,
    with_int8_attention_if, AttentionKernel, AttentionPathCounts, FlashRefusal,
    Int8AttentionConfig, Int8Refusal, Int8RefusalCounts, KCentering, PvPrecision,
};
// SW-6137: the opt-in Sol-Attn sparse kernel.
pub use fused_attention::{
    with_sol_attention, SolConfig, SolRefusalCounts, SolRouteRefusal, SolSelection,
};
// SW-6132: the shared, job-level lossy-attention opt-ins (INT8 / Sol-Attn) for every model.
pub use fused_attention::{
    lossy_attention, set_lossy_attention, LossyAttentionOptIns, LossyAttentionRefusal,
};

// The media fused-kernel path seam (SW-6126, SW-F287): every fused media kernel's switch
// (`CANDLE_MEDIA_FUSED_KERNELS` over a per-kernel variable) and its fused-vs-reference counters
// with typed reasons. Lives in candle-quant-kernels (the lowest crate every kernel shares) and is
// re-exported here for the providers; see its module docs for the recipe a new kernel follows.
pub use candle_quant_kernels::fused_path;
// The fused video-VAE norm + SiLU + temporal pad (SW-6133): Wan's channel-L2 and LTX's pixel-RMS
// norm with SiLU, written straight into the padded causal-conv input (path `vae_norm_silu_pad`).
pub use candle_quant_kernels::vae_norm_silu_pad;

// The shared AdaLN modulation (SW-6127): the composable `modulate` every DiT shares, and the
// fused `norm(x) · (1 + scale) + shift` (`adaln`) with its bit-identical reference chain.
pub mod modulate;

// Fused elementwise chains of a DiT block: the `situ` gate and the scaled residual add.
pub mod elementwise;

// Shared launch-bound-safe conv2d (sc-24114): candle's CUDA im2col launch truncates its element count
// to u32, so a full-resolution VAE conv at 2048² silently fills only its first ~430 output rows. The
// guard chunks over output rows past `CONV_IM2COL_BUDGET`; below it the call is the plain `Conv2d`.
pub mod conv;
pub use conv::{
    budgeted_conv2d, conv2d_budgeted, conv2d_row_plan, BudgetedConv2d, CONV_IM2COL_BUDGET,
};

// Shared backend latent codec contract & parametric implementations (ENG-10 / COMP-2).
pub mod codecs;
pub use codecs::{
    AutoencoderKl2d, Kl2dConfig, LatentCodec, WanCausal3d, WanCausal3dConfig, WanCausal3dVariant,
};

// Shared grid-aligned & geometry-free conditioning modules (SW-7008 / ENG-12 / COMP-5).
pub mod conditioning;

// Shared Qwen3-VL text-encoder grounding helpers (sc-11205 / F-118): the MRoPE / vision-splice
// machinery (`Rotary` 1-D RoPE table, GQA `repeat_kv`, `<|image_pad|>` `image_blocks`, the vision-embed
// `replace_seq`/`slice_seq`, the 3-D interleaved `mrope_positions` + `mrope_cos_sin`, and the additive
// `causal_mask`) that the Boogu (Qwen3-VL-8B) and Krea (Qwen3-VL-4B) condition encoders both need on
// their image-grounded edit paths. Was byte-identical between `candle-gen-boogu` and `candle-gen-krea`
// (~250 lines of parity-critical grounding, fixed twice); hoisted here so both draw from one copy.
pub mod grounding;

// The latent→pixel decode seam (epic 7840, sc-7853): the `LatentDecoder` trait a provider routes its
// final `vae.decode(latent)` through so a per-generation `req.use_pid` toggle can swap in NVIDIA PiD
// (`candle-gen-pid`) without N bespoke per-engine ports. The candle twin of `mlx_gen::decoder`.
pub mod decoder;
pub use decoder::{ensure_decoder_compatible, ensure_decoder_layout, LatentDecoder};

// Canonical SDXL-family `scaled_linear` schedule parameters shared by inference and training.
pub mod diffusion_schedule;

// Typed bespoke-loop FamilyDriver contract bindings (PIPE-7 / B3).
pub mod driver;
pub use driver::{
    run_candle_driver_slices, DriverEvaluationKind, DriverHistoryPolicy, DriverLatent,
    DriverRefusalReasons, DriverRunState, DriverStepInfo, DriverSupport, FamilyDriver,
    GlobalRngTrajectoryGate, GlobalRngTrajectoryLease, MultiStreamStepInfo, SliceInput, SliceSpec,
    SliceTransition, StepHooks, StreamId, StreamObserveHook, StreamStepSigma,
};

/// Attempt-local observations of completed provider execution.
pub mod execution;

// Shared VRAM-budget probe (sc-9014 / F-030): the trusted-path `nvidia-smi` resolver the video-VAE
// decode tilers (seedvr2/wan/ltx) route through, instead of each spawning a bare
// `Command::new("nvidia-smi")` that Windows resolves via the process search order (a PATH-hijack
// vector). Resolves an absolute path from System32 / CUDA_PATH once and caches it.
pub mod gpu;

// The MLX-packed → GGML repack seam (sc-9085 spike → sc-9086, epic 9083): lets the candle lane
// load the hosted MLX quant tiers (epic 8506) directly — no dense staging, no second artifact
// matrix. Provider crates' packed-detect loaders build on this.
pub mod ggml_tier;
pub mod quant;
pub mod text_encoder;
// Shared L2 text & vision encoder towers (SW-7004): T5/UMT5, CLIP text, and CLIP/OpenCLIP vision.
pub mod towers;

// Shared per-step latent preview machinery (epic 16948 / sc-16949) — the candle twin of
// `mlx_gen::preview`. Numbers schedule positions (deduping the repeat a multi-eval solver produces),
// projects an unpacked `[1, C, h, w]` latent through a family-owned linear RGB fit, and emits the
// frame best-effort. Families opt in by handing a `preview::PreviewHook` to the sampler drivers.
pub mod preview;
pub use preview::{emit_preview, emit_preview_at, project_latents, PreviewCounter, PreviewHook};

pub mod request_scope;

#[cfg(feature = "backend")]
pub mod backend;

// The shared native training harness (epic 5164 / sc-5165) — the candle twin of `mlx_gen::train`.
// Provider crates (sdxl/z-image/wan/lens) build their `gen_core::Trainer` on top of this.
pub mod train;

// The unified sampler/scheduler framework backend (epic 7114 P2, sc-7119): the gen-core `LatentOps`
// impl over `candle_core::Tensor`. The candle twin of `mlx_gen::MlxLatentOps`; lets every candle
// provider crate drive the shared gen-core callback samplers.
pub mod sampler;
pub use sampler::{
    active_chained_pass_guidance, active_chained_pass_step_coords, active_pass_guidance_operator,
    combine_guidance_operator, combine_pass_guidance, curated_sampler_names,
    curated_scheduler_names, menu_with_aliases, resample_candle_latent_bilinear,
    resample_candle_latent_bilinear_with_geometry, resolve_active_chained_pass_guidance,
    resolve_flow_schedule, resolve_flow_schedule_with_shift, resolve_schedule,
    run_av_curated_sampler, run_candle_chained_denoise_plan, run_candle_planned_denoise,
    run_curated_sampler, run_curated_sampler_with_phase_transition_spans, run_flow_sampler,
    run_flow_sampler_spans, run_flow_sampler_with_phase_transition_spans, run_scm_sampler,
    run_scm_sampler_from, with_chained_pass_guidance, with_chained_pass_step_coords,
    with_pass_guidance_operator, AvLatents, CandleAvLatentOps, CandleChainedPassCallbacks,
    CandleCuratedPassDriver, CandleLatentOps, CandlePhaseTransitionFn,
    NoopCandleChainedPassCallbacks, ScmDriver, ScmScheduler, SCM_DEFAULT_INTERMEDIATE_TIMESTEP,
    SCM_DEFAULT_MAX_TIMESTEP, SCM_SIGMA_DATA,
};

// Shared seed-derivation + launch-portable seeded-noise helpers (sc-7792 consolidation / F-059,
// sc-9043): the per-image batch seed (`base + index`), the ancestral-step RNG salt, and the CPU-first
// noise draw. Previously hand-copied into every provider crate — a single divergent copy silently
// breaks cross-provider / cross-backend reproducibility, so they get one home here.
pub mod seed;
pub use seed::{
    for_each_image_seed, image_seed, seeded_noise_nchw, seeded_normal_vec, STEP_RNG_SALT,
};

// Shared budgeted video-VAE tiling machinery (sc-9006 / F-026): the tile/narrow/blend/pad-accumulate/
// normalize DRIVER + the `<PREFIX>_VAE_BUDGET_GIB` budget resolver + the budgeted-plan selector that
// were copied byte-near-identically between candle-gen-wan (z48 vae22) and candle-gen-ltx. The pure
// tile GEOMETRY stays in `gen_core::tiling`; this module owns the candle-side execution of a plan,
// parameterized by each VAE's cost model + decode closure so the per-VAE numerics are unchanged.
pub mod vae_tiling;

pub use gen_core::tiling::VideoDecodeMemoryProfile;

// Shared safetensors key→`Tensor` weight map (sc-9044 / F-060): the non-`VarBuilder` loader (float
// dtype-coerce, hard duplicate-key policy, prefix-filtered header-only reads) that the SDXL IP-Adapter/
// ControlNet loads AND the FLUX-family IP-Adapter / PuLID EVA-CLIP towers all share. It had drifted into
// `candle-gen-sdxl`, making that pipeline crate a de-facto commons crate that PuLID/FLUX pulled the whole
// ~12k-LOC SDXL crate in for. Hoisted here; `candle-gen-sdxl::weights` re-exports it for compatibility.
pub mod logical_weights;
pub mod weights;
pub use weights::Weights;

// Shared native WAN-VAE (`Wan2.1` z16 3D-causal-conv autoencoder) → diffusers key remap (epic 10451):
// both the Qwen-Image (sc-10830) and Wan2.2 (sc-10909) in-place ComfyUI lanes read the *same physical*
// Wan2.1 16-channel VAE, stored with native WAN-VAE keys. The rename lives here (the `weights` module's
// F-060 posture) rather than duplicated in each pipeline crate's `comfyui` seam.
pub mod comfyui_vae;
pub use comfyui_vae::{remap_vae_wan_mlx_to_diffusers, remap_vae_wan_to_diffusers};

// Poison-tolerant locking + read-through helper for the shared generator/component caches (sc-9015 /
// F-031; `cached` sc-7792): a panic while holding a cache `Mutex` (e.g. a CUDA OOM lifted to a panic
// mid-decode) poisons it, after which a plain `.lock().unwrap()` panics forever — one transient
// failure wedges a long-lived worker lane into a permanent panic loop. `lock_recover` treats a
// poisoned overwrite-on-miss cache as usable; `cached` is the lazy `components()` read-through built
// on it, collapsing the byte-identical lock-check-load-store scaffold across the provider crates.
pub mod sync;
pub use sync::{cached, lock_recover};

// Shared component-residency seam (epic 10765 Phase 1c, sc-12089) — the candle counterpart of
// mlx-gen's `residency` module (sc-11125). The `Sequential` load→encode→drop→load schedule, the
// stage-boundary cancel checks (F-173) and the `Progress::Loading` emits (F-179) live here once
// instead of being re-derived per engine; flux, flux2 and qwen-image had each open-coded the
// schedule and each omitted the same two things.
pub mod residency;
pub use residency::{
    check_cancel, run_sequential, run_three_stage_sequential, synchronize_result,
    ComponentLifetimes, Residency, ResidencyStageDriver, StagedHeavy,
};

// Driver memory-pool introspection (sc-12818, widened by SC-15792). Gated on `cuda` alone rather
// than on `testkit`: the CUDA compile/Clippy lane enables `cuda` and NOT `testkit`, so a probe living
// only behind `testkit` is invisible to the one lane that can build it — which is precisely why
// SC-15791's spike ended up forking `default_pool` instead of extending testkit. `testkit` re-exports
// the two original functions, so existing consumers are unchanged.
#[cfg(feature = "cuda")]
pub mod cuda_mempool;

// sc-19545: the runtime arch-coverage diagnostic, shared in `candle-layers` so both the
// fused-attention router and media device initialization read one baked ladder (`SW-6986`).
pub use candle_layers::cuda_arch;

// Rung-4 bounded transformer residency, the candle half (SC-15792, epic 15448). The schedule lives
// in `gen_core::block_window` (hoisted by SC-15790 so candle would not fork it); this binds candle's
// two backend answers — both measured in SC-15791, both different from MLX's — plus the teardown
// synchronize that has no MLX counterpart because MLX has no driver/pool split.
pub mod block_stack;
pub mod block_window;
pub mod step_cache;
pub use block_window::BlockPlan;

// Snapshot-read architecture axes shared by every provider's `MemoryArchitectureFacts` (epic
// SC-22657, E2). The honesty rules — no zero-valued axis, no scale invented from a stage count no
// VAE could ship, a missing config that is absent rather than an error — live here once instead of
// being re-derived in twenty provider crates.
pub mod architecture_facts;

// Shared test-support helpers (sc-9055 / F-069): the PPM read/write, cosine, env-path, and GPU
// peak-VRAM helpers that had been hand-copied — and had drifted — across ~16 `#[cfg(test)]`
// validation modules in the provider crates. Weight snapshots are not resolved here: inference never
// self-fetches or derives a cache location (epic 13657); real-weight tests take explicit passed-in
// env paths. Gated behind the `testkit` feature so this test-only surface never compiles into a
// production build; provider crates enable it as a dev-dependency feature (and this crate's own unit
// tests compile it, sc-27381).
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;

pub extern crate candle_layers;
pub use candle_layers::{
    adaln, exec_policy, mlp, norm, op_mode, patchify, pinned_prefetch, qkv, quantization_cache,
    timestep, weight_plan, CandleError, CandleWeightSource, Linear, OpMode, OpModeGuard, Result,
    ScaleContext,
};

/// Install `candle-gen`'s first-order training SDPA hook (streaming candidate + bounded
/// single-owner reference attention) onto [`candle_layers::attention::AttentionOp`] so shared
/// inference graphs driven inside [`op_mode::with_op_mode`]`(OpMode::Composable, ...)`
/// transparently reuse the custom backward attention kernels.
#[inline]
pub fn ensure_training_sdpa_hook() {
    candle_layers::attention::register_training_sdpa_hook(|q, k, v, scale, mask, plan| {
        if plan.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        if let Some(out) = crate::training_attention::try_streaming(q, k, v, scale, mask.is_some())?
        {
            return Ok(Some(out));
        }
        crate::reference_training_attention::try_forward(q, k, v, scale, mask, plan)
    });
}

#[inline]
pub(crate) fn ensure_reference_math_hook() {
    candle_layers::adapt::register_reference_math_hook(
        || {
            if crate::train::comparison::active_stage().is_some() {
                crate::train::profile::cohort_reuse(if crate::train::comparison::legacy_e1() {
                    "comparison:e1-factor:legacy"
                } else {
                    "comparison:e1-factor:current"
                });
            }
            crate::train::profile::reference_math()
        },
        crate::train::profile::reference_math,
    );
}

/// Physical memory budget used by the process-default device, without constructing a device.
pub const fn default_memory_budget_domain() -> gen_core::MemoryBudgetDomain {
    if cfg!(feature = "cuda") {
        gen_core::MemoryBudgetDomain::DeviceVram
    } else if cfg!(feature = "metal") {
        gen_core::MemoryBudgetDomain::UnifiedMemory
    } else {
        gen_core::MemoryBudgetDomain::HostRam
    }
}

/// The process-default compute device, selected at compile time by feature:
/// CUDA (`cuda`) → Metal (`metal`) → CPU (default). Exercising this proves candle links and a
/// `Device` constructs on whatever backend the build selected (CPU/Metal on Mac).
pub fn default_device() -> Result<candle_core::Device> {
    #[cfg(feature = "cuda")]
    let dev = candle_core::Device::new_cuda(0)?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let dev = candle_core::Device::new_metal(0)?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let dev = candle_core::Device::Cpu;
    // sc-19545: warn (once per process, NON-fatally) if this GPU's architecture is served by no
    // rung of the quantized-kernel fatbin. Uncovered means Q4/Q8 matmuls return ZEROS without
    // erroring, so the symptom is a black render behind a green exit code. This is the CUDA
    // construction chokepoint, hence the cheapest place to say so. See `cuda_arch` for why it warns
    // rather than fails, and what has to be verified before that could change.
    #[cfg(feature = "cuda")]
    cuda_arch::warn_if_device_uncovered(&dev);
    Ok(dev)
}

/// The default dense compute dtype for the selected backend: `F16` on the GPU backends
/// (Metal/CUDA — the SDXL family is fp16), `F32` on CPU (Mac default; half-precision CPU kernels
/// are slow/unsupported). Providers override per-component as needed (e.g. an fp32 VAE).
pub fn default_dtype() -> candle_core::DType {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        candle_core::DType::F16
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        candle_core::DType::F32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_poisoned_round_trips_without_classifying_backend_strings() {
        let neutral: gen_core::Error =
            CandleError::ProcessPoisoned("device context lost".into()).into();
        assert!(
            matches!(neutral, gen_core::Error::ProcessPoisoned(ref s) if s == "device context lost")
        );
        let candle: CandleError = neutral.into();
        assert!(
            matches!(candle, CandleError::ProcessPoisoned(ref s) if s == "device context lost")
        );
        let ordinary: gen_core::Error = CandleError::Msg("process poisoned: fake".into()).into();
        assert!(matches!(ordinary, gen_core::Error::Msg(_)));
    }

    #[test]
    fn default_device_constructs() {
        // CPU on the default Mac build; Metal/CUDA when those features are on. Proves candle is
        // linked and a Device is constructible on whatever backend the build selected.
        let dev = default_device().expect("default device constructs");
        // A trivial tensor op on the device proves the backend is live, not just named.
        let t = candle_core::Tensor::zeros((2, 2), default_dtype(), &dev).expect("alloc");
        assert_eq!(t.dims(), &[2, 2]);
    }

    #[test]
    fn candle_error_bridges_to_backend() {
        // A candle error must box into gen_core::Error::Backend (the parity-critical seam).
        let bad =
            candle_core::Tensor::zeros((2, 3), candle_core::DType::F32, &candle_core::Device::Cpu)
                .unwrap()
                .matmul(
                    &candle_core::Tensor::zeros(
                        (4, 5),
                        candle_core::DType::F32,
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
        let candle_err = CandleError::from(bad.unwrap_err());
        let neutral: gen_core::Error = candle_err.into();
        assert!(matches!(neutral, gen_core::Error::Backend(_)));
    }

    #[test]
    fn geometry_refusal_round_trips_without_losing_decision_fields() {
        let neutral = gen_core::Error::GeometryRefused {
            reason: "measured infeasible".to_owned(),
            requested_width: 1536,
            requested_height: 1024,
            alternative: Some((1024, 1024)),
        };
        let candle = CandleError::from(neutral);
        assert!(matches!(
            &candle,
            CandleError::GeometryRefused {
                reason,
                requested_width: 1536,
                requested_height: 1024,
                alternative: Some((1024, 1024)),
            } if reason == "measured infeasible"
        ));
        let neutral = gen_core::Error::from(candle);
        assert!(matches!(
            neutral,
            gen_core::Error::GeometryRefused {
                requested_width: 1536,
                requested_height: 1024,
                alternative: Some((1024, 1024)),
                ..
            }
        ));
    }

    #[test]
    fn rgb8_policy_rounds_midpoints_to_even_before_u8_cast() {
        // A direct f32 -> u8 cast truncates, while Candle's native round uses half-away ties. The
        // shared seam deliberately matches MLX/PyTorch nearest-even instead.
        let scaled = candle_core::Tensor::from_slice(
            &[0.5f32, 1.5, 2.5, 3.5, 254.5],
            5,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let rgb8 = round_rgb8(&scaled).unwrap().to_vec1::<u8>().unwrap();
        assert_eq!(rgb8, [0, 2, 2, 4, 254]);
    }
}
