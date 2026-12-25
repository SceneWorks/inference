//! Shared low-precision Candle compute kernels (sc-24135, epic sc-24128).
//!
//! The one NVFP4 implementation in the workspace, plus the cuBLASLt wrapper it runs on. Lifted
//! verbatim out of `candle-gen::quant` so the LLM lane (`candle-llm`) can serve NVFP4 projections
//! without depending on the media engine; `candle-gen` re-exports every module here at its old
//! `candle_gen::quant::…` path, so media callers are unchanged.
//!
//! - [`nvfp4`] — the NVFP4 container, offline packer and CPU dequant reference (sc-11040).
//! - [`cublaslt`] — the cuBLASLt GEMM wrapper: fp8 / int8 (sc-9299) and the NVFP4 block-scaled FP4
//!   GEMM with its fused on-device activation quantizer (sc-11039 / sc-12078). The handle is
//!   `cuda`-only; the small quant helpers and capability floors build everywhere.
//! - [`nvfp4_linear`] — `Nvfp4Linear`, the media lane's FP4 linear layer with its W4A16 policy.
//! - [`nvfp4_outlier`] — activation-outlier sparsity instrumentation (sc-11044).
//! - [`nvfp4_weight`] — the LLM lane's load-time NVFP4 weight and its strict, typed capability
//!   gate (sc-24135): quantized on-device at load, refused (never downgraded) where FP4 cannot run.
//!
//! - [`nvrtc`] — the shared nvrtc **compile-once** seam (sc-23990, landed by sc-24137): a
//!   [`KernelSource`] is compiled per device at first use, and the outcome — success *or* failure —
//!   is cached, so every runtime-compiled kernel in the workspace shares one mechanism.
//! - [`fused_decode`] — the fused decode primitives (sc-24137): RMSNorm(+residual), SwiGLU and
//!   QK-norm+RoPE as single launches that are bit-identical to candle's op chain, each with a typed
//!   shape/dtype refusal so the caller can fall back to the reference visibly.
//!
//! - [`nvfp4_gemv`] — the fused NVFP4 decode GEMV (sc-24136): a resident [`Nvfp4Weight`] times an
//!   unquantized bf16 activation of 1..=8 rows in one tensor-core launch (exact bf16 dequant,
//!   f32 accumulate), the
//!   decode-sized alternative to the W4A4 cuBLASLt forward, with a typed refusal for everything
//!   else so the caller falls back to cuBLASLt visibly.
//!
//! - [`mod@decode_attention`] — the length-aware decode attention and device-indexed copies
//!   (sc-24441): attention over a static KV cache whose step position is read on the device, so a
//!   CUDA graph of the decode step replays at any position; deterministic by fixed key chunking,
//!   with a host reference of the same arithmetic.
//!
//! - [`moe_gemv`] — the indexed MoE GEMV (sc-24440): one projection of a decode step's routed
//!   experts as one launch, the routes read on the device and every expert weight read in place
//!   from a load-time device table of expert addresses — GGML (candle's own decode MMVQ, every
//!   type it serves), dense, Q8_0-dequant and NVFP4 (the decode GEMV's core) banks.
//!
//! - [`fused_path`] — the media fused-kernel path seam (SW-6126): a per-kernel switch under the
//!   media-wide `CANDLE_MEDIA_FUSED_KERNELS`, and per-kernel fused-vs-reference counters with typed
//!   reasons, shared by every Candle media / audio fused kernel (the LLM decode leaves keep
//!   `candle_layers::fused`).
//! - [`act_quant`] — the fused per-tensor fp8 / int8 activation quantizer (SW-6126): amax → scale
//!   → cast on the device, byte-identical to the op chain it replaces, scale kept on the device.
//! - [`adaln`] — the fused AdaLN / RMS-AdaLN modulation (SW-6127): `norm(x) · (1 + scale) + shift`
//!   in one launch, bit-identical to the candle norm + modulate chain (public as
//!   `candle_gen::modulate`).
//! - [`w4a8_gemm`] — the fused W4A8 GEMM (SW-6134): packed int4 weight codes decoded in shared
//!   memory and multiplied on the `sm_80+` int8 tensor cores with the W4A8 epilogue in the same
//!   launch, bit-identical to the dequant-tile + cuBLASLt IGEMM reference, with a typed refusal.
//!
//! - `cuda_mempool` — the counters of the driver's memory pool, and a scope that keeps freed memory
//!   in it across device waits (CUDA builds only).
//! - [`sm120_gate`] — the sm_120 test gate (sc-24140): a GPU test's "no sm_120 device" skip, which
//!   `REQUIRE_SM120=1` turns into a hard failure so an acceptance run proves the tests executed.
//! - [`vae_norm_silu_pad`] — the fused video-VAE norm + SiLU + temporal pad (SW-6133): Wan's
//!   channel-L2 / LTX's pixel-RMS norm and SiLU written straight into the padded causal-conv input.
//! - [`yue2_stable_conv`] — YuE2 VAE BF16 convolution leaves with fixed-order FP32 accumulation
//!   and BF16 operands/output across full and tiled decoder shapes.
//!
//! Device code is behind `cfg(feature = "cuda")`; a CPU or Metal build compiles the codec, the
//! capability floors, the kernel descriptors and the fused primitives' input checks only.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

pub mod act_quant;
pub mod adaln;
pub mod adaln_chain;
pub mod block_draft_kernels;
pub mod block_gemv;
pub mod convrot;
pub mod convrot_int8;
pub mod cublaslt;
#[cfg(feature = "cuda")]
pub mod cuda_mempool;
pub mod decode_attention;
pub mod dit_elementwise;
#[cfg(feature = "cuda")]
pub mod eight_bit_linear;
pub mod flux3_quant;
#[cfg(feature = "cuda")]
pub mod fp8_linear;
pub mod fused_decode;
pub mod fused_path;
pub mod gated_delta;
pub mod gdn_prep;
pub mod gdn_tree_kernels;
pub mod glimmer_rms;
pub mod glimmer_softmax;
pub mod int8_gemm;
pub mod media_rope;
pub mod moe_gemv;
pub mod nvfp4;
pub mod nvfp4_gemv;
pub mod nvfp4_kitchen;
pub mod nvfp4_kv;
pub mod nvfp4_linear;
pub mod nvfp4_outlier;
pub mod nvfp4_weight;
pub mod nvrtc;
#[cfg(any(feature = "cuda", test))]
mod pool_retention;
// The vendored crate is no member of the workspace, so its own tests do not run.
#[cfg(test)]
#[path = "../../../media/candle-gen/vendor/candle-core/src/cuda_backend/trim_retry/policy.rs"]
mod cuda_trim_retry;
pub mod sage_attention;
pub mod sm120_gate;
pub mod sol_attention;
pub mod speculative_verify_kernels;
pub mod tp2_collective;
pub mod training_attention;
pub mod vae_norm_silu_pad;
pub mod veda_int8;
pub mod veda_score;
pub mod w4a8_gemm;
pub mod weight_only;
pub mod yue2_stable_conv;

pub use act_quant::{
    check_act_quant, ActQuantPlan, ActQuantRefusal, DeviceQuantized, Fp8ScaleRule, Int8Output,
    ACT_QUANT_FP8_PATH, ACT_QUANT_INT8_PATH, ACT_QUANT_SRC,
};
pub use block_draft_kernels::{
    check_convolve2, check_dflash_block_attention, check_greedy_chain, check_topk, convolve2,
    dflash_block_attention, dflash_block_attn_reference, dflash_block_attn_workspace_bytes,
    dflash_group_tile, greedy_chain, top_k_ascending, write_ring_rows_at, Convolve2Plan,
    DFlashAttnPlan, DFlashAttnSpec, GreedyChainPlan, TopKPlan, BLOCK_DRAFT_KERNELS_SRC,
    BLOCK_DRAFT_TOPK_COLS_PER_BLOCK, BLOCK_DRAFT_TOPK_MAX, DFLASH_ATTN_CHUNK,
    DFLASH_ATTN_MAX_GROUP_TILE, DFLASH_ATTN_MAX_HEAD_DIM,
};
pub use cublaslt::{
    compute_cap_meets_fp8_floor, compute_cap_meets_nvfp4_floor, quantize_activation_fp8,
    quantize_activation_fp8_reference, quantize_activation_int8,
    quantize_activation_int8_reference, quantize_weight_fp8, quantize_weight_int8,
    quantize_weight_int8_per_channel, Int8Context, PerChannelInt8Weight, QuantizedActivation,
    F8E4M3_MAX, FP8_COMPUTE_CAP_FLOOR, I8_MAX, NVFP4_COMPUTE_CAP_FLOOR, NVFP4_K_ALIGN,
    NVFP4_N_ALIGN,
};
#[cfg(feature = "cuda")]
pub use cublaslt::{CublasLt, DevNvfp4};
pub use decode_attention::{
    check_decode_attention, decode_attention, decode_attention_from, decode_attention_packed,
    decode_attention_reference, decode_attention_stored, decode_attention_workspace_bytes,
    read_slot, read_slot_scaled, write_rows_at, DecodeAttnPlan, DecodeAttnSpec, HeldColumns,
    DECODE_ATTENTION_SRC, DECODE_ATTN_CHUNK, DECODE_ATTN_MAX_HEAD_DIM,
};
pub use fused_decode::{
    check_rms_norm, check_rms_norm_rope, check_swiglu, FusedError, FusedRefusal, RmsNormPlan,
    RopePlan, FUSED_DECODE_SRC, FUSED_ROPE_MAX_HEAD_DIM,
};
pub use gated_delta::{
    gated_delta_available, gated_delta_serves_key_dim, gated_delta_step,
    gated_delta_unavailable_label, GatedDeltaRing, GatedDeltaState, GATED_DELTA_MAX_KEY_DIM,
    GATED_DELTA_SRC,
};
pub use gdn_prep::{
    gdn_conv_silu, gdn_gates, gdn_prep_available, gdn_prep_unavailable_label, gdn_qkv,
    gdn_qkv_serves_key_dim, GDN_PREP_SRC,
};
pub use gdn_tree_kernels::{
    check_tree_attn_mask, check_tree_conv_silu, check_tree_recurrence, gdn_tree_attn_mask,
    gdn_tree_available, gdn_tree_conv_silu, gdn_tree_conv_silu_into, gdn_tree_max_rows_for_dk,
    gdn_tree_recurrence, gdn_tree_rows_per_block, gdn_tree_serves_key_dim,
    gdn_tree_unavailable_label, tree_conv_windows_from_parents, TreeConvPlan, TreeMaskPlan,
    TreeRecurrencePlan, GDN_TREE_KERNELS_SRC, GDN_TREE_MAX_CONV_K, GDN_TREE_SHARED_LIMIT_BYTES,
};
pub use moe_gemv::{
    ggml_kernel, indexed_workspace_bytes, IndexedExperts, IndexedFormat, MoeGemvError,
    MoeGemvRefusal, MoeRows, MAX_TABLE_BYTES_PER_EXPERT, MOE_GEMV_SRC,
};
pub use nvfp4::{
    e2m1_from_f32, e4m3_from_f32, e4m3_to_f32, Nvfp4Tensor, E2M1_LUT, E2M1_MAX, E4M3_MAX,
    NVFP4_BLOCK,
};
pub use nvfp4_gemv::{
    check_nvfp4_gemv, gemv_abs_bound, Nvfp4GemvError, Nvfp4GemvPlan, Nvfp4GemvRefusal,
    GEMV_REL_RMS_TOL, NVFP4_GEMV_FUNCTION, NVFP4_GEMV_MAX_ROWS, NVFP4_GEMV_ROWS_PER_BLOCK,
    NVFP4_GEMV_SRC, NVFP4_GEMV_THREADS,
};
pub use nvfp4_linear::{
    ActPrecision, Nvfp4Context, Nvfp4Fallback, Nvfp4Linear, Nvfp4Partition, Nvfp4Regime,
    NVFP4_M_ALIGN,
};
pub use nvfp4_outlier::{OutlierClass, OutlierSparsity};
pub use nvfp4_weight::{
    nvfp4_refusal_for_compute_cap, nvfp4_shape_refusal, Nvfp4Refusal, Nvfp4Weight, NVFP4_CAPABILITY,
};
pub use nvrtc::{
    cuda_grid_fits, nvrtc_arch_for, ptx_entry_points, KernelCompileError, KernelSource,
    CUDA_GRID_X_MAX, CUDA_GRID_YZ_MAX,
};
#[cfg(feature = "cuda")]
pub use nvrtc::{device_compute_cap, CompiledKernel};

/// Every kernel source this crate compiles through the [`nvrtc`] seam: the fused decode
/// primitives, the NVFP4 decode GEMV, the fused NVFP4 and fp8 / int8 activation quantizers, the length-aware
/// decode attention, the indexed MoE GEMV, YuE2 VAE convolutions, Veda sparse attention, the
/// frozen Veda tile scorer, streaming training attention and the SW-F287 fused kernels (activation
/// quantizers, W4A8 GEMM, video-VAE norm + SiLU + pad, INT8 QK and Sol-Attn attention).
///
/// Checks that must hold for every runtime-compiled kernel walk this list (with
/// `candle_llm::primitives::NVRTC_SOURCES`), e.g. `candle-llm`'s zero-local-memory test
/// (sc-24164). A `KernelSource` added anywhere in the workspace without being listed in one of
/// the two fails `candle-llm`'s `every_workspace_kernel_source_is_registered`.
pub const NVRTC_SOURCES: &[KernelSource] = &[
    FUSED_DECODE_SRC,
    NVFP4_GEMV_SRC,
    cublaslt::NVFP4_QUANT_SRC,
    ACT_QUANT_SRC,
    adaln::ADALN_SRC,
    adaln_chain::ADALN_CHAIN_SRC,
    dit_elementwise::DIT_ELEMENTWISE_SRC,
    cublaslt::SCALAR_FP8_SOURCE,
    weight_only::NF4_SOURCE,
    cublaslt::W4A8_DEQUANT_SOURCE,
    cublaslt::KITCHEN_INT8_SOURCE,
    w4a8_gemm::W4A8_GEMM_SRC,
    int8_gemm::INT8_GEMM_SRC,
    flux3_quant::FLUX3_QUANT_SRC,
    DECODE_ATTENTION_SRC,
    BLOCK_DRAFT_KERNELS_SRC,
    SPECULATIVE_VERIFY_KERNELS_SRC,
    GATED_DELTA_SRC,
    GDN_PREP_SRC,
    GDN_TREE_KERNELS_SRC,
    glimmer_rms::GLIMMER_RMS_SRC,
    glimmer_softmax::SOURCE,
    block_gemv::SOURCE,
    MOE_GEMV_SRC,
    yue2_stable_conv::YUE2_STABLE_CONV_SRC,
    veda_int8::SOURCE,
    veda_score::SOURCE,
    training_attention::SOURCE,
    sage_attention::SOURCE,
    sol_attention::SOURCE,
    media_rope::MEDIA_ROPE_SRC,
    vae_norm_silu_pad::VAE_NORM_SILU_PAD_SRC,
    tp2_collective::TP2_COLLECTIVE_SRC,
];
pub use sm120_gate::{skip_without_sm120, sm120_required, REQUIRE_SM120_ENV};
pub use speculative_verify_kernels::{
    available as speculative_verify_available, check_mask_prepare, check_shape_and_sample,
    check_verify_linear, check_verify_tree, prepare_masked_penalized_f32, shape_and_sample_f32,
    verify_linear_f32, verify_tree_f32, MaskPreparePlan, ShapeSamplePlan, VerifyLinearPlan,
    VerifyTreePlan, SPECULATIVE_VERIFY_KERNELS_SRC, SPEC_MAX_TREE_ROWS, SPEC_MAX_VOCAB,
    SPEC_NO_INDEX,
};

/// Poison-tolerant `Mutex` lock for the handle's overwrite-on-miss caches — the same recovery
/// `candle_gen::lock_recover` documents (sc-9015): every cache on [`cublaslt::CublasLt`] is a
/// shape-keyed memo with no cross-field invariant, so a poisoned lock is safe to keep serving.
#[cfg(feature = "cuda")]
pub(crate) fn lock_recover<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
