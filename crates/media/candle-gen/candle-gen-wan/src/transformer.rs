//! The **`WanTransformer3DModel`** DiT (TI2V-5B, dense) — a port of diffusers `transformer_wan.py`.
//! 30 blocks, each: AdaLN-modulated self-attention (3-axis interleaved RoPE, full-dim qk-RMSNorm) →
//! ungated cross-attention to the UMT5 context → AdaLN-modulated gated GELU FFN. The per-block
//! 6-vector modulation is `scale_shift_table + time_proj`; the head uses a separate 2-vector.
//!
//! Runs in **bf16** (the 5B checkpoint's native dtype) with norms / modulation / RoPE upcast to f32,
//! mirroring diffusers' `FP32LayerNorm` + `.float()` modulation.

use std::sync::Arc;

use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, CandleBlockStack,
    NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Result, Tensor, TensorId, D};
use candle_gen::candle_nn::ops::{softmax, softmax_last_dim};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::train::block_swap::{tensor_bytes, HostBlockWindow, SwappableBlock};
use candle_gen::train::gradient_checkpoint::Segment;
use candle_gen::train::lora::AdaptLoraHost;
use candle_gen::train::projection::FrozenProjectionPack;

use candle_gen::gen_core::nag::{NagLayout, NagSpan};
use candle_gen::gen_core::NagConfig;

use crate::config::TransformerConfig;
use crate::gguf::{GgufDit, WeightSrc};
use crate::quant::QLinear;
use crate::rope::apply_rope;
use candle_gen::modulate::{adaln_chain, AdaLnChain};

/// The default LoRA target suffixes — the attention projections, matching the diffusers
/// `WanTransformer3DModel` LoRA surface, the torch `DEFAULT_LORA_TARGET_MODULES`
/// (`["to_q","to_k","to_v","to_out.0"]`), and the MLX Wan trainer. `to_out.0` is the first element of
/// diffusers' `to_out` `ModuleList`, so its path segment literally contains the `.0`.
pub const WAN_ATTN_TARGETS: [&str; 4] = ["to_q", "to_k", "to_v", "to_out.0"];

/// LayerNorm over the last dim with no learnable affine, in f32.
pub(crate) fn ln_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + eps)?.sqrt()?)
}

/// The Wan AdaLN: [`ln_no_affine`] of the f32 stream `hf`, modulated in f32 by the f32 `scale` /
/// `shift` (`[B,1,dim]` per sample or `[B,L,dim]` per token), cast to `dt` — the shared fused AdaLN
/// over that exact composable chain (SW-6129): one launch on CUDA, the chain itself elsewhere.
pub(crate) fn wan_adaln(
    hf: &Tensor,
    eps: f64,
    scale: &Tensor,
    shift: &Tensor,
    dt: DType,
) -> Result<Tensor> {
    let spec = AdaLnChain::layer(eps).modulate_in(DType::F32).output(dt);
    adaln_chain(hf, &spec, scale, shift)
}

/// RMSNorm over the last dim (qk-norm "across heads") with affine weight, in f32.
/// In composable/training mode (`OpMode::Composable` or gradient-tracked operands), routes through
/// the shared bounded-tape [`candle_gen::train::norm::rms_norm_diff`] so gradients flow without
/// retaining intermediate normalization buffers.
pub(crate) fn rms(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if candle_gen::op_mode::any_composable(&[x, weight]) {
        candle_gen::train::profile::cohort_reuse("wan:shared-differentiable-RMS");
        return candle_gen::train::norm::rms_norm_diff(x, &weight.to_dtype(DType::F32)?, eps);
    }
    let dt = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = xf.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(dt)
}

/// sc-12894 — Wan's **denoise self-attention** scores-chunk budget, deliberately smaller than the
/// shared [`candle_gen::ATTN_SCORES_BUDGET`] (1e9). sc-12434 chunks the query rows so the full
/// `[B,H,S,S]` matrix is never materialized, but at the A14B 720p ceiling (S ≈ 75.6k tokens, 40 heads)
/// the *per-chunk* transient — the block's `[B,H,block,Sk]` scores + softmax probs, upcast to f32 for
/// the softmax — is the DENOISE peak's dominant term (~8 GiB at the 1e9 budget, GPU-proven via the #95
/// `USED_MEM_HIGH` probe: the A14B q4 true peak was 30.11 GiB, denoise-owned). The transient scales
/// linearly with the budget (fewer score elements per chunk, proportionally more chunks), so an 8×
/// smaller budget shrinks it to ~1 GiB and drops the A14B true peak under the 24 GiB card. Still far
/// below `i32::MAX` (2.147e9) — sc-12434's CUDA-i32 overflow safety is preserved (strictly tightened),
/// and cross-attention (S_kv = text tokens, ≪ budget) stays a single un-chunked pass, untouched.
const WAN_SELF_ATTN_SCORES_BUDGET: usize = 125_000_000;

// sc-12894 compile-time invariants: the Wan budget must not exceed the shared i32-safe ceiling, and
// must itself stay under candle's CUDA i32 element limit — so the sc-12434 overflow safety is preserved
// (strictly tightened) no matter how this const is edited.
const _: () = assert!(WAN_SELF_ATTN_SCORES_BUDGET <= candle_gen::ATTN_SCORES_BUDGET);
const _: () = assert!(WAN_SELF_ATTN_SCORES_BUDGET < i32::MAX as usize);

thread_local! {
    static REQUEST_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for Wan self- and cross-attention.
pub fn with_attention_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let clamped = budget.map(|b| b.min(candle_gen::ATTN_SCORES_BUDGET));
    let previous = REQUEST_ATTN_SCORES_BUDGET.replace(clamped);
    let _guard = Guard(previous);
    f()
}

/// sc-12894 measurement knob (mirrors the `WAN_VRAM_*` probe envs): override
/// [`WAN_SELF_ATTN_SCORES_BUDGET`] for a GPU A/B budget sweep without a rebuild. Unset / non-positive /
/// unparseable ⇒ the shipped default. Read once (the sweep sets it before the first render).
/// When an explicit request-scoped [`with_dit_attn_scores_budget`] override is active on this
/// thread (`SW-7440`, BoundedAttention), that budget wins for every DiT attention call inside it.
fn wan_self_attn_budget() -> usize {
    if let Some(budget) = DIT_ATTN_SCORES_BUDGET.get().filter(|&b| b > 0) {
        return budget;
    }
    if let Some(budget) = REQUEST_ATTN_SCORES_BUDGET.get().filter(|&b| b > 0) {
        return budget;
    }
    use std::sync::OnceLock;
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("WAN_ATTN_SCORES_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&b| b > 0)
            .inspect(|&b| candle_gen::gen_core::report_env_override("WAN_ATTN_SCORES_BUDGET", b))
            .unwrap_or(WAN_SELF_ATTN_SCORES_BUDGET)
    })
}

/// sc-12894 measurement knob: when set (`WAN_ATTN_SOFTMAX_BF16=1`), run the scores softmax in the
/// scores' native **bf16** instead of the f32 upcast — the candle CUDA softmax kernel max-stabilizes
/// and accumulates the sum in f32 regardless (`SOFTMAX_OP(__nv_bfloat16, float, …)`), so only the
/// `exp`/probs carry bf16 rounding, which halves the per-chunk transient. Off by default (the f32
/// upcast is numerically exact, and the chunk lever alone perturbs only the f32 rounding order — close
/// to, but not bit-identical to, the un-chunked pass; see SC-15943 and [`sdpa_budgeted`]); gated on only
/// after a parity A/B confirms the bf16 path stays within tolerance. Read once.
fn wan_self_attn_bf16_softmax() -> bool {
    use std::sync::OnceLock;
    static BF16: OnceLock<bool> = OnceLock::new();
    *BF16.get_or_init(|| candle_gen::gen_core::env_flag("WAN_ATTN_SOFTMAX_BF16"))
}

/// Scaled-dot-product attention. `q,k,v`: `[B, H, S*, d]`; softmax upcast to f32 (bf16 under the
/// sc-12894 knob).
///
/// Delegates to the shared i32-overflow-safe [`candle_gen::sdpa_budgeted_bhsd`] — the sc-6217 /
/// sc-9116 query-row chunking Qwen and Krea already carry, ported to Wan here (sc-12434). It chunks
/// over the query rows once the `[B, H, Sq, Sk]` score block would exceed [`wan_self_attn_budget`], so
/// the full `[B, H, S, S]` matrix is never materialized. Both A14B experts and the 5B share this one
/// attention; at every advertised A14B geometry the un-chunked score block (S ≈ 33k tokens at 480p, up
/// to ≈ 76k at the 720p `MAX_AREA_14B` ceiling; 40 heads) is hundreds of GiB and OOMs a 96 GB card
/// before the first denoise step — chunking caps each block's transient near the budget instead. The
/// budget is Wan's own reduced [`WAN_SELF_ATTN_SCORES_BUDGET`] (sc-12894): small enough that the
/// per-chunk f32 scores + probs transient fits the denoise peak under 24 GiB, still ≪ `i32::MAX`. Each
/// query row's softmax is over all keys and independent of the others, so the chunked result is
/// *mathematically* equal to the single pass — but **not bitwise** equal to it: narrowing the query axis
/// changes the GEMM `M`, so the f32 accumulation order may change (SC-15943). The
/// chunking engages only on the over-budget denoise self-attention and stays a no-op single pass — that
/// one byte-identical by construction, being literally the same call — for the small cross-attention
/// (S_kv = text tokens) and every in-budget size.
fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let dtype = q.dtype();
    if candle_gen::op_mode::any_composable(&[q, k, v]) {
        // Composable training SDPA (NOT fused `softmax_last_dim` — that CustomOp has no backward).
        // Pinned to the materialized/training path at the shared scores budget.
        return candle_gen::fused_attention::with_materialized_attention(|| {
            candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
                q,
                k,
                v,
                scale,
                None,
                |scores| softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(dtype),
                candle_gen::ATTN_SCORES_BUDGET,
            )
        });
    }
    let bf16 = wan_self_attn_bf16_softmax();
    sdpa_budgeted(
        q,
        k,
        v,
        scale,
        wan_self_attn_budget(),
        move |scores: &Tensor| {
            if bf16 {
                // sc-12894: softmax in the scores' native bf16 (the CUDA kernel still max-stabilizes
                // and sums in f32) — no f32 upcast/downcast pair, so the per-chunk transient halves.
                softmax_last_dim(scores)
            } else {
                softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(dtype)
            }
        },
    )
}

/// [`sdpa`] with an explicit scores-element `budget` (the query-row chunk threshold) and `softmax`
/// closure — the shared budgeted attention both production and the tests route through, so the test's
/// call-counting proof exercises the same chunking the render uses. Production fixes the budget at
/// [`candle_gen::ATTN_SCORES_BUDGET`] and passes the f32-upcast softmax; the test drives a tiny budget
/// and a counting wrapper of that same softmax. Wan self- and cross-attention carry no mask, so `mask`
/// is always `None`.
fn sdpa_budgeted(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    budget: usize,
    softmax: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    candle_gen::sdpa_budgeted_bhsd(q, k, v, scale, None, softmax, budget)
}

thread_local! {
    /// SW-6137: the `sol_attention` engine option of the render running on this thread (see
    /// [`with_dit_sol_attention`]).
    static DIT_SOL_ATTENTION: std::cell::Cell<Option<candle_gen::SolConfig>> =
        const { std::cell::Cell::new(None) };
    /// SW-7440: explicit per-request scores-element chunk budget for BoundedAttention (see
    /// [`with_dit_attn_scores_budget`]).
    static DIT_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// SW-7440: run `f` with an explicit scores-element attention chunk budget on this thread,
/// restoring the previous budget on exit and unwind. `None` defers to `wan_self_attn_budget`.
pub fn with_dit_attn_scores_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIT_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let _restore = Restore(DIT_ATTN_SCORES_BUDGET.replace(budget));
    f()
}

/// SW-6137: run `f` (one render) with the `sol_attention` engine option set to `config` for every
/// inference DiT block's **self-attention** on this thread; restores the previous value on exit and
/// unwind. Inside, each block's self-attention runs in a
/// [`candle_gen::fused_attention::enter_sol_attention`] scope, so an eligible call takes the opt-in,
/// lossy Sol-Attn sparse kernel and anything else keeps FlashAttention / the budgeted path, counted in
/// `candle_gen::AttentionPathCounts::sol_refusals`. The text cross-attention, the UMT5 encoder, the
/// VAE, and composable training runs (`OpMode::Composable`) are outside the scope. `None` (the default) is off.
pub fn with_dit_sol_attention<T>(
    config: Option<candle_gen::SolConfig>,
    f: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<candle_gen::SolConfig>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIT_SOL_ATTENTION.set(self.0);
        }
    }
    let _restore = Restore(DIT_SOL_ATTENTION.replace(config));
    f()
}

/// The `sol_attention` option of the render on this thread.
pub fn dit_sol_attention() -> Option<candle_gen::SolConfig> {
    DIT_SOL_ATTENTION.get()
}

/// One block's self-attention, inside the Sol-Attn scope when the render asked for it.
/// Composable / training mode bypasses Sol-Attn entirely.
fn self_attention_scope<T>(f: impl FnOnce() -> T) -> T {
    if candle_gen::op_mode::is_composable_mode() {
        return f();
    }
    match DIT_SOL_ATTENTION.get() {
        Some(config) => candle_gen::with_sol_attention(config, f),
        None => f(),
    }
}

struct Attention {
    projection_pack: Option<FrozenProjectionPack>,
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    num_heads: usize,
    head_dim: usize,
    eps: f64,
}

impl Attention {
    fn base_weight_bytes(&self) -> u64 {
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.norm_q))
            .saturating_add(tensor_bytes(&self.norm_k))
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            projection_pack: None,
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            norm_q: self.norm_q.to_device(device)?,
            norm_k: self.norm_k.to_device(device)?,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            eps: self.eps,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.projection_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        self.norm_q = self.norm_q.to_device(&Device::Cpu)?;
        self.norm_k = self.norm_k.to_device(&Device::Cpu)?;
        Ok(())
    }
}

/// Request-scoped K/V heads for one block's cross-attention.  These depend only on the projected
/// text context, never on the noisy latent or timestep, so the denoise loop must reuse them.
pub(crate) struct PreparedBlockCrossKv {
    key: Option<Tensor>,
    value: Option<Tensor>,
    cache_id: u64,
    /// The negative prompt's K/V heads of this block and the declared rows, when the request runs
    /// NAG (SW-7522). Bound by [`Block::bind_cross_nag`].
    nag: Option<BlockCrossNag>,
}

/// One block's NAG operands: the negative prompt's K/V heads, prepared once like the positive ones.
struct BlockCrossNag {
    key: Tensor,
    value: Tensor,
    rows: Arc<WanCrossNagRows>,
}

/// The declared rows and resolved controls of every guided Wan text cross-attention of a request.
struct WanCrossNagRows {
    layout: NagLayout,
    config: NagConfig,
}

/// Normalized Attention Guidance on the Wan text cross-attention of one request (SW-7522): the
/// negative prompt's projected context ([`WanTransformer::embed_text`] of the expert that runs) and
/// the query rows. Only the [`NagSpan::target`] video rows are guided; [`NagSpan::shared`] rows
/// (pinned conditioning frames, VACE reference frames, packed source segments) keep the positive
/// result. Self-attention, the FFN and the time modulation never read the negative prompt.
#[derive(Clone)]
pub struct WanCrossNag {
    negative: Tensor,
    rows: Arc<WanCrossNagRows>,
}

impl WanCrossNag {
    /// Declare NAG for a positive context of `positive_rows` rows (the padded UMT5 caption):
    /// `negative` is the negative context projected by the same expert ([`WanTransformer::embed_text`]) and `queries` the DiT token rows.
    pub fn new(
        positive_rows: usize,
        negative: Tensor,
        queries: &[NagSpan],
        config: NagConfig,
    ) -> Result<Self> {
        let layout =
            gen_core_family::wan_nag::cross_layout(queries, positive_rows, negative.dim(1)?)
                .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
        Ok(Self {
            negative,
            rows: Arc::new(WanCrossNagRows { layout, config }),
        })
    }

    /// The declared layout, for tests and receipts.
    #[cfg(test)]
    pub(crate) fn layout(&self) -> &NagLayout {
        &self.rows.layout
    }
}

impl PreparedBlockCrossKv {
    /// Whether NAG is bound on this cache.
    #[cfg(test)]
    pub(crate) fn is_nag_bound(&self) -> bool {
        self.nag.is_some()
    }
}

impl Drop for PreparedBlockCrossKv {
    fn drop(&mut self) {
        // Drop the actual cache tensors before sampling the post-release allocator remnant.
        drop(self.key.take());
        drop(self.value.take());
        crate::sc20686_observer::release_cache(self.cache_id);
    }
}

/// Request-scoped cross-attention K/V heads for every base Wan block.
pub(crate) struct PreparedWanCrossKv {
    blocks: Vec<PreparedBlockCrossKv>,
    /// Retained projected context for deferred/streamed transformers (`SW-7440`), which project
    /// each block's cross-attention K/V on the fly inside the streamed window so off-window
    /// blocks hold neither weights nor cached K/V tensors.
    deferred_context: Option<Tensor>,
    /// The request's NAG, bound on every resident block already and on each streamed block as it
    /// loads (SW-7522).
    nag: Option<WanCrossNag>,
}

impl PreparedWanCrossKv {
    /// Bytes and shape metadata are derived from the live projected tensors, never from a request
    /// claim. The campaign observer uses this to account for the request-scoped cross-KV payload.
    pub(crate) fn evidence(&self) -> Option<(u64, String, String)> {
        if !crate::sc20686_observer::campaign_active() {
            return None;
        }
        #[cfg(test)]
        EVIDENCE_CONSTRUCTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut bytes = 0u64;
        let mut shapes = Vec::new();
        let mut dtypes = Vec::new();
        for block in &self.blocks {
            for tensor in [block.key.as_ref(), block.value.as_ref()]
                .into_iter()
                .flatten()
            {
                bytes = bytes.saturating_add(
                    (tensor.elem_count() as u64)
                        .saturating_mul(tensor.dtype().size_in_bytes() as u64),
                );
                shapes.push(format!("{:?}", tensor.dims()));
                dtypes.push(format!("{:?}", tensor.dtype()));
            }
        }
        Some((bytes, shapes.join(";"), dtypes.join(";")))
    }
}

#[cfg(test)]
static EVIDENCE_CONSTRUCTIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static RETAINED_BYTE_ACCOUNTINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
static CROSS_KV_PREPARATION_PAIRS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
static CROSS_KV_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn lock_cross_kv_probe() -> std::sync::MutexGuard<'static, ()> {
    candle_gen::lock_recover(&CROSS_KV_PROBE_LOCK)
}

#[cfg(test)]
pub(crate) fn reset_cross_kv_preparation_pairs() {
    CROSS_KV_PREPARATION_PAIRS.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn cross_kv_preparation_pairs() -> usize {
    CROSS_KV_PREPARATION_PAIRS.load(std::sync::atomic::Ordering::Relaxed)
}

impl Attention {
    /// Build this attention's projections + qk-norms from `src` — the dense (`WeightSrc::Dense`) and
    /// native-GGUF k-quant (`WeightSrc::Gguf`, sc-12735) paths share this ONE builder, so the resident-
    /// QTensor path reads the identical projection set the dense/packed path does. On the dense arm each
    /// `qlinear` is `QLinear::linear_detect` (packed-detecting, unchanged); on the GGUF arm it is a
    /// resident k-quant QTensor. The qk-norms are dense sidecars either way.
    fn build(cfg: &TransformerConfig, src: WeightSrc) -> Result<Self> {
        let inner = cfg.dim;
        Ok(Self {
            projection_pack: None,
            to_q: src.qlinear(cfg.dim, inner, "to_q", true)?,
            to_k: src.qlinear(cfg.dim, inner, "to_k", true)?,
            to_v: src.qlinear(cfg.dim, inner, "to_v", true)?,
            to_out: src.qlinear(inner, cfg.dim, "to_out.0", true)?,
            norm_q: src.get(inner, "norm_q.weight")?,
            norm_k: src.get(inner, "norm_k.weight")?,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            eps: cfg.eps,
        })
    }

    fn prepare_training(&mut self, self_attention: bool) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        self.projection_pack = if self_attention {
            FrozenProjectionPack::prepare_adapt(&mut [
                &mut self.to_q,
                &mut self.to_k,
                &mut self.to_v,
            ])?
        } else {
            FrozenProjectionPack::prepare_adapt(&mut [&mut self.to_k, &mut self.to_v])?
        };
        Ok(())
    }

    fn visit_adapt_lora_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.to_q"), &mut self.to_q)?;
        f(&format!("{prefix}.to_k"), &mut self.to_k)?;
        f(&format!("{prefix}.to_v"), &mut self.to_v)?;
        f(&format!("{prefix}.to_out.0"), &mut self.to_out)?;
        Ok(())
    }

    #[cfg(test)]
    fn all_projections_packed(&self) -> bool {
        self.to_q.is_packed()
            && self.to_k.is_packed()
            && self.to_v.is_packed()
            && self.to_out.is_packed()
    }

    /// Visit this attention's four adaptable projections (`{prefix}.{to_q,to_k,to_v,to_out.0}`) for the
    /// additive-adapter walk (sc-10094).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.to_q"), &mut self.to_q)?;
        f(&format!("{prefix}.to_k"), &mut self.to_k)?;
        f(&format!("{prefix}.to_v"), &mut self.to_v)?;
        f(&format!("{prefix}.to_out.0"), &mut self.to_out)?;
        Ok(())
    }

    /// Project a step-invariant cross-attention source into K/V heads once per request conditioning
    /// payload.  The resulting tensors remain owned by the caller's request scope.
    fn prepare_kv_impl(
        &self,
        context: &Tensor,
        observe_cross_attention: bool,
    ) -> Result<PreparedBlockCrossKv> {
        let observe_cross_attention = observe_cross_attention
            && !candle_gen::op_mode::is_composable_mode()
            && crate::sc20686_observer::campaign_active();
        let measured = observe_cross_attention.then(std::time::Instant::now);
        let (b, s_kv, _) = context.dims3()?;
        if observe_cross_attention {
            crate::sc20686_observer::bind_cross_kv_geometry(
                0,
                self.num_heads as u32,
                self.head_dim as u32,
                0,
                s_kv as u64,
                format!("{:?}", context.dtype()),
            );
        }
        let k = rms(&self.to_k.forward(context)?, &self.norm_k, self.eps)?;
        let v = self.to_v.forward(context)?;
        let to_heads = |t: &Tensor| -> Result<Tensor> {
            t.reshape((b, s_kv, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let key = to_heads(&k)?;
        let value = to_heads(&v)?;
        let cache_id = if observe_cross_attention {
            #[cfg(test)]
            RETAINED_BYTE_ACCOUNTINGS.with(|count| count.set(count.get() + 1));
            let retained_bytes = [&key, &value].iter().fold(0u64, |bytes, tensor| {
                bytes.saturating_add(
                    (tensor.elem_count() as u64)
                        .saturating_mul(tensor.dtype().size_in_bytes() as u64),
                )
            });
            let candidate_bytes = crate::sc20686_observer::checked_packed_group_affine_kv_bytes(
                b as u64,
                self.num_heads as u64,
                s_kv as u64,
                self.head_dim as u64,
                32,
            )
            .ok_or_else(|| {
                candle_gen::candle_core::Error::Msg(
                    "SC-20686 packed group-affine projection overflow".into(),
                )
            })?;
            // Only the product cross-attention projection can prove real-weight evidence. The
            // compatibility/self-attention path below is deliberately observer-inert.
            crate::sc20686_observer::confirm_real_weight_projection();
            crate::sc20686_observer::register_cache(
                retained_bytes,
                candidate_bytes,
                measured.expect("observed projection has a start time"),
            )
        } else {
            0
        };
        Ok(PreparedBlockCrossKv {
            key: Some(key),
            value: Some(value),
            cache_id,
            nag: None,
        })
    }

    fn prepare_kv(&self, context: &Tensor) -> Result<PreparedBlockCrossKv> {
        self.prepare_kv_impl(context, true)
    }

    /// Project the NAG negative context into this attention's K/V heads, unobserved.
    fn prepare_nag(&self, nag: &WanCrossNag) -> Result<BlockCrossNag> {
        let mut negative = self.prepare_kv_impl(&nag.negative, false)?;
        Ok(BlockCrossNag {
            key: negative.key.take().expect("fresh negative key"),
            value: negative.value.take().expect("fresh negative value"),
            rows: nag.rows.clone(),
        })
    }

    /// The text cross-attention under NAG: one q over the positive keys followed by the negative
    /// keys, guided by the shared op on the declared target rows (SW-7522).
    fn attend_cross_nag(
        &self,
        q: &Tensor,
        key: &Tensor,
        value: &Tensor,
        nag: &BlockCrossNag,
    ) -> Result<Tensor> {
        use candle_gen::attention::{
            attend_nag, attention_budget_from_usize, AttnInputs, AttnPolicy,
        };
        let k = Tensor::cat(&[key, &nag.key.to_dtype(key.dtype())?], 2)?;
        let v = Tensor::cat(&[value, &nag.value.to_dtype(value.dtype())?], 2)?;
        let mut policy =
            AttnPolicy::dense().with_budget(attention_budget_from_usize(wan_self_attn_budget()));
        policy.scale =
            candle_gen::gen_core::attention::AttnScale::Explicit((self.head_dim as f32).powf(-0.5));
        let inputs = AttnInputs::new(q, &k, &v).with_nag(candle_gen::gen_core::nag::AttnNag {
            layout: &nag.rows.layout,
            config: &nag.rows.config,
        });
        attend_nag("wan", inputs, policy)
            .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
    }

    /// `hidden`: `[B, S, dim]`; `kv`: preprojected K/V heads. RoPE is applied only when
    /// `cos`/`sin` are given (self-attention).
    fn forward_prepared_impl(
        &self,
        hidden: &Tensor,
        kv: &PreparedBlockCrossKv,
        rope: Option<(&Tensor, &Tensor)>,
        observe_cross_attention: bool,
    ) -> Result<Tensor> {
        let observe_cross_attention = observe_cross_attention
            && !candle_gen::op_mode::is_composable_mode()
            && crate::sc20686_observer::campaign_active();
        let measured = observe_cross_attention.then(std::time::Instant::now);
        let (b, s, _) = hidden.dims3()?;
        if observe_cross_attention {
            crate::sc20686_observer::bind_cross_kv_geometry(
                0,
                self.num_heads as u32,
                self.head_dim as u32,
                s as u64,
                0,
                format!("{:?}", hidden.dtype()),
            );
        }
        let q = rms(&self.to_q.forward(hidden)?, &self.norm_q, self.eps)?;
        let to_heads = |t: &Tensor| -> Result<Tensor> {
            t.reshape((b, s, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let mut q = to_heads(&q)?; // [B,H,S,d]
        let mut k = kv.key.as_ref().expect("live prepared key").clone();
        if let Some((cos, sin)) = rope {
            q = apply_rope(&q, cos, sin)?;
            k = apply_rope(&k, cos, sin)?;
        }
        let scale = (self.head_dim as f64).powf(-0.5);
        let allocator_window = observe_cross_attention
            .then(crate::sc20686_observer::begin_active_allocator_window)
            .flatten();
        let value = kv.value.as_ref().expect("live prepared value");
        let out = match (&kv.nag, rope) {
            (Some(nag), None) => self.attend_cross_nag(&q, &k, value, nag)?,
            (Some(_), Some(_)) => {
                return Err(candle_gen::candle_core::Error::Msg(
                    "wan NAG reached a self-attention; only the text cross-attention is guided"
                        .into(),
                ))
            }
            (None, _) => sdpa(&q, &k, value, scale)?,
        }; // [B,H,S,d]
        let allocator = crate::sc20686_observer::finish_active_allocator_window(allocator_window);
        if observe_cross_attention {
            crate::sc20686_observer::record_cache_read(
                kv.cache_id,
                allocator,
                measured.expect("observed read has a start time"),
            );
        }
        let out = out
            .transpose(1, 2)?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.to_out.forward(&out)
    }

    fn forward_prepared(
        &self,
        hidden: &Tensor,
        kv: &PreparedBlockCrossKv,
        rope: Option<(&Tensor, &Tensor)>,
    ) -> Result<Tensor> {
        self.forward_prepared_impl(hidden, kv, rope, true)
    }

    /// Direct attention over `hidden` and `context` (self-attention, training cross-attention, and
    /// one-off callers). Request inference render paths use [`Self::prepare_kv`] outside the step
    /// loop for cross-attention instead.
    fn forward(
        &self,
        hidden: &Tensor,
        context: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
    ) -> Result<Tensor> {
        let Some(pack) = &self.projection_pack else {
            let kv = self.prepare_kv_impl(context, false)?;
            return self.forward_prepared_impl(hidden, &kv, rope, false);
        };
        let (b, s, _) = hidden.dims3()?;
        let s_kv = context.dim(1)?;
        let (q, k, v) = if pack.widths().len() == 3 {
            if hidden.id() != context.id() {
                candle_gen::candle_core::bail!(
                    "Wan self-attention pack requires identical Q/K/V input"
                );
            }
            let values = pack.forward_adapt(hidden, &[&self.to_q, &self.to_k, &self.to_v])?;
            candle_gen::train::profile::cohort_reuse("wan:actual-frozen-projection-pack");
            (values[0].clone(), values[1].clone(), values[2].clone())
        } else {
            let values = pack.forward_adapt(context, &[&self.to_k, &self.to_v])?;
            candle_gen::train::profile::cohort_reuse("wan:actual-frozen-projection-pack");
            (
                self.to_q.forward(hidden)?,
                values[0].clone(),
                values[1].clone(),
            )
        };
        let q = rms(&q, &self.norm_q, self.eps)?;
        let k = rms(&k, &self.norm_k, self.eps)?;
        let to_heads = |t: &Tensor, len: usize| -> Result<Tensor> {
            t.reshape((b, len, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let mut q = to_heads(&q, s)?; // [B,H,S,d]
        let mut k = to_heads(&k, s_kv)?;
        let v = to_heads(&v, s_kv)?;
        if let Some((cos, sin)) = rope {
            q = apply_rope(&q, cos, sin)?;
            k = apply_rope(&k, cos, sin)?;
        }
        let scale = (self.head_dim as f64).powf(-0.5);
        let out = sdpa(&q, &k, &v, scale)?; // [B,H,S,d]
        let out = out
            .transpose(1, 2)?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.to_out.forward(&out)
    }
}

struct Ffn {
    proj: QLinear, // net.0.proj
    out: QLinear,  // net.2
}

impl Ffn {
    /// Build the FFN's two projections from `src` (dense or native-GGUF k-quant, sc-12735) — one builder
    /// for both paths.
    fn build(cfg: &TransformerConfig, src: WeightSrc) -> Result<Self> {
        Ok(Self {
            proj: src.qlinear(cfg.dim, cfg.ffn_dim, "net.0.proj", true)?,
            out: src.qlinear(cfg.ffn_dim, cfg.dim, "net.2", true)?,
        })
    }

    #[cfg(test)]
    fn all_projections_packed(&self) -> bool {
        self.proj.is_packed() && self.out.is_packed()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        __model_proof_output!(self
            .out
            .forward(&__model_proof_output!(self.proj.forward(x))?.gelu()?))
    }

    /// Visit the FFN's two adaptable projections (`{prefix}.net.0.proj`, `{prefix}.net.2`) for the
    /// additive-adapter walk (sc-10094).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.net.0.proj"), &mut self.proj)?;
        f(&format!("{prefix}.net.2"), &mut self.out)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.proj
            .base_weight_bytes()
            .saturating_add(self.out.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            proj: self.proj.copy_base_to_device(device)?,
            out: self.out.copy_base_to_device(device)?,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.proj.offload_frozen_base_to_host()?;
        self.out.offload_frozen_base_to_host()?;
        Ok(())
    }
}

pub(crate) struct Block {
    scale_shift_table: Tensor, // [1,6,dim] f32
    attn1: Attention,
    norm2_w: Tensor, // affine cross-attn norm
    norm2_b: Tensor,
    attn2: Attention,
    ffn: Ffn,
    eps: f64,
}

impl SwappableBlock for Block {
    fn base_weight_bytes(&self) -> u64 {
        tensor_bytes(&self.scale_shift_table)
            .saturating_add(self.attn1.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.norm2_w))
            .saturating_add(tensor_bytes(&self.norm2_b))
            .saturating_add(self.attn2.base_weight_bytes())
            .saturating_add(self.ffn.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        Ok(Self {
            scale_shift_table: self.scale_shift_table.to_device(device)?,
            attn1: self.attn1.stage_to_device(device)?,
            norm2_w: self.norm2_w.to_device(device)?,
            norm2_b: self.norm2_b.to_device(device)?,
            attn2: self.attn2.stage_to_device(device)?,
            ffn: self.ffn.stage_to_device(device)?,
            eps: self.eps,
        })
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        self.scale_shift_table = self.scale_shift_table.to_device(&Device::Cpu)?;
        self.attn1.offload_base_to_host()?;
        self.norm2_w = self.norm2_w.to_device(&Device::Cpu)?;
        self.norm2_b = self.norm2_b.to_device(&Device::Cpu)?;
        self.attn2.offload_base_to_host()?;
        self.ffn.offload_base_to_host()?;
        Ok(())
    }
}

impl Block {
    /// Dense (or MLX-packed) block loader — the unchanged path (used by the VACE model, `vace.rs`, and the
    /// inference DiT's snapshot/packed tiers). Delegates to [`Self::build`] with a dense [`WeightSrc`], so
    /// its behavior is byte-identical to before.
    pub(crate) fn new(cfg: &TransformerConfig, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, WeightSrc::dense(vb))
    }

    #[cfg(test)]
    pub(crate) fn all_projections_packed(&self) -> bool {
        self.attn1.all_projections_packed()
            && self.attn2.all_projections_packed()
            && self.ffn.all_projections_packed()
    }

    /// Build a block from `src` — the ONE builder the dense/MLX-packed path (`WeightSrc::Dense`) and the
    /// native-GGUF k-quant path (`WeightSrc::Gguf`, sc-12735) share, so the resident-QTensor DiT reads the
    /// identical block structure. The `scale_shift_table` / `norm2` / qk-norms are dense sidecars either
    /// way; the attention/FFN projections route through [`WeightSrc::qlinear`].
    fn build(cfg: &TransformerConfig, src: WeightSrc) -> Result<Self> {
        Ok(Self {
            scale_shift_table: src
                .get((1, 6, cfg.dim), "scale_shift_table")?
                .to_dtype(DType::F32)?,
            attn1: Attention::build(cfg, src.pp("attn1"))?,
            norm2_w: src.get(cfg.dim, "norm2.weight")?.to_dtype(DType::F32)?,
            norm2_b: src.get(cfg.dim, "norm2.bias")?.to_dtype(DType::F32)?,
            attn2: Attention::build(cfg, src.pp("attn2"))?,
            ffn: Ffn::build(cfg, src.pp("ffn"))?,
            eps: cfg.eps,
        })
    }

    pub(crate) fn prepare_cross_kv(&self, context: &Tensor) -> Result<PreparedBlockCrossKv> {
        #[cfg(test)]
        CROSS_KV_PREPARATION_PAIRS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.attn2.prepare_kv(context)
    }

    /// Bind the request's NAG onto this block's prepared text K/V (SW-7522).
    pub(crate) fn bind_cross_nag(
        &self,
        kv: &mut PreparedBlockCrossKv,
        nag: &WanCrossNag,
    ) -> Result<()> {
        kv.nag = Some(self.attn2.prepare_nag(nag)?);
        Ok(())
    }

    /// This block's text cross-attention alone over a prepared (possibly NAG-bound) cache, for the
    /// row-level NAG proofs of the stacks built on [`Block`].
    #[cfg(test)]
    pub(crate) fn text_cross_attention(
        &self,
        hidden: &Tensor,
        kv: &PreparedBlockCrossKv,
    ) -> Result<Tensor> {
        self.attn2.forward_prepared(hidden, kv, None)
    }

    /// [`Self::prepare_cross_kv`] with the request's NAG bound, for a block that loads inside a
    /// streamed window.
    pub(crate) fn prepare_cross_kv_nag(
        &self,
        context: &Tensor,
        nag: Option<&WanCrossNag>,
    ) -> Result<PreparedBlockCrossKv> {
        let mut kv = self.prepare_cross_kv(context)?;
        if let Some(nag) = nag {
            self.bind_cross_nag(&mut kv, nag)?;
        }
        Ok(kv)
    }

    fn forward_impl(
        &self,
        hidden: &Tensor,
        temb6: &Tensor,
        cross: impl FnOnce(&Tensor) -> Result<Tensor>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let dt = hidden.dtype();
        // mods: scale_shift_table[1,6,dim] + temb6[B,6,dim] → 6 × [B,1,dim] (f32).
        let table = if temb6.rank() == 4 {
            self.scale_shift_table.unsqueeze(1)?
        } else {
            self.scale_shift_table.clone()
        };
        let mods = table.broadcast_add(temb6)?;
        let modulation_axis = if mods.rank() == 4 { 2 } else { 1 };
        let m = |i: usize| -> Result<Tensor> {
            let value = mods.narrow(modulation_axis, i, 1)?;
            if modulation_axis == 2 {
                value.squeeze(2)
            } else {
                Ok(value)
            }
        };
        let (shift_msa, scale_msa, gate_msa) = (m(0)?, m(1)?, m(2)?);
        let (c_shift, c_scale, c_gate) = (m(3)?, m(4)?, m(5)?);

        let hf = hidden.to_dtype(DType::F32)?;
        // 1. self-attention
        let n = wan_adaln(&hf, self.eps, &scale_msa, &shift_msa, dt)?;
        let a = self_attention_scope(|| self.attn1.forward(&n, &n, Some((cos, sin))))?;
        let hf = (hf + a.to_dtype(DType::F32)?.broadcast_mul(&gate_msa)?)?;

        // 2. cross-attention (affine norm2, ungated)
        let n = __model_proof_output!(__model_proof_output!(
            ln_no_affine(&hf, self.eps)?.broadcast_mul(&self.norm2_w)
        )?
        .broadcast_add(&self.norm2_b))?
        .to_dtype(dt)?;
        let a = cross(&n)?;
        let hf = (hf + a.to_dtype(DType::F32)?)?;

        // 3. feed-forward
        let n = wan_adaln(&hf, self.eps, &c_scale, &c_shift, dt)?;
        let f = self.ffn.forward(&n)?;
        let hf = (hf + f.to_dtype(DType::F32)?.broadcast_mul(&c_gate)?)?;
        hf.to_dtype(dt)
    }

    /// `hidden`: `[B,S,dim]` (bf16); `temb6`: `[B,6,dim]` (f32); `cross_kv`: request-scoped
    /// prepared text K/V for this block.
    pub(crate) fn forward_prepared(
        &self,
        hidden: &Tensor,
        temb6: &Tensor,
        cross_kv: &PreparedBlockCrossKv,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(
            hidden,
            temb6,
            |n| self.attn2.forward_prepared(n, cross_kv, None),
            cos,
            sin,
        )
    }

    /// `hidden`: `[B,S,dim]`; `temb6`: `[B,6,dim]` (f32); `context`: projected text context `[B,S_kv,dim]`.
    /// Evaluates cross-attention K/V directly through `attn2.to_k` / `attn2.to_v` (or its frozen
    /// projection pack) so trainable cross-attention adapters remain on the autograd tape.
    pub(crate) fn forward_with_context(
        &self,
        hidden: &Tensor,
        temb6: &Tensor,
        context: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(
            hidden,
            temb6,
            |n| self.attn2.forward(n, context, None),
            cos,
            sin,
        )
    }

    /// Visit this block's adaptable projections (`{prefix}.attn1/attn2.*`, `{prefix}.ffn.*`) for the
    /// additive-adapter walk (sc-10094).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        self.attn1
            .visit_adaptable_mut(&format!("{prefix}.attn1"), f)?;
        self.attn2
            .visit_adaptable_mut(&format!("{prefix}.attn2"), f)?;
        self.ffn.visit_adaptable_mut(&format!("{prefix}.ffn"), f)?;
        Ok(())
    }
}

/// Build the `[B, freq_dim]` sinusoidal timestep embedding (diffusers `Timesteps`,
/// `flip_sin_to_cos=True`, `downscale_freq_shift=0`): `[cos(t·ω) | sin(t·ω)]`.
pub(crate) fn timestep_sinusoid(t: f64, freq_dim: usize, b: usize, dev: &Device) -> Result<Tensor> {
    let half = freq_dim / 2;
    let mut row = vec![0f32; freq_dim];
    for i in 0..half {
        let freq = (-(10000f64.ln()) * i as f64 / half as f64).exp();
        let ang = t * freq;
        row[i] = ang.cos() as f32;
        row[half + i] = ang.sin() as f32;
    }
    let one = Tensor::from_vec(row, (1, freq_dim), dev)?;
    if b == 1 {
        Ok(one)
    } else {
        Ok(one.broadcast_as((b, freq_dim))?.contiguous()?)
    }
}

/// Vectorized timestep embedding for TI2V mask blending. `timesteps` is `[B,L]`; the result is
/// `[B,L,freq_dim]`, so pinned tokens can carry timestep zero independently of generated tokens.
fn timestep_sinusoid_tokens(timesteps: &Tensor, freq_dim: usize, _dev: &Device) -> Result<Tensor> {
    let (b, l) = timesteps.dims2()?;
    let flat = timesteps.reshape((b * l,))?;
    candle_gen::timestep::timestep_sincos(&flat, freq_dim, 10_000.0, 0.0)?.reshape((b, l, freq_dim))
}

struct WanDeferredBlockStream {
    blocks_vb: VarBuilder<'static>,
    window: usize,
    cancel: CancelFlag,
}

pub struct WanTransformer {
    patch_w: Tensor, // [dim,48,p_h,p_w]
    patch_b: Tensor, // [1,dim,1,1]
    text_l1: QLinear,
    text_l2: QLinear,
    time_l1: QLinear,
    time_l2: QLinear,
    time_proj: QLinear,
    blocks: Vec<Block>,
    block_stream: Option<WanDeferredBlockStream>,
    norm_out_eps: f64,
    proj_out: QLinear,
    scale_shift_table: Tensor, // [1,2,dim] f32
    cfg: TransformerConfig,
    device: Device,
    dtype: DType,
    /// When set, the block stack drains the CUDA stream (`device.synchronize()`) after **each** DiT
    /// block during the denoise forward. Off (fully async) by default — the resident render never sets
    /// it. The **sequential-offload** render (sc-12733) sets it on each staged expert: that path frees
    /// the ~21 GB UMT5 encoder and the inactive expert into candle's in-process cudarc caching pool
    /// (which never returns pages to the driver) and then reuses that churned pool for the next expert's
    /// weights + the full-res denoise activations. Left fully async, the deep unsynced kernel pipeline
    /// racing against that pool's free→realloc **deterministically faults with a CUDA illegal-memory
    /// access at the A14B 720p geometry** (S ≈ 75 600 tokens) — a hard exit, no Rust panic — right at the
    /// high→low expert-swap boundary; the resident co-resident pool (nothing freed mid-render) never
    /// trips it, and small geometries stay under the collision size. Draining per block bounds the
    /// in-flight set so the reuse is ordered. Numerically inert: `synchronize()` changes only ordering,
    /// never a value (sc-12768).
    bounded_offload: bool,
    prepared_context_ids: Vec<TensorId>,
    streamed_blocks: Option<StreamedWanBlocks>,
}

struct StreamedWanBlocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    files: Vec<std::path::PathBuf>,
    dtype: DType,
    window_size: usize,
}

impl WanTransformer {
    /// Build the DiT from a dense (or MLX-packed) [`VarBuilder`] — the unchanged path (the
    /// `Wan-AI/*-Diffusers` snapshot and the `SceneWorks/*-mlx` packed tiers). Delegates to the shared
    /// `build` with a dense `WeightSrc`, so its behavior is byte-identical to before.
    pub fn new(cfg: &TransformerConfig, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, WeightSrc::dense(vb))
    }

    /// Build the DiT with **deferred block materialization** (`SW-7440`, BoundedTransformerResidency):
    /// embeds, time/text projections, and the output head stay resident while `blocks.*` stay
    /// host-backed behind `vb` and stream `window` blocks at a time onto `device` via
    /// [`candle_gen::block_stack::run_streamed`].
    pub fn new_deferred(
        cfg: &TransformerConfig,
        vb: VarBuilder<'static>,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<Self> {
        if window == 0 {
            return Err(candle_gen::candle_core::Error::Msg(
                "wan transformer block-stream window must be >= 1".into(),
            ));
        }
        let blocks_vb = vb.pp("blocks");
        let src = WeightSrc::dense(vb);
        let (pt, ph, pw) = cfg.patch;
        let pw_full = src.get(
            (cfg.dim, cfg.in_channels, pt, ph, pw),
            "patch_embedding.weight",
        )?;
        let patch_w = pw_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let patch_b = src
            .get(cfg.dim, "patch_embedding.bias")?
            .reshape((1, cfg.dim, 1, 1))?;

        let ce = src.pp("condition_embedder");
        let text_l1 = ce.qlinear(cfg.text_dim, cfg.dim, "text_embedder.linear_1", true)?;
        let text_l2 = ce.qlinear(cfg.dim, cfg.dim, "text_embedder.linear_2", true)?;
        let time_l1 = ce.qlinear(cfg.freq_dim, cfg.dim, "time_embedder.linear_1", true)?;
        let time_l2 = ce.qlinear(cfg.dim, cfg.dim, "time_embedder.linear_2", true)?;
        let time_proj = ce.qlinear(cfg.dim, 6 * cfg.dim, "time_proj", true)?;

        let proj_out = src.qlinear(cfg.dim, cfg.out_channels * pt * ph * pw, "proj_out", true)?;
        let scale_shift_table = src
            .get((1, 2, cfg.dim), "scale_shift_table")?
            .to_dtype(DType::F32)?;

        Ok(Self {
            patch_w,
            patch_b,
            text_l1,
            text_l2,
            time_l1,
            time_l2,
            time_proj,
            blocks: Vec::new(),
            block_stream: Some(WanDeferredBlockStream {
                blocks_vb,
                window,
                cancel,
            }),
            norm_out_eps: cfg.eps,
            proj_out,
            scale_shift_table,
            cfg: *cfg,
            device: src.device(),
            dtype: src.dtype(),
            bounded_offload: false,
            prepared_context_ids: Vec::new(),
            streamed_blocks: None,
        })
    }

    /// Declarative [`BlockStackLayout`] for this Wan transformer (`SW-7440`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "wan_dit",
            BlockGroupLayout::new(
                "blocks",
                "blocks.",
                BlockGroupKind::CrossAttention,
                self.cfg.num_layers,
            )
            .with_streamable(true),
        )
    }

    /// Build a block-streamed Wan DiT backed by [`candle_gen::block_stack::CandleBlockStack`].
    pub fn new_streamed(
        cfg: &TransformerConfig,
        files: Vec<std::path::PathBuf>,
        dtype: DType,
        device: &Device,
        window_size: usize,
    ) -> candle_gen::Result<Self> {
        let layout = candle_gen::block_stack::BlockStackLayout::single_group(
            "wan_dit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "blocks",
                "blocks.",
                candle_gen::block_stack::BlockGroupKind::SingleStream,
                cfg.num_layers,
            )
            .with_streamable(true),
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        let vb = candle_gen::mmap_var_builder(&files, dtype, device)?;
        let src = WeightSrc::dense(vb);
        let (pt, ph, pw) = cfg.patch;
        let pw_full = src.get(
            (cfg.dim, cfg.in_channels, pt, ph, pw),
            "patch_embedding.weight",
        )?;
        let patch_w = pw_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
        let patch_b = src
            .get(cfg.dim, "patch_embedding.bias")?
            .reshape((1, cfg.dim, 1, 1))?;
        let ce = src.pp("condition_embedder");
        let text_l1 = ce.qlinear(cfg.text_dim, cfg.dim, "text_embedder.linear_1", true)?;
        let text_l2 = ce.qlinear(cfg.dim, cfg.dim, "text_embedder.linear_2", true)?;
        let time_l1 = ce.qlinear(cfg.freq_dim, cfg.dim, "time_embedder.linear_1", true)?;
        let time_l2 = ce.qlinear(cfg.dim, cfg.dim, "time_embedder.linear_2", true)?;
        let time_proj = ce.qlinear(cfg.dim, 6 * cfg.dim, "time_proj", true)?;
        let proj_out = src.qlinear(cfg.dim, cfg.out_channels * pt * ph * pw, "proj_out", true)?;
        let scale_shift_table = src
            .get((1, 2, cfg.dim), "scale_shift_table")?
            .to_dtype(DType::F32)?;
        Ok(Self {
            patch_w,
            patch_b,
            text_l1,
            text_l2,
            time_l1,
            time_l2,
            time_proj,
            blocks: Vec::new(),
            block_stream: None,
            norm_out_eps: cfg.eps,
            proj_out,
            scale_shift_table,
            cfg: *cfg,
            device: device.clone(),
            dtype,
            bounded_offload: false,
            prepared_context_ids: Vec::new(),
            streamed_blocks: Some(StreamedWanBlocks {
                stack,
                files,
                dtype,
                window_size: window_size.max(1),
            }),
        })
    }
    /// Build the DiT from a **native-GGUF k-quant** source ([`GgufDit`], sc-12735) — the Linears are held
    /// as resident `Q4_K` [`QTensor`]s that dequantize per-matmul (ComfyUI-GGUF parity), the dense sidecars
    /// are the GGUF's F16/F32 blocks. Shares [`Self::build`] with [`Self::new`], so the resident-QTensor DiT
    /// reads the identical structure the dense/packed path does; the result reports [`Self::is_packed`].
    pub(crate) fn from_gguf(cfg: &TransformerConfig, dit: &GgufDit) -> Result<Self> {
        Self::build(cfg, WeightSrc::gguf(dit))
    }

    /// The ONE DiT builder shared by [`Self::new`] (dense / MLX-packed) and [`Self::from_gguf`] (native
    /// GGUF k-quant, sc-12735). Every projection routes through [`WeightSrc::qlinear`] and every dense
    /// sidecar through [`WeightSrc::get`], so the two load paths can never drift in shape/key handling —
    /// the dense arm forwards to the exact `VarBuilder`/`QLinear::linear_detect` calls as before.
    fn build(cfg: &TransformerConfig, src: WeightSrc) -> Result<Self> {
        let (pt, ph, pw) = cfg.patch;
        // patch_embedding is a Conv3d (1,2,2); temporal kernel 1 → squeeze to a per-frame conv2d.
        let pw_full = src.get(
            (cfg.dim, cfg.in_channels, pt, ph, pw),
            "patch_embedding.weight",
        )?;
        let patch_w = pw_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?; // [dim,48,ph,pw]
        let patch_b = src
            .get(cfg.dim, "patch_embedding.bias")?
            .reshape((1, cfg.dim, 1, 1))?;

        let ce = src.pp("condition_embedder");
        let text_l1 = ce.qlinear(cfg.text_dim, cfg.dim, "text_embedder.linear_1", true)?;
        let text_l2 = ce.qlinear(cfg.dim, cfg.dim, "text_embedder.linear_2", true)?;
        let time_l1 = ce.qlinear(cfg.freq_dim, cfg.dim, "time_embedder.linear_1", true)?;
        let time_l2 = ce.qlinear(cfg.dim, cfg.dim, "time_embedder.linear_2", true)?;
        let time_proj = ce.qlinear(cfg.dim, 6 * cfg.dim, "time_proj", true)?;

        let blocks_src = src.pp("blocks");
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::build(cfg, blocks_src.pp(i))?);
        }

        let proj_out = src.qlinear(cfg.dim, cfg.out_channels * pt * ph * pw, "proj_out", true)?;
        let scale_shift_table = src
            .get((1, 2, cfg.dim), "scale_shift_table")?
            .to_dtype(DType::F32)?;

        Ok(Self {
            patch_w,
            patch_b,
            text_l1,
            text_l2,
            time_l1,
            time_l2,
            time_proj,
            blocks,
            block_stream: None,
            norm_out_eps: cfg.eps,
            proj_out,
            scale_shift_table,
            cfg: *cfg,
            device: src.device(),
            dtype: src.dtype(),
            bounded_offload: false,
            prepared_context_ids: Vec::new(),
            streamed_blocks: None,
        })
    }

    pub fn prepare_training(&mut self) -> Result<()> {
        for block in &mut self.blocks {
            block.attn1.prepare_training(true)?;
            block.attn2.prepare_training(false)?;
        }
        Ok(())
    }

    /// Each expert prepares its own caption projection: their frozen text embedders differ.
    pub fn prepare_training_context(&mut self, prompt_embeds: &Tensor) -> Result<Tensor> {
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(prompt_embeds.clone());
        }
        let context = self.embed_text(prompt_embeds)?;
        self.prepared_context_ids.push(context.id());
        Ok(context)
    }

    /// Enable per-block CUDA-stream draining for the **sequential-offload** denoise (sc-12768). The
    /// resident render leaves this off (fully async); the staged A14B render sets it on each expert
    /// right after loading it, before the denoise forward — draining the stream after each DiT block so
    /// the deep async pipeline cannot race candle's churned cudarc caching pool (the TE + inactive-expert
    /// frees that path reuses), which otherwise faults with a CUDA illegal-memory access at the 720p
    /// A14B geometry. Ordering-only, so it never changes a denoised value.
    pub fn set_bounded_offload(&mut self, on: bool) {
        self.bounded_offload = on;
    }

    /// Project UMT5 prompt embeds `[B,S,4096]` → cross-attn context `[B,S,dim]` (constant across the
    /// denoise loop). `gelu_tanh` between the two linears (PixArtAlphaTextProjection).
    pub fn embed_text(&self, prompt_embeds: &Tensor) -> Result<Tensor> {
        if self.prepared_context_ids.contains(&prompt_embeds.id()) {
            candle_gen::train::profile::cohort_reuse("wan:expert-owned-caption-storage-hit");
            return Ok(prompt_embeds.clone());
        }
        let x = prompt_embeds.to_dtype(self.dtype)?;
        __model_proof_output!(self
            .text_l2
            .forward(&__model_proof_output!(self.text_l1.forward(&x))?.gelu()?))
    }

    /// Prepare all step-invariant text cross-attention K/V heads for one projected conditioning
    /// payload. The returned cache is intentionally request-scoped: callers create it after the DiT
    /// loads and retain it only for the matching denoise branch.
    pub(crate) fn prepare_cross_kv(&self, context: &Tensor) -> Result<PreparedWanCrossKv> {
        if let Some((s_kv, dtype)) = crate::sc20686_observer::campaign_evidence(|| {
            let (_, s_kv, _) = context.dims3()?;
            Ok::<_, candle_gen::candle_core::Error>((s_kv, format!("{:?}", context.dtype())))
        })
        .transpose()?
        {
            crate::sc20686_observer::bind_cross_kv_geometry(
                self.cfg.num_layers as u32,
                0,
                0,
                0,
                s_kv as u64,
                dtype,
            );
        }
        if self.block_stream.is_some() {
            return Ok(PreparedWanCrossKv {
                blocks: Vec::new(),
                deferred_context: Some(context.clone()),
                nag: None,
            });
        }
        Ok(PreparedWanCrossKv {
            blocks: self
                .blocks
                .iter()
                .map(|block| block.prepare_cross_kv(context))
                .collect::<Result<Vec<_>>>()?,
            deferred_context: None,
            nag: None,
        })
    }

    /// Bind NAG onto a prepared positive text cache (SW-7522). The negative prompt's K/V are
    /// projected once here for every resident block, or per block as a streamed window loads it.
    /// Every forward that reads `cross_kv` then guides its text cross-attention.
    pub(crate) fn bind_cross_nag(
        &self,
        mut cross_kv: PreparedWanCrossKv,
        nag: &WanCrossNag,
    ) -> Result<PreparedWanCrossKv> {
        for (block, kv) in self.blocks.iter().zip(cross_kv.blocks.iter_mut()) {
            block.bind_cross_nag(kv, nag)?;
        }
        cross_kv.nag = Some(nag.clone());
        Ok(cross_kv)
    }

    /// One DiT forward: `latents [B,in_c,F,Hl,Wl]`, projected `context [B,S,dim]`, scalar `t`,
    /// RoPE `cos`/`sin [L,64]` → predicted velocity `[B,out_c,F,Hl,Wl]`.
    ///
    /// Composed from the three seams below (patch-embed → block-stack/head → unpatchify), byte-identical
    /// to the previous monolithic body. The seams were exposed additively for the since-retired
    /// Bernini renderer's token-axis packed conditioning (sc-11004, retired in SW-F407), which
    /// patch-embeds the target + each source separately and runs one packed
    /// [`forward_packed`](Self::forward_packed) over the concatenated token axis.
    pub fn forward(
        &self,
        latents: &Tensor,
        context: &Tensor,
        t: f64,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        if candle_gen::op_mode::is_composable_mode() {
            let (mut hidden, ctx) = self.forward_pre_main(latents, t)?;
            for blk in &self.blocks {
                hidden = blk.forward_with_context(&hidden, &ctx.temb6, context, cos, sin)?;
            }
            return self.velocity_out(&hidden, &ctx);
        }
        let (tokens, grid) = self.patch_embed_tokens(latents)?;
        let out = if self.streamed_blocks.is_some() {
            self.forward_packed(&tokens, t, context, cos, sin)?
        } else {
            let cross_kv = self.prepare_cross_kv(context)?;
            self.forward_packed_prepared(&tokens, t, &cross_kv, cos, sin)?
        };
        self.unpatchify_tokens(&out, grid)
    }

    /// The **pre-main** forward: patchify+embed the latent into the token stream and build the timestep
    /// modulation. Returns `(hidden, ctx)` where `ctx` ([`MainCtx`]) carries the constants the per-block
    /// stack + head consume (`temb6`/`temb` modulation, token geometry). None of these depend on an
    /// adapter `Var` (the patch/time/text embeds are frozen, NOT adapter targets), so the
    /// gradient-checkpointing path runs this **detached** — there are no upstream adapter grads to stitch
    /// (unlike Z-Image's pre-main refiners). `context` (the text embed) is likewise a frozen constant the
    /// caller passes straight to the block segments.
    pub fn forward_pre_main(&self, latents: &Tensor, t: f64) -> Result<(Tensor, MainCtx)> {
        let (hidden, grid) = self.patch_embed_tokens(latents)?;
        let b = latents.dim(0)?;
        let device = latents.device();

        let sinus = timestep_sinusoid(t, self.cfg.freq_dim, b, device)?.to_dtype(self.dtype)?;
        let temb = __model_proof_output!(self
            .time_l2
            .forward(&__model_proof_output!(self.time_l1.forward(&sinus))?.silu()?))?;
        let temb6 = __model_proof_output!(self.time_proj.forward(&temb.silu()?))?
            .reshape((b, 6, self.cfg.dim))?
            .to_dtype(DType::F32)?;
        Ok((hidden, MainCtx { temb, temb6, grid }))
    }

    /// One [`Segment`] per transformer block, each mapping `[hidden] → [hidden]` using `ctx`'s `temb6`
    /// modulation + the (constant) `context`/`cos`/`sin`. Fed to
    /// [`checkpointed_backward`](candle_gen::train::gradient_checkpoint::checkpointed_backward) so each
    /// block is recomputed in the backward — bounding the peak to **one** block's transient weight
    /// gradients. The trainer appends a final `[hidden] → [loss]` segment ([`velocity_out`](Self::velocity_out)
    /// + the flow-match regression).
    pub fn main_block_segments<'a>(
        &'a self,
        ctx: &'a MainCtx,
        context: &'a Tensor,
        cos: &'a Tensor,
        sin: &'a Tensor,
    ) -> Vec<Segment<'a>> {
        self.blocks
            .iter()
            .map(|blk| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    Ok(vec![blk.forward_with_context(
                        &st[0], &ctx.temb6, context, cos, sin,
                    )?])
                })
            })
            .collect()
    }

    /// Borrow the resident/host block slice for shared trainer block-swap planning (`SW-7433`).
    pub(crate) fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Mutable access to the block slice for host offload / device restore (`SW-7433`).
    pub(crate) fn blocks_mut(&mut self) -> &mut [Block] {
        &mut self.blocks
    }

    /// Approximate frozen trunk weight bytes (embedders, time/text projections, output head)
    /// that stay device-resident when blocks stream 1 at a time (`SW-7433`).
    pub fn trunk_weight_bytes(&self) -> u64 {
        tensor_bytes(&self.patch_w)
            .saturating_add(tensor_bytes(&self.patch_b))
            .saturating_add(self.text_l1.base_weight_bytes())
            .saturating_add(self.text_l2.base_weight_bytes())
            .saturating_add(self.time_l1.base_weight_bytes())
            .saturating_add(self.time_l2.base_weight_bytes())
            .saturating_add(self.time_proj.base_weight_bytes())
            .saturating_add(self.proj_out.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.scale_shift_table))
    }

    /// Per-block checkpoint segments driven through [`HostBlockWindow`] so frozen blocks stage
    /// 1 at a time onto device during forward and reverse-order backward (`SW-7433`).
    pub(crate) fn main_block_segments_windowed<'a>(
        window: &'a HostBlockWindow<'a, Block>,
        ctx: &'a MainCtx,
        context: &'a Tensor,
        cos: &'a Tensor,
        sin: &'a Tensor,
    ) -> Vec<Segment<'a>> {
        (0..window.len())
            .map(|layer| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    let blk = window
                        .stage_block(layer)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![blk.forward_with_context(
                        &st[0], &ctx.temb6, context, cos, sin,
                    )?])
                })
            })
            .collect()
    }

    /// The **post-main** head: AdaLN-modulated `norm_out` (by `scale_shift_table + temb`) → `proj_out` →
    /// unpatchify back to the raw velocity `[B, C, F, Hl, Wl]` (f32). `hidden` is the last block's output.
    pub fn velocity_out(&self, hidden: &Tensor, ctx: &MainCtx) -> Result<Tensor> {
        let head_mod = self
            .scale_shift_table
            .broadcast_add(&ctx.temb.unsqueeze(1)?.to_dtype(DType::F32)?)?;
        let shift = head_mod.narrow(1, 0, 1)?;
        let scale = head_mod.narrow(1, 1, 1)?;
        let hf = hidden.to_dtype(DType::F32)?;
        let normed = wan_adaln(&hf, self.norm_out_eps, &scale, &shift, self.dtype)?;
        let out = __model_proof_output!(self.proj_out.forward(&normed))?;
        self.unpatchify_tokens(&out, ctx.grid)
    }

    /// Denoise one scalar-timestep latent against request-scoped prepared text K/V.
    pub(crate) fn forward_prepared(
        &self,
        latents: &Tensor,
        t: f64,
        cross_kv: &PreparedWanCrossKv,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        candle_gen::execution::runtime(latents.device(), self.dtype);
        let (tokens, grid) = self.patch_embed_tokens(latents)?;
        let out = self.forward_packed_prepared(&tokens, t, cross_kv, cos, sin)?;
        self.unpatchify_tokens(&out, grid)
    }

    /// Patch-embed `latents [B, in_channels, F, Hl, Wl]` into the DiT token stream `[B, L, dim]`
    /// (bf16) plus the patch grid `(ppf, pph, ppw)` — the embedding half of
    /// [`forward`](Self::forward), exposed as a seam so a caller can patch-embed a noisy target
    /// **and** each conditioning source separately (each with its own source-id RoPE) and
    /// concatenate them on the token axis before a single packed forward (introduced for the
    /// since-retired Bernini renderer, sc-11004). `L = ppf·pph·ppw`.
    pub fn patch_embed_tokens(&self, latents: &Tensor) -> Result<(Tensor, (usize, usize, usize))> {
        let (b, _c, f, hl, wl) = latents.dims5()?;
        let (pt, ph, pw) = self.cfg.patch;
        let (ppf, pph, ppw) = (f / pt, hl / ph, wl / pw);

        // Patch embed: per-frame strided conv2d, then flatten to tokens (f outer, then h, w).
        let merged = latents
            .permute((0, 2, 1, 3, 4))?
            .reshape((b * f, self.cfg.in_channels, hl, wl))?
            .contiguous()?
            .to_dtype(self.dtype)?;
        let y = __model_proof_output!(merged.conv2d(&self.patch_w, 0, ph, 1, 1))?; // [B*F,dim,pph,ppw]
        let y = __model_proof_output!(y.broadcast_add(&self.patch_b))?;
        let hidden = y
            .reshape((b, f, self.cfg.dim, pph, ppw))?
            .permute((0, 1, 3, 4, 2))? // [B,F,pph,ppw,dim]
            .reshape((b, ppf * pph * ppw, self.cfg.dim))?
            .contiguous()?;
        Ok((hidden, (ppf, pph, ppw)))
    }

    /// Run the block stack + output head over a **pre-embedded, pre-packed** token sequence `tokens
    /// [B, L, dim]` (bf16) with caller-supplied RoPE `cos`/`sin [L, head_dim/2]` and the projected
    /// cross-attention `context [B, S, dim]` — returning the per-token velocity `[B, L,
    /// out_channels·∏patch]` (this DiT's dtype) **without** unpatchifying. This is
    /// [`forward`](Self::forward)'s body minus the patch-embed in / unpatchify out (introduced for
    /// the since-retired Bernini renderer, sc-11004): at batch 1 a packed `[sources…, target]`
    /// sequence is plain full self-attention (the reference's varlen attention with a single
    /// `cu_seqlens` segment), so the caller assembles the token + RoPE concat, calls this once,
    /// then slices the target tokens and [`unpatchify_tokens`](Self::unpatchify_tokens) them.
    pub fn forward_packed(
        &self,
        tokens: &Tensor,
        t: f64,
        context: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        self.forward_packed_nag(tokens, t, context, None, cos, sin)
    }

    /// [`forward_packed`](Self::forward_packed) with the request's NAG on every block's text
    /// cross-attention (SW-7522): `nag` declares which packed rows are guided (the target segment)
    /// and which stay unguided (the packed conditioning sources). The resident stack binds it on
    /// every block's prepared text K/V, a block-streamed stack on each block as its window loads it.
    /// `nag: None` is exactly [`forward_packed`](Self::forward_packed).
    pub fn forward_packed_nag(
        &self,
        tokens: &Tensor,
        t: f64,
        context: &Tensor,
        nag: Option<&WanCrossNag>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        if let Some(streamed) = &self.streamed_blocks {
            candle_gen::execution::runtime(tokens.device(), self.dtype);
            let (b, _l, _dim) = tokens.dims3()?;
            let sinus =
                timestep_sinusoid(t, self.cfg.freq_dim, b, &self.device)?.to_dtype(self.dtype)?;
            let temb = self
                .time_l2
                .forward(&self.time_l1.forward(&sinus)?.silu()?)?;
            let temb6 = self
                .time_proj
                .forward(&temb.silu()?)?
                .reshape((b, 6, self.cfg.dim))?
                .to_dtype(DType::F32)?;
            let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
            let cancel = candle_gen::gen_core::CancelFlag::default();
            let mut hooks = candle_gen::step_cache::StepCacheSingleBlockHooks::new(
                candle_gen::block_stack::NoopBlockHooks,
            );
            let (hidden, _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &self.device,
                0,
                &config,
                &cancel,
                tokens.clone(),
                &mut hooks,
                || candle_gen::mmap_var_builder(&streamed.files, streamed.dtype, &self.device),
                |vb, idx| {
                    let src = WeightSrc::dense(vb.clone());
                    Ok(Block::build(&self.cfg, src.pp("blocks").pp(idx))?)
                },
                |blk, cur_hidden, _kv, _ctx| {
                    let kv = blk.prepare_cross_kv_nag(context, nag)?;
                    Ok(blk.forward_prepared(&cur_hidden, &temb6, &kv, cos, sin)?)
                },
            )
            .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
            let head_mod = self
                .scale_shift_table
                .broadcast_add(&temb.unsqueeze(1)?.to_dtype(DType::F32)?)?;
            let shift = head_mod.narrow(1, 0, 1)?;
            let scale = head_mod.narrow(1, 1, 1)?;
            let hf = hidden.to_dtype(DType::F32)?;
            let normed = wan_adaln(&hf, self.norm_out_eps, &scale, &shift, self.dtype)?;
            return self.proj_out.forward(&normed);
        }
        let cross_kv = self.prepare_cross_kv(context)?;
        let cross_kv = match nag {
            Some(nag) => self.bind_cross_nag(cross_kv, nag)?,
            None => cross_kv,
        };
        self.forward_packed_prepared(tokens, t, &cross_kv, cos, sin)
    }

    /// Run the block stack + head with preprojected request-scoped text K/V.
    pub(crate) fn forward_packed_prepared(
        &self,
        tokens: &Tensor,
        t: f64,
        cross_kv: &PreparedWanCrossKv,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        candle_gen::execution::runtime(tokens.device(), self.dtype);
        let (b, _l, _dim) = tokens.dims3()?;
        if self.block_stream.is_none() && cross_kv.blocks.len() != self.blocks.len() {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "wan prepared cross K/V has {} blocks; transformer has {}",
                cross_kv.blocks.len(),
                self.blocks.len()
            )));
        }
        // Time embedding → temb [B,dim], and the per-block 6-vector temb6 [B,6,dim] (f32).
        let sinus =
            timestep_sinusoid(t, self.cfg.freq_dim, b, &self.device)?.to_dtype(self.dtype)?;
        let temb = self
            .time_l2
            .forward(&self.time_l1.forward(&sinus)?.silu()?)?; // [B,dim]
        let temb6 = self
            .time_proj
            .forward(&temb.silu()?)?
            .reshape((b, 6, self.cfg.dim))?
            .to_dtype(DType::F32)?;

        let hidden = if let Some(stream) = &self.block_stream {
            let context = cross_kv.deferred_context.as_ref().ok_or_else(|| {
                candle_gen::candle_core::Error::Msg(
                    "wan streamed transformer requires deferred cross-attention context".into(),
                )
            })?;
            self.run_blocks_streamed(
                stream,
                tokens.clone(),
                &temb6,
                context,
                cross_kv.nag.as_ref(),
                cos,
                sin,
            )?
        } else if let Some(((first_blk, rest_blks), (first_kv, rest_kvs))) =
            self.blocks.split_first().zip(cross_kv.blocks.split_first())
        {
            let sync_if_offload = || -> Result<()> {
                // sc-12768: on the sequential-offload path, drain the stream after each block so the deep
                // async denoise pipeline cannot race candle's churned cudarc caching pool (the freed TE /
                // inactive-expert pages the next expert's weights + full-res activations reuse) — the
                // illegal-memory access at the A14B 720p geometry. No-op (untouched, fully async) on the
                // resident path. Ordering-only; the denoised value is unchanged.
                if self.bounded_offload {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                    .map_err(|err| match err {
                        candle_gen::CandleError::Candle(ce) => ce,
                        other => candle_gen::candle_core::Error::Msg(other.to_string()),
                    })?;
                }
                Ok(())
            };
            candle_gen::step_cache::run_single_stream(
                self.blocks.len(),
                tokens.clone(),
                |h_in| {
                    let h = first_blk.forward_prepared(&h_in, &temb6, first_kv, cos, sin)?;
                    sync_if_offload()?;
                    Ok(h)
                },
                |mut hidden| {
                    for (blk, kv) in rest_blks.iter().zip(rest_kvs.iter()) {
                        hidden = blk.forward_prepared(&hidden, &temb6, kv, cos, sin)?;
                        sync_if_offload()?;
                    }
                    Ok(hidden)
                },
                |e| e,
            )?
        } else {
            tokens.clone()
        };

        // Head: norm_out (non-affine) modulated by scale_shift_table + temb.
        let head_mod = self
            .scale_shift_table
            .broadcast_add(&temb.unsqueeze(1)?.to_dtype(DType::F32)?)?;
        let shift = head_mod.narrow(1, 0, 1)?;
        let scale = head_mod.narrow(1, 1, 1)?;
        let hf = hidden.to_dtype(DType::F32)?;
        let normed = wan_adaln(&hf, self.norm_out_eps, &scale, &shift, self.dtype)?;
        self.proj_out.forward(&normed) // [B,L,out_c*patch]
    }

    /// TI2V mask-blend forward with per-token timesteps `[B,L]`. The scalar T2V entry point above is
    /// intentionally unchanged; this only generalizes AdaLN/head modulation to the token axis.
    pub fn forward_tokens(
        &self,
        latents: &Tensor,
        timestep_tokens: &Tensor,
        context: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let cross_kv = self.prepare_cross_kv(context)?;
        self.forward_tokens_prepared(latents, timestep_tokens, &cross_kv, cos, sin)
    }

    /// TI2V mask-blend forward with request-scoped prepared text K/V.
    pub(crate) fn forward_tokens_prepared(
        &self,
        latents: &Tensor,
        timestep_tokens: &Tensor,
        cross_kv: &PreparedWanCrossKv,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        candle_gen::execution::runtime(latents.device(), self.dtype);
        let (tokens, grid) = self.patch_embed_tokens(latents)?;
        let (b, l, _dim) = tokens.dims3()?;
        if self.block_stream.is_none() && cross_kv.blocks.len() != self.blocks.len() {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "wan prepared cross K/V has {} blocks; transformer has {}",
                cross_kv.blocks.len(),
                self.blocks.len()
            )));
        }
        let (tb, tl) = timestep_tokens.dims2()?;
        if (tb, tl) != (b, l) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "wan TI2V timestep tokens must be [{b},{l}] (got [{tb},{tl}])"
            )));
        }
        let sinus = timestep_sinusoid_tokens(timestep_tokens, self.cfg.freq_dim, &self.device)?
            .to_dtype(self.dtype)?;
        let temb = self
            .time_l2
            .forward(&self.time_l1.forward(&sinus)?.silu()?)?; // [B,L,dim]
        let temb6 = self
            .time_proj
            .forward(&temb.silu()?)?
            .reshape((b, l, 6, self.cfg.dim))?
            .to_dtype(DType::F32)?;

        let hidden = if let Some(stream) = &self.block_stream {
            let context = cross_kv.deferred_context.as_ref().ok_or_else(|| {
                candle_gen::candle_core::Error::Msg(
                    "wan streamed transformer requires deferred cross-attention context".into(),
                )
            })?;
            self.run_blocks_streamed(
                stream,
                tokens,
                &temb6,
                context,
                cross_kv.nag.as_ref(),
                cos,
                sin,
            )?
        } else if let Some(((first_blk, rest_blks), (first_kv, rest_kvs))) =
            self.blocks.split_first().zip(cross_kv.blocks.split_first())
        {
            let sync_if_offload = || -> Result<()> {
                if self.bounded_offload {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                    .map_err(|err| match err {
                        candle_gen::CandleError::Candle(ce) => ce,
                        other => candle_gen::candle_core::Error::Msg(other.to_string()),
                    })?;
                }
                Ok(())
            };
            candle_gen::step_cache::run_single_stream(
                self.blocks.len(),
                tokens,
                |h_in| {
                    let h = first_blk.forward_prepared(&h_in, &temb6, first_kv, cos, sin)?;
                    sync_if_offload()?;
                    Ok(h)
                },
                |mut hidden| {
                    for (block, kv) in rest_blks.iter().zip(rest_kvs.iter()) {
                        hidden = block.forward_prepared(&hidden, &temb6, kv, cos, sin)?;
                        sync_if_offload()?;
                    }
                    Ok(hidden)
                },
                |e| e,
            )?
        } else {
            tokens
        };

        let head_mod = self
            .scale_shift_table
            .unsqueeze(1)?
            .broadcast_add(&temb.unsqueeze(2)?.to_dtype(DType::F32)?)?; // [B,L,2,dim]
        let shift = head_mod.narrow(2, 0, 1)?.squeeze(2)?;
        let scale = head_mod.narrow(2, 1, 1)?.squeeze(2)?;
        let hidden = hidden.to_dtype(DType::F32)?;
        let normed = wan_adaln(&hidden, self.norm_out_eps, &scale, &shift, self.dtype)?;
        let out = self.proj_out.forward(&normed)?;
        self.unpatchify_tokens(&out, grid)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks_streamed(
        &self,
        stream: &WanDeferredBlockStream,
        hidden: Tensor,
        temb6: &Tensor,
        context: &Tensor,
        nag: Option<&WanCrossNag>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let stack = CandleBlockStack::new(self.block_stack_layout())
            .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
        let mut hooks = candle_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
        let (out, _) = candle_gen::block_stack::run_streamed(
            &stack,
            &self.device,
            0,
            &BlockStackConfig::windowed(stream.window),
            &stream.cancel,
            hidden,
            &mut hooks,
            || Ok(stream.blocks_vb.clone()),
            |vb, idx| Ok(Block::build(&self.cfg, WeightSrc::dense(vb.pp(idx)))?),
            |blk, state, _kv, _ctx| {
                let kv = blk.prepare_cross_kv_nag(context, nag)?;
                Ok(blk.forward_prepared(&state, temb6, &kv, cos, sin)?)
            },
        )
        .map_err(|err| match err {
            candle_gen::CandleError::Candle(ce) => ce,
            candle_gen::CandleError::Canceled => {
                candle_gen::candle_core::Error::wrap(candle_gen::CandleError::Canceled)
            }
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })?;
        Ok(out)
    }

    /// Unpatchify a per-token velocity `[B, L, out_channels·∏patch]` (with `L = ppf·pph·ppw`) back to a
    /// spatial latent `[B, out_channels, F, Hl, Wl]` (f32) — the tail of [`forward`](Self::forward),
    /// exposed so a packed-conditioning caller can unpatchify the **target-sliced** packed output
    /// (sc-11004).
    pub fn unpatchify_tokens(&self, out: &Tensor, grid: (usize, usize, usize)) -> Result<Tensor> {
        candle_gen::patchify::unpatchify_3d(
            out,
            grid,
            self.cfg.out_channels,
            self.cfg.patch,
            candle_gen::patchify::PatchOrder::ChannelLast,
        )?
        .to_dtype(DType::F32)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether this DiT loaded from a **packed** MLX tier (its projections are quantized) — the additive
    /// router uses this to select packed-safe additive residuals (sc-10094). Probed on `proj_out` (every
    /// projection in a tier packs together; a dense checkpoint packs none).
    pub fn is_packed(&self) -> bool {
        self.proj_out.is_packed()
    }

    /// The canonical dotted paths of every adaptable projection (attention q/k/v/out, FFN, the
    /// condition-embedder projections, `time_proj`, `proj_out`) — the LoRA merge surface, in the diffusers
    /// key namespace. Drives the additive-adapter kohya `flat→dotted` table (sc-10094).
    pub fn adaptable_paths(&self) -> Vec<String> {
        let mut paths = vec![
            "condition_embedder.text_embedder.linear_1".to_string(),
            "condition_embedder.text_embedder.linear_2".to_string(),
            "condition_embedder.time_embedder.linear_1".to_string(),
            "condition_embedder.time_embedder.linear_2".to_string(),
            "condition_embedder.time_proj".to_string(),
        ];
        for i in 0..self.blocks.len() {
            for attn in ["attn1", "attn2"] {
                for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                    paths.push(format!("blocks.{i}.{attn}.{leaf}"));
                }
            }
            paths.push(format!("blocks.{i}.ffn.net.0.proj"));
            paths.push(format!("blocks.{i}.ffn.net.2"));
        }
        paths.push("proj_out".to_string());
        paths
    }

    /// Walk every adaptable projection, invoking `f(path, &mut QLinear)` once each with the projection's
    /// canonical dotted path — the host visitor the additive-adapter installer routes residuals through
    /// (sc-10094; the candle analog of mlx-gen's `AdaptableHost`). The order matches
    /// [`Self::adaptable_paths`].
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f(
            "condition_embedder.text_embedder.linear_1",
            &mut self.text_l1,
        )?;
        f(
            "condition_embedder.text_embedder.linear_2",
            &mut self.text_l2,
        )?;
        f(
            "condition_embedder.time_embedder.linear_1",
            &mut self.time_l1,
        )?;
        f(
            "condition_embedder.time_embedder.linear_2",
            &mut self.time_l2,
        )?;
        f("condition_embedder.time_proj", &mut self.time_proj)?;
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("blocks.{i}"), f)?;
        }
        f("proj_out", &mut self.proj_out)?;
        Ok(())
    }
}

/// The constant side tensors the per-block stack + head consume, produced once by
/// [`WanTransformer::forward_pre_main`]. None depend on an adapter `Var`, so the
/// gradient-checkpointing path captures them as detached constants shared across every recomputed block.
#[derive(Debug, Clone)]
pub struct MainCtx {
    /// `[B, dim]` timestep embedding (the head modulation).
    temb: Tensor,
    /// `[B, 6, dim]` f32 per-block modulation (`scale_shift_table + time_proj`).
    temb6: Tensor,
    /// `(ppf, pph, ppw)` patch grid geometry for the head's unpatchify.
    grid: (usize, usize, usize),
}

impl AdaptLoraHost for WanTransformer {
    fn visit_adapt_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            let prefix = format!("blocks.{i}");
            blk.attn1
                .visit_adapt_lora_mut(&format!("{prefix}.attn1"), f)?;
            blk.attn2
                .visit_adapt_lora_mut(&format!("{prefix}.attn2"), f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rope::{apply_source_id, WanRope};
    use candle_gen::testkit::tensor_max_abs_diff;
    use std::collections::HashMap;

    #[test]
    fn observer_off_skips_prepared_evidence_construction() {
        EVIDENCE_CONSTRUCTIONS.store(0, std::sync::atomic::Ordering::Relaxed);
        let prepared = PreparedWanCrossKv {
            blocks: Vec::new(),
            deferred_context: None,
            nag: None,
        };
        assert!(prepared.evidence().is_none());
        assert_eq!(
            EVIDENCE_CONSTRUCTIONS.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    /// A tiny dense config the CPU synthetic weights below fill (dim 16 = 2 heads × head_dim 8, z16
    /// in/out, patch (1,2,2)). Keeps the packed-forward geometry (`ppf·pph·ppw` tokens, 3-axis RoPE) but
    /// small enough to run on CPU without weights.
    pub(crate) fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            in_channels: 16,
            out_channels: 16,
            num_layers: 2,
            num_heads: 2,
            head_dim: 8,
            dim: 16,
            ffn_dim: 32,
            freq_dim: 16,
            text_dim: 16,
            patch: (1, 2, 2),
            eps: 1e-6,
            rope_theta: 10000.0,
            rope_max_seq_len: 64,
        }
    }

    /// Build a synthetic `WanTransformer` weight map (all dense) from randn weights — every tensor
    /// key [`WanTransformer::new`] / [`WanTransformer::new_deferred`] reads, at [`DType::F32`].
    pub(crate) fn tiny_dit_tensors(
        cfg: &TransformerConfig,
        dev: &Device,
    ) -> HashMap<String, Tensor> {
        let mut m: HashMap<String, Tensor> = HashMap::new();
        let mut put = |k: &str, shape: &[usize]| {
            m.insert(
                k.to_string(),
                Tensor::randn(0f32, 0.2f32, shape, dev).unwrap(),
            );
        };
        let (pt, ph, pw) = cfg.patch;
        let d = cfg.dim;
        put("patch_embedding.weight", &[d, cfg.in_channels, pt, ph, pw]);
        put("patch_embedding.bias", &[d]);
        put(
            "condition_embedder.text_embedder.linear_1.weight",
            &[d, cfg.text_dim],
        );
        put("condition_embedder.text_embedder.linear_1.bias", &[d]);
        put("condition_embedder.text_embedder.linear_2.weight", &[d, d]);
        put("condition_embedder.text_embedder.linear_2.bias", &[d]);
        put(
            "condition_embedder.time_embedder.linear_1.weight",
            &[d, cfg.freq_dim],
        );
        put("condition_embedder.time_embedder.linear_1.bias", &[d]);
        put("condition_embedder.time_embedder.linear_2.weight", &[d, d]);
        put("condition_embedder.time_embedder.linear_2.bias", &[d]);
        put("condition_embedder.time_proj.weight", &[6 * d, d]);
        put("condition_embedder.time_proj.bias", &[6 * d]);
        for i in 0..cfg.num_layers {
            let b = format!("blocks.{i}");
            put(&format!("{b}.scale_shift_table"), &[1, 6, d]);
            for attn in ["attn1", "attn2"] {
                for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                    put(&format!("{b}.{attn}.{leaf}.weight"), &[d, d]);
                    put(&format!("{b}.{attn}.{leaf}.bias"), &[d]);
                }
                put(&format!("{b}.{attn}.norm_q.weight"), &[d]);
                put(&format!("{b}.{attn}.norm_k.weight"), &[d]);
            }
            put(&format!("{b}.norm2.weight"), &[d]);
            put(&format!("{b}.norm2.bias"), &[d]);
            put(&format!("{b}.ffn.net.0.proj.weight"), &[cfg.ffn_dim, d]);
            put(&format!("{b}.ffn.net.0.proj.bias"), &[cfg.ffn_dim]);
            put(&format!("{b}.ffn.net.2.weight"), &[d, cfg.ffn_dim]);
            put(&format!("{b}.ffn.net.2.bias"), &[d]);
        }
        put("proj_out.weight", &[cfg.out_channels * pt * ph * pw, d]);
        put("proj_out.bias", &[cfg.out_channels * pt * ph * pw]);
        put("scale_shift_table", &[1, 2, d]);
        m
    }

    /// Build a synthetic `WanTransformer` (all dense) from randn weights — every tensor key
    /// [`WanTransformer::new`] reads, at [`DType::F32`] so the whole forward runs on CPU.
    fn tiny_dit(cfg: &TransformerConfig, dev: &Device) -> WanTransformer {
        let vb = VarBuilder::from_tensors(tiny_dit_tensors(cfg, dev), DType::F32, dev);
        WanTransformer::new(cfg, vb).unwrap()
    }

    /// The VACE weights a [`crate::vace::WanVaceTransformer`] reads on top of the base DiT map: a
    /// control stack of one block per base block, at [`DType::F32`].
    pub(crate) fn tiny_vace_tensors(
        cfg: &TransformerConfig,
        dev: &Device,
    ) -> (crate::config::WanVaceConfig, HashMap<String, Tensor>) {
        let vace_cfg = crate::config::WanVaceConfig {
            base: *cfg,
            vace_layers: (0..cfg.num_layers).collect(),
            vace_in_channels: 96,
        };
        let mut tensors = tiny_dit_tensors(cfg, dev);
        let (pt, ph, pw) = cfg.patch;
        let d = cfg.dim;
        let mut put = |k: String, shape: &[usize]| {
            tensors.insert(k, Tensor::randn(0f32, 0.2f32, shape, dev).unwrap());
        };
        put(
            "vace_patch_embedding.weight".into(),
            &[d, vace_cfg.vace_in_channels, pt, ph, pw],
        );
        put("vace_patch_embedding.bias".into(), &[d]);
        for i in 0..vace_cfg.vace_layers.len() {
            let b = format!("vace_blocks.{i}");
            put(format!("{b}.scale_shift_table"), &[1, 6, d]);
            for attn in ["attn1", "attn2"] {
                for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                    put(format!("{b}.{attn}.{leaf}.weight"), &[d, d]);
                    put(format!("{b}.{attn}.{leaf}.bias"), &[d]);
                }
                put(format!("{b}.{attn}.norm_q.weight"), &[d]);
                put(format!("{b}.{attn}.norm_k.weight"), &[d]);
            }
            put(format!("{b}.norm2.weight"), &[d]);
            put(format!("{b}.norm2.bias"), &[d]);
            put(format!("{b}.ffn.net.0.proj.weight"), &[cfg.ffn_dim, d]);
            put(format!("{b}.ffn.net.0.proj.bias"), &[cfg.ffn_dim]);
            put(format!("{b}.ffn.net.2.weight"), &[d, cfg.ffn_dim]);
            put(format!("{b}.ffn.net.2.bias"), &[d]);
            if i == 0 {
                put(format!("{b}.proj_in.weight"), &[d, d]);
                put(format!("{b}.proj_in.bias"), &[d]);
            }
            put(format!("{b}.proj_out.weight"), &[d, d]);
            put(format!("{b}.proj_out.bias"), &[d]);
        }
        (vace_cfg, tensors)
    }

    /// SW-7522: NAG on the Wan text cross-attention. At one block it is the two-branch oracle
    /// `(1 + phi) * positive - phi * negative` (alpha 1, a tau that never clips) on the generated
    /// video rows, while the rows of a pinned conditioning frame keep the positive result. Through
    /// the whole DiT the resident and the streamed (deferred, one-block window) stacks agree, on
    /// both the scalar and the per-token timestep forwards, a negative prompt equal to the positive
    /// one reproduces the unguided forward (nothing but the text cross-attention reads it), and an
    /// unbound cache is the ordinary forward bit for bit.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_target_video_rows_of_the_text_cross_attention() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let tensors = tiny_dit_tensors(&cfg, &dev);
        let dit = WanTransformer::new(
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
        )
        .unwrap();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        // Two latent frames of 2x2 tokens; frame 0 carries pinned conditioning.
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let positive = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1f32, (1, 5, cfg.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let queries = crate::video_nag_queries((2, 2, 2), cfg.patch.0, &[0]);
        let nag = WanCrossNag::new(3, negative.clone(), &queries, config.clone()).unwrap();
        assert_eq!(
            nag.layout()
                .query_ranges(candle_gen::gen_core::nag::NagBranch::Negative),
            vec![4..8]
        );

        // One text cross-attention.
        let block = &dit.blocks[0];
        let hidden = Tensor::randn(0f32, 1f32, (1, 8, cfg.dim), &dev).unwrap();
        let pos_kv = block.prepare_cross_kv(&positive).unwrap();
        let neg_kv = block.prepare_cross_kv(&negative).unwrap();
        let positive_only =
            __model_proof_output!(block.attn2.forward_prepared(&hidden, &pos_kv, None)).unwrap();
        let negative_only = block
            .attn2
            .forward_prepared(&hidden, &neg_kv, None)
            .unwrap();
        let mut guided_kv = block.prepare_cross_kv(&positive).unwrap();
        block.bind_cross_nag(&mut guided_kv, &nag).unwrap();
        let guided =
            __model_proof_output!(block.attn2.forward_prepared(&hidden, &guided_kv, None)).unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        let rows = |t: &Tensor, start: usize| t.narrow(1, start, 4).unwrap();
        assert!(
            tensor_max_abs_diff(&rows(&guided, 4), &rows(&oracle, 4)) < 1e-4,
            "generated rows follow the two-branch oracle"
        );
        assert!(
            tensor_max_abs_diff(&rows(&guided, 4), &rows(&positive_only, 4)) > 1e-3,
            "NAG moves the generated rows"
        );
        assert!(
            tensor_max_abs_diff(&rows(&guided, 0), &rows(&positive_only, 0)) < 1e-5,
            "the pinned conditioning rows keep the positive result"
        );
        // The self-attention never takes a NAG-bound cache.
        assert!(block
            .attn2
            .forward_prepared(&hidden, &guided_kv, Some((&cos, &sin)))
            .is_err());

        // The whole DiT, resident and streamed.
        let deferred = WanTransformer::new_deferred(
            &cfg,
            VarBuilder::from_tensors(tensors, DType::F32, &dev),
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .unwrap();
        let timestep = 833.0;
        let unguided_kv = dit.prepare_cross_kv(&positive).unwrap();
        let unguided = dit
            .forward_prepared(&latents, timestep, &unguided_kv, &cos, &sin)
            .unwrap();
        let reference = dit
            .forward(&latents, &positive, timestep, &cos, &sin)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&unguided, &reference),
            0.0,
            "an unbound cache is the ordinary forward"
        );
        let resident_kv = dit
            .bind_cross_nag(dit.prepare_cross_kv(&positive).unwrap(), &nag)
            .unwrap();
        let resident = __model_proof_output!(dit.forward_prepared(
            &latents,
            timestep,
            &resident_kv,
            &cos,
            &sin
        ))
        .unwrap();
        assert!(
            tensor_max_abs_diff(&resident, &unguided) > 1e-4,
            "NAG moves the DiT"
        );
        let streamed_kv = deferred
            .bind_cross_nag(deferred.prepare_cross_kv(&positive).unwrap(), &nag)
            .unwrap();
        let streamed = with_dit_attn_scores_budget(Some(16), || {
            deferred.forward_prepared(&latents, timestep, &streamed_kv, &cos, &sin)
        })
        .unwrap();
        assert!(
            tensor_max_abs_diff(&resident, &streamed) < 1e-4,
            "the streamed stack binds NAG on every block it loads"
        );
        let token_ts = Tensor::from_vec(
            vec![0.0_f32, 0.0, 0.0, 0.0, 833.0, 833.0, 833.0, 833.0],
            (1, 8),
            &dev,
        )
        .unwrap();
        let resident_tokens = dit
            .forward_tokens_prepared(&latents, &token_ts, &resident_kv, &cos, &sin)
            .unwrap();
        let streamed_tokens = with_dit_attn_scores_budget(Some(16), || {
            deferred.forward_tokens_prepared(&latents, &token_ts, &streamed_kv, &cos, &sin)
        })
        .unwrap();
        assert!(tensor_max_abs_diff(&resident_tokens, &streamed_tokens) < 1e-4);
        let unguided_tokens = dit
            .forward_tokens_prepared(&latents, &token_ts, &unguided_kv, &cos, &sin)
            .unwrap();
        assert!(tensor_max_abs_diff(&resident_tokens, &unguided_tokens) > 1e-4);

        // A neutral negative prompt reproduces the unguided DiT.
        let neutral = WanCrossNag::new(3, positive.clone(), &queries, config).unwrap();
        let neutral_kv = dit
            .bind_cross_nag(dit.prepare_cross_kv(&positive).unwrap(), &neutral)
            .unwrap();
        let neutral_out = dit
            .forward_prepared(&latents, timestep, &neutral_kv, &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&neutral_out, &unguided) < 1e-4,
            "only the text cross-attention reads the negative prompt"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_guides_only_target_video_rows_of_the_text_cross_attention");
    }

    /// SW-7522: NAG on the packed forward seam, `[source | target]` on the token axis with the
    /// target last (a one-frame reference image and a one-frame target). At one text
    /// cross-attention the source rows keep the positive-only
    /// result and the target rows follow the two-branch oracle `(1 + phi) * positive - phi *
    /// negative` (alpha 1, a tau that never clips). Through a one-block DiT, where no later
    /// self-attention mixes the rows again, the source rows of the whole packed forward equal the
    /// positive-only forward while the target rows move. An unbound packed forward is the plain
    /// `forward_packed` bit for bit, the deferred (one-block window) stack binds NAG on every block it
    /// loads, and a negative equal to the positive context reproduces the unguided forward.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_packed_target_rows_of_forward_packed() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let positive = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1f32, (1, 5, cfg.dim), &dev).unwrap();
        // One latent frame of 2x2 tokens each: four source rows, then four target rows.
        let queries = [NagSpan::shared(4), NagSpan::target(4)];
        let nag = WanCrossNag::new(3, negative.clone(), &queries, config.clone()).unwrap();
        let rows = |t: &Tensor, start: usize| t.narrow(1, start, 4).unwrap();
        let dense = |cfg: &TransformerConfig, tensors: HashMap<String, Tensor>| {
            WanTransformer::new(cfg, VarBuilder::from_tensors(tensors, DType::F32, &dev)).unwrap()
        };

        // One text cross-attention.
        let tensors = tiny_dit_tensors(&cfg, &dev);
        let dit = dense(&cfg, tensors.clone());
        let block = &dit.blocks[0];
        let hidden = Tensor::randn(0f32, 1f32, (1, 8, cfg.dim), &dev).unwrap();
        let pos_kv = block.prepare_cross_kv(&positive).unwrap();
        let neg_kv = block.prepare_cross_kv(&negative).unwrap();
        let positive_only =
            __model_proof_output!(block.attn2.forward_prepared(&hidden, &pos_kv, None)).unwrap();
        let negative_only = block
            .attn2
            .forward_prepared(&hidden, &neg_kv, None)
            .unwrap();
        let mut guided_kv = block.prepare_cross_kv(&positive).unwrap();
        block.bind_cross_nag(&mut guided_kv, &nag).unwrap();
        let guided = block
            .attn2
            .forward_prepared(&hidden, &guided_kv, None)
            .unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        assert!(
            tensor_max_abs_diff(&rows(&guided, 4), &rows(&oracle, 4)) < 1e-4,
            "the target rows follow the two-branch oracle"
        );
        assert!(
            tensor_max_abs_diff(&rows(&guided, 4), &rows(&positive_only, 4)) > 1e-3,
            "NAG moves the target rows"
        );
        assert!(
            tensor_max_abs_diff(&rows(&guided, 0), &rows(&positive_only, 0)) < 1e-5,
            "the packed source rows keep the positive result"
        );

        // The packed sequence: the source with its source-id RoPE, then the target (id 0).
        let source = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let target = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let (cos_t, sin_t) = WanRope::new(&cfg).cos_sin(1, 2, 2, &dev).unwrap();
        let (cos_s, sin_s) = apply_source_id(&cos_t, &sin_t, 1.0, cfg.head_dim).unwrap();
        let cos = Tensor::cat(&[&cos_s, &cos_t], 0).unwrap();
        let sin = Tensor::cat(&[&sin_s, &sin_t], 0).unwrap();
        let pack = |dit: &WanTransformer| {
            let (s, _) = dit.patch_embed_tokens(&source).unwrap();
            let (t, _) = dit.patch_embed_tokens(&target).unwrap();
            Tensor::cat(&[&s, &t], 1).unwrap()
        };
        let timestep = 833.0;

        // The whole packed DiT, resident and deferred.
        let tokens = pack(&dit);
        let plain = dit
            .forward_packed(&tokens, timestep, &positive, &cos, &sin)
            .unwrap();
        let unbound = dit
            .forward_packed_nag(&tokens, timestep, &positive, None, &cos, &sin)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&unbound, &plain),
            0.0,
            "an unbound packed forward is the plain packed forward"
        );
        let resident = __model_proof_output!(dit.forward_packed_nag(
            &tokens,
            timestep,
            &positive,
            Some(&nag),
            &cos,
            &sin
        ))
        .unwrap();
        assert!(
            tensor_max_abs_diff(&rows(&resident, 4), &rows(&plain, 4)) > 1e-4,
            "NAG moves the packed target rows"
        );
        let deferred = WanTransformer::new_deferred(
            &cfg,
            VarBuilder::from_tensors(tensors, DType::F32, &dev),
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .unwrap();
        let streamed = with_dit_attn_scores_budget(Some(16), || {
            deferred.forward_packed_nag(&tokens, timestep, &positive, Some(&nag), &cos, &sin)
        })
        .unwrap();
        assert!(
            tensor_max_abs_diff(&resident, &streamed) < 1e-4,
            "the deferred stack binds NAG on every block it loads"
        );
        let neutral = WanCrossNag::new(3, positive.clone(), &queries, config).unwrap();
        let neutral_out = dit
            .forward_packed_nag(&tokens, timestep, &positive, Some(&neutral), &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&neutral_out, &plain) < 1e-4,
            "only the text cross-attention reads the negative context"
        );

        // One block: no later self-attention carries the guided target rows into the source rows.
        let one_cfg = TransformerConfig {
            num_layers: 1,
            ..cfg
        };
        let one = dense(&one_cfg, tiny_dit_tensors(&one_cfg, &dev));
        let one_tokens = pack(&one);
        let one_plain = one
            .forward_packed(&one_tokens, timestep, &positive, &cos, &sin)
            .unwrap();
        let one_guided = one
            .forward_packed_nag(&one_tokens, timestep, &positive, Some(&nag), &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&rows(&one_guided, 0), &rows(&one_plain, 0)) < 1e-5,
            "the source rows of the packed forward are the positive-only forward"
        );
        assert!(
            tensor_max_abs_diff(&rows(&one_guided, 4), &rows(&one_plain, 4)) > 1e-4,
            "the target rows of the packed forward are guided"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_guides_only_the_packed_target_rows_of_forward_packed");
    }

    /// SW-7440 (OPT-13 AC2): resident vs S+D+A+T optimized (`new_deferred` window=1 via
    /// `CandleBlockStack` + chunked 3D attention via `with_dit_attn_scores_budget`) must match on
    /// multi-frame synthetic video latents across both `WanTransformer` (scalar + per-token
    /// timesteps) and `WanVaceTransformer`.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_and_sdat_deferred_chunked_video_forward_match() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let tensors = tiny_dit_tensors(&cfg, &dev);
        let resident = WanTransformer::new(
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
        )
        .unwrap();
        let deferred = WanTransformer::new_deferred(
            &cfg,
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .unwrap();
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let timestep = 833.0;

        let res_kv = resident.prepare_cross_kv(&context).unwrap();
        let def_kv = deferred.prepare_cross_kv(&context).unwrap();
        let res_scalar = resident
            .forward_prepared(&latents, timestep, &res_kv, &cos, &sin)
            .unwrap();
        let opt_scalar = with_dit_attn_scores_budget(Some(16), || {
            deferred.forward_prepared(&latents, timestep, &def_kv, &cos, &sin)
        })
        .unwrap();
        let scalar_diff = tensor_max_abs_diff(&res_scalar, &opt_scalar);
        assert!(
            scalar_diff < 1e-4,
            "WanTransformer scalar resident vs deferred+chunked max_abs_diff={scalar_diff}"
        );

        let token_ts = Tensor::from_vec(
            vec![0.0_f32, 0.0, 0.0, 0.0, 833.0, 833.0, 833.0, 833.0],
            (1, 8),
            &dev,
        )
        .unwrap();
        let res_tokens = resident
            .forward_tokens_prepared(&latents, &token_ts, &res_kv, &cos, &sin)
            .unwrap();
        let opt_tokens = with_dit_attn_scores_budget(Some(16), || {
            deferred.forward_tokens_prepared(&latents, &token_ts, &def_kv, &cos, &sin)
        })
        .unwrap();
        let token_diff = tensor_max_abs_diff(&res_tokens, &opt_tokens);
        assert!(
            token_diff < 1e-4,
            "WanTransformer per-token resident vs deferred+chunked max_abs_diff={token_diff}"
        );

        // Also verify WanVaceTransformer resident vs deferred+chunked parity on 2-frame video.
        let vace_cfg = crate::config::WanVaceConfig {
            base: cfg,
            vace_layers: vec![0, 1],
            vace_in_channels: 96,
        };
        let mut vace_tensors = tensors;
        let (pt, ph, pw) = cfg.patch;
        let d = cfg.dim;
        let mut put = |k: String, shape: &[usize]| {
            vace_tensors.insert(k, Tensor::randn(0f32, 0.2f32, shape, &dev).unwrap());
        };
        put(
            "vace_patch_embedding.weight".into(),
            &[d, vace_cfg.vace_in_channels, pt, ph, pw],
        );
        put("vace_patch_embedding.bias".into(), &[d]);
        for i in 0..vace_cfg.vace_layers.len() {
            let b = format!("vace_blocks.{i}");
            put(format!("{b}.scale_shift_table"), &[1, 6, d]);
            for attn in ["attn1", "attn2"] {
                for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                    put(format!("{b}.{attn}.{leaf}.weight"), &[d, d]);
                    put(format!("{b}.{attn}.{leaf}.bias"), &[d]);
                }
                put(format!("{b}.{attn}.norm_q.weight"), &[d]);
                put(format!("{b}.{attn}.norm_k.weight"), &[d]);
            }
            put(format!("{b}.norm2.weight"), &[d]);
            put(format!("{b}.norm2.bias"), &[d]);
            put(format!("{b}.ffn.net.0.proj.weight"), &[cfg.ffn_dim, d]);
            put(format!("{b}.ffn.net.0.proj.bias"), &[cfg.ffn_dim]);
            put(format!("{b}.ffn.net.2.weight"), &[d, cfg.ffn_dim]);
            put(format!("{b}.ffn.net.2.bias"), &[d]);
            if i == 0 {
                put(format!("{b}.proj_in.weight"), &[d, d]);
                put(format!("{b}.proj_in.bias"), &[d]);
            }
            put(format!("{b}.proj_out.weight"), &[d, d]);
            put(format!("{b}.proj_out.bias"), &[d]);
        }
        let vace_res = crate::vace::WanVaceTransformer::new(
            &vace_cfg,
            VarBuilder::from_tensors(vace_tensors.clone(), DType::F32, &dev),
        )
        .unwrap();
        let vace_def = crate::vace::WanVaceTransformer::new_deferred(
            &vace_cfg,
            VarBuilder::from_tensors(vace_tensors, DType::F32, &dev),
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .unwrap();
        let vace_ctx = Tensor::randn(0f32, 1f32, (1, 96, 2, 4, 4), &dev).unwrap();
        let control_emb = vace_res.embed_control(&vace_ctx, 8).unwrap();
        let vace_res_out = vace_res
            .forward_cached(
                &latents,
                timestep,
                &control_emb,
                &context,
                &[1.0, 1.0],
                &cos,
                &sin,
            )
            .unwrap();
        let vace_opt_out = with_dit_attn_scores_budget(Some(16), || {
            vace_def.forward_cached(
                &latents,
                timestep,
                &control_emb,
                &context,
                &[1.0, 1.0],
                &cos,
                &sin,
            )
        })
        .unwrap();
        let vace_diff = tensor_max_abs_diff(&vace_res_out, &vace_opt_out);
        assert!(
            vace_diff < 1e-4,
            "WanVaceTransformer resident vs deferred+chunked max_abs_diff={vace_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_and_sdat_deferred_chunked_video_forward_match");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn observer_off_skips_retained_kv_byte_accounting() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let context = Tensor::zeros((1, 3, cfg.dim), DType::F32, &dev).unwrap();
        RETAINED_BYTE_ACCOUNTINGS.with(|count| count.set(0));

        let _prepared = dit.blocks[0].prepare_cross_kv(&context).unwrap();

        assert_eq!(
            RETAINED_BYTE_ACCOUNTINGS.with(std::cell::Cell::get),
            0,
            "inactive campaign must not compute retained K/V evidence bytes"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::observer_off_skips_retained_kv_byte_accounting");
    }

    /// Max-abs bound for a **chunked-vs-un-chunked SDPA** comparison (SC-15943). Query-row chunking is
    /// mathematically equivalent, never bitwise equal: it changes the GEMM `M` dimension, and candle's
    /// CPU `gemm` and cuBLAS may pick a different tiling and accumulation order per `M`, so the f32
    /// rounding differs. This is the metric + limit the parity-evidence rule asks for, not a "looks
    /// similar" fudge.
    ///
    /// **Measured, on the host that exposed the defect** (macOS 26.x / Darwin 25.5.0, Apple silicon,
    /// toolchain 1.96.0) — 1,000,000 random draws at this test's `[1,2,7,4]` shape, both budgets, i.e.
    /// 2e6 tensor comparisons / ~3.8e7 differing elements:
    ///
    /// | quantity                                    | measured                  |
    /// |---------------------------------------------|---------------------------|
    /// | draws where `budget 42` differs from single  | 99.7 % (never 0.0)        |
    /// | draws where `budget 1` differs from single   | 100 %                     |
    /// | worst max\|Δ\| over 1e6 draws                | **1.31e-6**               |
    /// | differing elements above `1e-6`             | 1 of 37,978,005           |
    /// | differing elements above `2e-6`             | 0                         |
    /// | `probs·v` alone, bit-identical inputs        | diverges (up to 2.4e-7)   |
    ///
    /// The last row is the mechanism isolated: feeding *bit-identical* `probs` and `v` and varying only
    /// `M` already diverges, so this is GEMM shape — not the softmax and not the f32 upcast.
    ///
    /// Deliberately stated as an **absolute** bound rather than in ULP. The deltas land on
    /// near-cancelling output elements, so a per-element ULP ratio is unbounded (a measured
    /// 1.4e7 "ULP" at an element near zero) and describes nothing useful; against the tensor's own
    /// scale (|out| ≲ 4.5 for unit-normal inputs) the same worst case is only ~3 ULP. Two references,
    /// six orders apart, which is exactly why the assertion tests the absolute delta.
    ///
    /// `1e-5` sits ~8× above the measured worst case, and ~5 orders below what any real chunking
    /// regression produces — a mis-narrowed offset, a mis-ordered `cat`, or a dropped softmax all move
    /// whole rows, i.e. O(1); the two mutations run for SC-15943 gave 1.6e0 and 9.6e-1. It is also the
    /// bound the shared kernel's own equivalence helper uses for this comparison
    /// (`candle_gen::attention`'s `approx_eq`), so the two crates agree.
    ///
    /// Do **not** tighten this. `1e-6` — the bound SC-15943's own analysis first proposed, from a
    /// 20k-draw sample whose worst case was 7.2e-7 — is *below* the measured 1e6-draw tail of 1.31e-6:
    /// it does not merely flake, it fails. Do **not** "fix" this by seeding the RNG either; that hides
    /// the tail behind one lucky draw and leaves a false invariant standing for the next `M`, host, or
    /// BLAS version.
    ///
    /// **This host is the outlier, and no CI lane checks it.** On x86-64 Linux the same comparison is
    /// exactly `0.0` — `Candle CPU packages (Linux)` is green on main while main still asserts
    /// `== 0.0`. That lane (`ubuntu-latest`) is the only one that runs these lib tests; the macOS lane
    /// reaches `candle-gen*` through Clippy alone, so on arm64 this test is compiled and never
    /// executed. The invariant was never evaluated on the architecture that breaks it.
    const CHUNK_PARITY_MAX_ABS: f32 = 1e-5;

    /// The refactored [`WanTransformer::forward`] is byte-identical to the explicit
    /// `patch_embed_tokens → forward_packed → unpatchify_tokens` composition — pins the additive seams
    /// to the validated monolithic forward (the many-crates-depend-on-it invariant).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn forward_equals_seam_composition() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap(); // L = 8
        let t = 833.0;
        let want = dit.forward(&latents, &context, t, &cos, &sin).unwrap();

        let (tokens, grid) = dit.patch_embed_tokens(&latents).unwrap();
        assert_eq!(grid, (2, 2, 2));
        assert_eq!(tokens.dims(), &[1, 8, cfg.dim]);
        let out = dit
            .forward_packed(&tokens, t, &context, &cos, &sin)
            .unwrap();
        assert_eq!(out.dims(), &[1, 8, cfg.out_channels * 4]);
        let got = dit.unpatchify_tokens(&out, grid).unwrap();
        assert_eq!(
            tensor_max_abs_diff(&got, &want),
            0.0,
            "seam composition must equal forward"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::forward_equals_seam_composition"
        );
    }

    /// The Candle work-count probe for SC-21692. Each projected text payload gets one K/V pair per
    /// block; scalar and TI2V-token denoise forwards reuse that request-scoped cache without another
    /// text K/V projection. The prepared result remains exactly pinned to the prior small CPU fixture.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_cross_kv_runs_once_per_payload_and_preserves_small_fixture_output() {
        let _probe_lock = lock_cross_kv_probe();
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let pos = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let neg = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let timestep = 833.0;

        let prior = dit.forward(&latents, &pos, timestep, &cos, &sin).unwrap();
        reset_cross_kv_preparation_pairs();
        let pos_kv = dit.prepare_cross_kv(&pos).unwrap();
        let neg_kv = dit.prepare_cross_kv(&neg).unwrap();
        assert_eq!(
            cross_kv_preparation_pairs(),
            cfg.num_layers * 2,
            "one K/V pair per block and conditioning payload"
        );

        let prepared = dit
            .forward_prepared(&latents, timestep, &pos_kv, &cos, &sin)
            .unwrap();
        assert_eq!(
            tensor_max_abs_diff(&prior, &prepared),
            0.0,
            "prepared scalar forward must preserve the prior fixture"
        );
        let tokens = Tensor::full(timestep as f32, (1, 8), &dev).unwrap();
        let tokenized = dit
            .forward_tokens_prepared(&latents, &tokens, &pos_kv, &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&prepared, &tokenized) < 1e-5,
            "prepared TI2V-token forward must retain scalar parity"
        );
        // Repeat both CFG branches across multiple denoise steps. Only Q changes; text K/V is untouched.
        for step in [700.0, 500.0, 250.0] {
            dit.forward_prepared(&latents, step, &pos_kv, &cos, &sin)
                .unwrap();
            dit.forward_prepared(&latents, step, &neg_kv, &cos, &sin)
                .unwrap();
        }
        assert_eq!(
            cross_kv_preparation_pairs(),
            cfg.num_layers * 2,
            "denoise repetition must not reproject text K/V"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_cross_kv_runs_once_per_payload_and_preserves_small_fixture_output");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn per_token_timestep_forward_reduces_to_scalar_and_honors_pinned_tokens() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let latents = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(2, 2, 2, &dev).unwrap();
        let timestep = 833.0;
        let scalar = dit
            .forward(&latents, &context, timestep, &cos, &sin)
            .unwrap();
        let all_equal = Tensor::full(timestep as f32, (1, 8), &dev).unwrap();
        let tokenized = dit
            .forward_tokens(&latents, &all_equal, &context, &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&scalar, &tokenized) < 1e-5,
            "all-equal token timesteps must reduce to the scalar forward"
        );

        let mixed = Tensor::from_vec(
            vec![0f32, 0.0, 0.0, 0.0, 833.0, 833.0, 833.0, 833.0],
            (1, 8),
            &dev,
        )
        .unwrap();
        let pinned = dit
            .forward_tokens(&latents, &mixed, &context, &cos, &sin)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&tokenized, &pinned) > 1e-5,
            "zero-timestep pinned tokens must change the modulation path"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::per_token_timestep_forward_reduces_to_scalar_and_honors_pinned_tokens");
    }

    /// A conditioning source concatenated on the token axis extends the packed sequence, but the sliced
    /// target velocity keeps the target's shape — and the source actually couples into the target through
    /// self-attention (the packed target-slice differs from the target-only forward), with the source-id
    /// RoPE shifting the result. Mirrors the mlx `conditioning_source_preserves_target_shape` intent.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_source_preserves_target_shape_and_couples() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let dit = tiny_dit(&cfg, &dev);
        let hd = cfg.head_dim;
        let rope = WanRope::new(&cfg);
        let t = 700.0;

        let target = Tensor::randn(0f32, 1f32, (1, 16, 2, 4, 4), &dev).unwrap();
        let source = Tensor::randn(0f32, 1f32, (1, 16, 1, 4, 4), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();

        let (tok_t, grid_t) = dit.patch_embed_tokens(&target).unwrap();
        let (cos_t, sin_t) = rope.cos_sin(grid_t.0, grid_t.1, grid_t.2, &dev).unwrap();
        let (tok_s, grid_s) = dit.patch_embed_tokens(&source).unwrap();
        let (cos_s0, sin_s0) = rope.cos_sin(grid_s.0, grid_s.1, grid_s.2, &dev).unwrap();
        // source id 1 shifts the source segment's RoPE; the target stays id 0.
        let (cos_s, sin_s) = apply_source_id(&cos_s0, &sin_s0, 1.0, hd).unwrap();

        let l_t = grid_t.0 * grid_t.1 * grid_t.2;
        let tokens = Tensor::cat(&[&tok_s, &tok_t], 1).unwrap();
        let cos = Tensor::cat(&[&cos_s, &cos_t], 0).unwrap();
        let sin = Tensor::cat(&[&sin_s, &sin_t], 0).unwrap();
        let out = dit
            .forward_packed(&tokens, t, &context, &cos, &sin)
            .unwrap();
        let total = out.dim(1).unwrap();
        let target_tokens = out.narrow(1, total - l_t, l_t).unwrap();
        let vel = dit.unpatchify_tokens(&target_tokens, grid_t).unwrap();
        assert_eq!(
            vel.dims(),
            target.dims(),
            "target velocity keeps target shape"
        );

        // Coupling: the packed target-slice differs from the target-only forward (the source tokens
        // entered the target through self-attention).
        let solo = dit.forward(&target, &context, t, &cos_t, &sin_t).unwrap();
        assert!(
            tensor_max_abs_diff(&vel, &solo) > 1e-5,
            "a conditioning source must couple into the target velocity"
        );

        // The source-id RoPE matters: id 0 on the source segment yields a different target velocity.
        let cos0 = Tensor::cat(&[&cos_s0, &cos_t], 0).unwrap();
        let sin0 = Tensor::cat(&[&sin_s0, &sin_t], 0).unwrap();
        let out0 = dit
            .forward_packed(&tokens, t, &context, &cos0, &sin0)
            .unwrap();
        let vel0 = dit
            .unpatchify_tokens(&out0.narrow(1, total - l_t, l_t).unwrap(), grid_t)
            .unwrap();
        assert!(
            tensor_max_abs_diff(&vel, &vel0) > 1e-6,
            "source-id RoPE (id 1 vs id 0) must change the coupled velocity"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::packed_source_preserves_target_shape_and_couples");
    }

    /// The ported sc-6217 query-row chunking (sc-12434): forcing a tiny scores budget must split the
    /// query rows yet reproduce the single un-chunked pass to within [`CHUNK_PARITY_MAX_ABS`], since
    /// each query row's softmax is over all keys and independent of the other rows. This is the
    /// guarantee that stops the A14B self-attention from materializing the whole `[B,H,S,S]` block.
    /// Counting softmax invocations **through the production `sdpa_budgeted`** proves the render's own
    /// path chunks (one call per query block), so a regression back to a single materialized pass fails
    /// here, not just a silently-slower one.
    ///
    /// **Per-row independence is a statement about the math, not about the bits** (SC-15943). This
    /// asserted exact `0.0` until SC-15943: narrowing the query axis changes the GEMM `M` dimension
    /// (7 → 3/3/1 here), and candle's CPU `gemm` and cuBLAS are both free to select a different tiling
    /// and accumulation order at a different `M`. A different summation order over f32 perturbs the low
    /// bits, so bit-identity is not available on this path and never was — see [`CHUNK_PARITY_MAX_ABS`]
    /// for the measured distribution and bound, and `candle_gen::sdpa_budgeted_bhsd`'s own contract,
    /// which says the same thing.
    #[test]
    fn sdpa_chunks_query_rows_and_matches_single_pass() {
        use std::cell::Cell;
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 7usize, 4usize);
        let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let scale = (d as f64).powf(-0.5);
        let dtype = q.dtype();

        // Production default budget (ATTN_SCORES_BUDGET ≫ this size) is a single un-chunked pass. Pin
        // that rather than assume it: `single` is the reference both tolerance checks below compare
        // against, and the counting closure is wired only into the `sdpa_budgeted` calls, so nothing
        // else would notice if `single` itself started chunking. `sdpa_bhsd_impl` takes the un-chunked
        // branch iff `budget / (b·h·sk) >= sq`, i.e. `budget >= b·h·sk·sq` — so a `WAN_ATTN_SCORES_BUDGET`
        // override small enough to chunk the reference fails here loudly instead of being absorbed by
        // the tolerance (SC-15943).
        assert!(
            wan_self_attn_budget() >= b * h * s * s,
            "the reference pass must be un-chunked: budget {} < b·h·sk·sq {}",
            wan_self_attn_budget(),
            b * h * s * s
        );
        let single = sdpa(&q, &k, &v, scale).unwrap();

        // Drive the PRODUCTION `sdpa_budgeted` with a call-counting wrapper of the exact f32-upcast
        // softmax and tiny budgets. budget 42 → block = 42/(b·h·sk) = 42/14 = 3 → blocks 3,3,1 over
        // S=7 (3 calls); budget 1 → 7 single-row blocks (7 more calls). A regression that stopped
        // chunking would report 1 and fail. Each chunked result matches the single pass to
        // `CHUNK_PARITY_MAX_ABS` — a rounding-order difference, not a bit-identity (SC-15943).
        let calls = Cell::new(0usize);
        let counting = |scores: &Tensor| {
            calls.set(calls.get() + 1);
            softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(dtype)
        };
        let chunked = sdpa_budgeted(&q, &k, &v, scale, 42, counting).unwrap();
        assert_eq!(
            calls.get(),
            3,
            "budget 42 must split S=7 into 3 query-row blocks (3,3,1)"
        );
        let d_chunked = tensor_max_abs_diff(&single, &chunked);
        assert!(
            d_chunked < CHUNK_PARITY_MAX_ABS,
            "chunked attention diverged from the single pass: max|Δ| {d_chunked:e} ≥ {CHUNK_PARITY_MAX_ABS:e}"
        );
        let block1 = sdpa_budgeted(&q, &k, &v, scale, 1, counting).unwrap();
        assert_eq!(calls.get(), 10, "budget 1 adds 7 single-row blocks (3 + 7)");
        let d_block1 = tensor_max_abs_diff(&single, &block1);
        assert!(
            d_block1 < CHUNK_PARITY_MAX_ABS,
            "single-row chunks diverged from the single pass: max|Δ| {d_block1:e} ≥ {CHUNK_PARITY_MAX_ABS:e}"
        );

        // The production budget genuinely engages at the story's 832x480 A14B proof geometry
        // (h = 40, S ≈ 32,760, b = 1 under Lightning CFG-off): one query row's score contribution
        // already exceeds the budget, so `sdpa`'s Wan budget forces chunking there, and each resulting
        // block stays under candle's CUDA i32 element ceiling. sc-12894 tightened the budget below the
        // shared 1e9 ceiling to cap the denoise transient — so chunking engages harder, never less (the
        // budget-vs-ceiling invariants are the compile-time `const _` assertions by the const itself).
        let rows_per_query = 40 * 32_760usize;
        assert!(
            rows_per_query * 32_760 > WAN_SELF_ATTN_SCORES_BUDGET,
            "A14B 480p self-attention must be over budget (chunking engages)"
        );
        let block = WAN_SELF_ATTN_SCORES_BUDGET / rows_per_query;
        assert!(
            rows_per_query * block <= i32::MAX as usize,
            "each chunk's score block must stay under the CUDA i32 element ceiling"
        );
    }

    /// sc-12894 parity gate for the **bf16-softmax** lever (the `WAN_ATTN_SOFTMAX_BF16` knob). The
    /// chunk lever is a rounding-order effect bounded by [`CHUNK_PARITY_MAX_ABS`] (`1e-5`); the bf16
    /// softmax is a far coarser trade — it gives up the f32 upcast for half the per-chunk transient, so
    /// its bound below is `0.05`, nearly four orders wider. This bounds that trade against the actual
    /// CUDA kernels (bf16 matmul and softmax are CUDA-only — CPU has no bf16 matmul), so a regression
    /// that widened the gap (say a bf16 sum accumulator) is caught here and the delta the GPU render's
    /// PSNR check corroborates is quantified. The two paths must stay tightly correlated: the CUDA bf16 softmax still max-stabilizes
    /// and sums in f32, so only the `exp`/probs carry ~2^-8 bf16 rounding and the attention output — a
    /// convex combination of unit-scale values — tracks the f32 path to well within a distilled sampler's
    /// tolerance.
    #[cfg(feature = "cuda")]
    #[test]
    fn bf16_softmax_attention_matches_f32_within_tolerance() {
        let dev = Device::new_cuda(0).expect("cuda:0");
        let (b, h, s, d) = (1usize, 4usize, 96usize, 64usize);
        let mk = || {
            Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                .and_then(|t| t.to_dtype(DType::BF16))
                .unwrap()
        };
        let (q, k, v) = (mk(), mk(), mk());
        let scale = (d as f64).powf(-0.5);

        // The materialized helper: this compares two softmax closures, which the fused kernel
        // (taken by the flash-eligible helper on a flash build) would not call at all (SW-6130).
        let materialized = |softmax: &dyn Fn(&Tensor) -> Result<Tensor>| {
            candle_gen::sdpa_budgeted_bhsd_materialized(
                &q,
                &k,
                &v,
                scale,
                None,
                softmax,
                usize::MAX,
            )
        };
        let f32_path = materialized(&|scores: &Tensor| {
            softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)
        })
        .unwrap();
        let bf16_path = materialized(&|scores: &Tensor| softmax_last_dim(scores)).unwrap();

        // Compare in f32. bf16 has ~7-bit mantissa (step ~1/128 near 1.0); the attention output is a
        // convex combination of the (unit-scale) values, so a max-abs a few bf16 ULPs wide is expected
        // and acceptable — an order of magnitude tighter would demand the f32 upcast we are dropping.
        let a = f32_path.to_dtype(DType::F32).unwrap();
        let bpath = bf16_path.to_dtype(DType::F32).unwrap();
        let max_abs = tensor_max_abs_diff(&a, &bpath);
        eprintln!("[sc-12894] bf16-vs-f32 softmax attention max_abs = {max_abs:.5}");
        assert!(
            max_abs < 0.05,
            "bf16-softmax attention drifted {max_abs} from the f32 path (> 0.05 bf16 ULPs)"
        );
    }

    /// SW-7284 discriminator: one production-geometry Wan 2.x 14B DiT block (dim 5120, 40 heads x
    /// 128, the real 3-axis RoPE table over an 8x32x32 latent grid = 8192 tokens, 512 text tokens of
    /// cross-attention) on synthetic weights, on CUDA. The f32 block on the materialized path is the
    /// reference; the bf16 block runs once pinned to the materialized path (the pre-SW-6130 route,
    /// including Wan's f32-upcast softmax) and once through the shared router (FlashAttention-2).
    /// Compared on the block's residual update (`out - x`). Synthetic q/k RMS scales near 2 make the
    /// logits sharp.
    ///
    /// Declared criterion: flash is no worse than the old bf16 path, within a small margin —
    /// `flash_rel <= 1.1 * materialized_rel + 1e-3` and the same for max-abs (+1e-2).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_production_geometry_block_flash_matches_materialized() -> Result<()> {
        use candle_gen::fused_attention::{attention_path_counts, with_materialized_attention};
        let dev = Device::new_cuda(0)?;
        let mut cfg = TransformerConfig::t2v_14b();
        // The attention is the subject; a narrow FFN keeps the synthetic block cheap.
        cfg.ffn_dim = 1024;
        let d = cfg.dim;
        let mut m: HashMap<String, Tensor> = HashMap::new();
        let mut put = |k: &str, shape: &[usize], mean: f32, std: f32| {
            m.insert(
                k.to_string(),
                Tensor::randn(mean, std, shape, &Device::Cpu).unwrap(),
            );
        };
        put("scale_shift_table", &[1, 6, d], 0.0, 0.1);
        for attn in ["attn1", "attn2"] {
            for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
                put(&format!("{attn}.{leaf}.weight"), &[d, d], 0.0, 0.015);
                put(&format!("{attn}.{leaf}.bias"), &[d], 0.0, 0.01);
            }
            put(&format!("{attn}.norm_q.weight"), &[d], 2.0, 0.3);
            put(&format!("{attn}.norm_k.weight"), &[d], 2.0, 0.3);
        }
        put("norm2.weight", &[d], 1.0, 0.1);
        put("norm2.bias", &[d], 0.0, 0.1);
        put("ffn.net.0.proj.weight", &[cfg.ffn_dim, d], 0.0, 0.015);
        put("ffn.net.0.proj.bias", &[cfg.ffn_dim], 0.0, 0.01);
        put("ffn.net.2.weight", &[d, cfg.ffn_dim], 0.0, 0.03);
        put("ffn.net.2.bias", &[d], 0.0, 0.01);
        let block = |dtype: DType| -> Result<Block> {
            let weights = m
                .iter()
                .map(|(k, t)| Ok((k.clone(), t.to_device(&dev)?.to_dtype(dtype)?)))
                .collect::<Result<HashMap<_, _>>>()?;
            Block::new(&cfg, VarBuilder::from_tensors(weights, dtype, &dev))
        };
        let (f32_block, bf16_block) = (block(DType::F32)?, block(DType::BF16)?);

        let (ppf, pph, ppw) = (8usize, 32usize, 32usize);
        let s = ppf * pph * ppw;
        let (cos, sin) = WanRope::new(&cfg).cos_sin(ppf, pph, ppw, &dev)?;
        let x = Tensor::randn(0f32, 1.0, (1, s, d), &dev)?;
        let temb6 = Tensor::randn(0f32, 0.1, (1, 6, d), &dev)?;
        let context = Tensor::randn(0f32, 1.0, (1, 512, d), &dev)?;

        let update = |block: &Block, x: &Tensor| -> Result<Tensor> {
            let kv = block.prepare_cross_kv(&context.to_dtype(x.dtype())?)?;
            let out = block.forward_prepared(x, &temb6, &kv, &cos, &sin)?;
            out.to_dtype(DType::F32)? - x.to_dtype(DType::F32)?
        };
        let reference = with_materialized_attention(|| update(&f32_block, &x))?;
        let xb = x.to_dtype(DType::BF16)?;
        let materialized = with_materialized_attention(|| update(&bf16_block, &xb))?;
        let before = attention_path_counts();
        let fused = __model_proof_output!(update(&bf16_block, &xb))?;
        let routed = attention_path_counts().since(&before);
        assert!(
            routed.flash >= 2,
            "the bf16 block's self- and cross-attention must take the fused kernel (needs \
             candle-gen/flash-attn): {routed:?}"
        );

        let errors = |a: &Tensor| -> Result<(f32, f32)> {
            let diff = (a - &reference)?;
            let max = diff.abs()?.max_all()?.to_scalar::<f32>()?;
            let num = diff.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
            let den = reference.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
            Ok((num / den.max(f32::MIN_POSITIVE), max))
        };
        let (fr, fm) = errors(&fused)?;
        let (mr, mm) = errors(&materialized)?;
        println!(
            "wan block (S={s}, {} heads x {}, bf16) vs f32 materialized: flash rel-L2 {fr:.4e} \
             max|d| {fm:.4e}; bf16 materialized rel-L2 {mr:.4e} max|d| {mm:.4e}; routed {routed:?}",
            cfg.num_heads, cfg.head_dim
        );
        assert!(
            fr <= 1.1 * mr + 1e-3,
            "flash rel-L2 {fr} vs materialized {mr}"
        );
        assert!(
            fm <= 1.1 * mm + 1e-2,
            "flash max|d| {fm} vs materialized {mm}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cuda_production_geometry_block_flash_matches_materialized");
        Ok(())
    }
}

/// SW-6129: the Wan AdaLN sites (blocks, head, VACE head) are the shared fused AdaLN over the
/// exact former chain.
#[cfg(test)]
mod wan_adaln_route_tests {
    use super::*;

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, dev).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The pre-SW-6129 site, verbatim: `modulate(&ln_no_affine(&hf, eps)?, scale, shift)?.to_dtype(dt)`.
    fn former(hf: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor, dt: DType) -> Tensor {
        let n = ln_no_affine(hf, eps).unwrap();
        n.broadcast_mul(&(scale + 1.0).unwrap())
            .unwrap()
            .broadcast_add(shift)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
    }

    /// The f32 stream from a `[B, S, dim]` hidden in `dt` and f32 modulation strided out of a
    /// `[B, 6, dim]` table (per sample) or `[B, S, 6, dim]` (per token), as `forward_prepared` builds.
    #[allow(clippy::type_complexity)]
    fn operands(dim: usize, per_token: bool, dt: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let (b, s) = (2usize, 37usize);
        let hf = values(&[b, s, dim], 1, 3.0, 0.2, dev)
            .to_dtype(dt)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let (scale, shift) = if per_token {
            let mods = values(&[b, s, 6, dim], 2, 0.5, 0.0, dev);
            let m = |i| mods.narrow(2, i, 1).unwrap().squeeze(2).unwrap();
            (m(1), m(0))
        } else {
            let mods = values(&[b, 6, dim], 3, 0.5, 0.0, dev);
            let m = |i| mods.narrow(1, i, 1).unwrap();
            (m(1), m(0))
        };
        (hf, scale, shift)
    }

    /// CPU: bit-identical to the former site at Wan 1.3B / 14B widths, bf16 and f32 streams,
    /// per-sample and per-token modulation.
    #[test]
    fn wan_adaln_matches_the_former_chain() {
        for dim in [1536usize, 5120] {
            for dt in [DType::BF16, DType::F32, DType::F16] {
                for per_token in [false, true] {
                    let (hf, scale, shift) = operands(dim, per_token, dt, &Device::Cpu);
                    let got = wan_adaln(&hf, 1e-6, &scale, &shift, dt).unwrap();
                    assert_eq!(got.dtype(), dt);
                    assert_eq!(
                        bits(&got),
                        bits(&former(&hf, 1e-6, &scale, &shift, dt)),
                        "dim={dim} {dt:?} per_token={per_token}"
                    );
                }
            }
        }
    }

    /// CUDA bf16: every Wan AdaLN form takes the fused kernel and is bit-identical to the
    /// switch-off reference (the former chain on the device).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 2;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        for per_token in [false, true] {
            let (hf, scale, shift) = operands(5120, per_token, DType::BF16, &dev);
            let run = || {
                Tensor::cat(
                    &[
                        wan_adaln(&hf, 1e-6, &scale, &shift, DType::BF16).unwrap(),
                        wan_adaln(&hf, 1e-6, &shift, &scale, DType::BF16).unwrap(),
                    ],
                    0,
                )
                .unwrap()
            };
            ADALN_PATH.set_enabled(Some(true));
            let start = ADALN_PATH.thread_counts();
            let fused = run();
            let on = ADALN_PATH.thread_counts().since(&start);
            assert_eq!((on.fused, on.reference_total()), (CALLS, 0), "{on}");
            ADALN_PATH.set_enabled(Some(false));
            let start = ADALN_PATH.thread_counts();
            let reference = run();
            let off = ADALN_PATH.thread_counts().since(&start);
            ADALN_PATH.set_enabled(Some(true));
            assert_eq!(off.reference_for("disabled"), CALLS, "{off}");
            let (f, r) = (bits(&fused), bits(&reference));
            let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
            println!(
                "wan adaln (bf16, dim 5120, per_token={per_token}): {mismatches} of {} differ; on {on}, off {off}",
                f.len()
            );
            assert_eq!(mismatches, 0);
        }
    }
}

#[cfg(test)]
mod parity_tests {
    //! Pin the unified trainable [`WanTransformer`] (in [`OpMode::Composable`] with zero-init
    //! adapters) to the stock [`OpMode::Fused`] inference forward, verify the [`AdaptLoraHost`]
    //! projection surface, and guard M4 unified-graph update + checkpoint resume parity.
    use super::*;
    use crate::rope::WanRope;
    use candle_gen::candle_core::{Device, Tensor};
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_gen::gen_core::train::{NetworkType, TrainingConfig};
    use candle_gen::op_mode::{with_op_mode, OpMode};
    use candle_gen::train::checkpoint::{load_resume, save_resume};
    use candle_gen::train::flow_match::{
        build_batch, install_adapt_adapters, weighted_velocity_loss,
    };
    use candle_gen::train::gradient_checkpoint::checkpointed_backward;
    use candle_gen::train::lora::{
        build_adapt_lora_targets, freeze_adapt_adapters, thaw_adapt_adapters,
    };
    use candle_gen::train::optim::TrainOptimizer;
    use candle_gen::train::taehv::splitmix_uniform;
    use std::collections::HashMap;

    /// A tiny Wan-shaped config (head_dim 128, 1 head, 2 layers, z16) — exercises every training
    /// and inference path cheaply on CPU.
    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            in_channels: 16,
            out_channels: 16,
            num_layers: 2,
            num_heads: 1,
            head_dim: 128,
            dim: 128,
            ffn_dim: 256,
            freq_dim: 256,
            text_dim: 64,
            patch: (1, 2, 2),
            eps: 1e-6,
            rope_theta: 10000.0,
            rope_max_seq_len: 1024,
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn vendored_dit_matches_stock_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut trainable = WanTransformer::new(&cfg, vb.clone()).unwrap();
        let stock = WanTransformer::new(&cfg, vb).unwrap();
        for v in vm.all_vars() {
            v.set(&Tensor::randn(0f32, 0.1f32, v.dims(), &dev).unwrap())
                .unwrap();
        }
        let suffixes: Vec<String> = WAN_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        let _set = build_adapt_lora_targets(&mut trainable, &suffixes, 4, 8.0, 7, &dev).unwrap();

        // latent [1,16,1,4,4] → patch (1,2,2) → 2×2 = 4 image tokens; tiny 3-token text context.
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 1, 4, 4), &dev).unwrap();
        let umt5 = Tensor::randn(0f32, 1f32, (1, 3, cfg.text_dim), &dev).unwrap();
        let (ppf, pph, ppw) = (1usize, 2usize, 2usize);
        let (cos, sin) = WanRope::new(&cfg).cos_sin(ppf, pph, ppw, &dev).unwrap();

        let y_train = with_op_mode(OpMode::Composable, || {
            let ctx = trainable.embed_text(&umt5)?;
            trainable.forward(&latent, &ctx, 500.0, &cos, &sin)
        })
        .unwrap();
        let ctx_s = stock.embed_text(&umt5).unwrap();
        let y_s = stock.forward(&latent, &ctx_s, 500.0, &cos, &sin).unwrap();

        assert_eq!(y_train.dims(), y_s.dims());
        let diff = (y_train - y_s)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-5,
            "composable Wan DiT diverged from stock inference by {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::parity_tests::vendored_dit_matches_stock_forward"
        );
    }

    /// The [`AdaptLoraHost`] walk reaches exactly `4 × 2 × num_layers` projections — the four
    /// attention projections in both `attn1` (self) and `attn2` (cross) of every block.
    #[test]
    fn lora_host_visits_every_attention_projection() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut model = WanTransformer::new(&cfg, vb).unwrap();
        let mut paths: Vec<String> = Vec::new();
        model
            .visit_adapt_lora_mut(&mut |path, _lin| {
                paths.push(path.to_string());
                Ok(())
            })
            .unwrap();
        assert_eq!(paths.len(), 4 * 2 * cfg.num_layers);
        for suffix in WAN_ATTN_TARGETS {
            assert!(
                paths
                    .iter()
                    .any(|p| p == suffix || p.ends_with(&format!(".{suffix}"))),
                "no visited projection matched suffix {suffix}"
            );
        }
        assert!(paths.contains(&"blocks.0.attn1.to_q".to_string()));
        assert!(paths.contains(&"blocks.0.attn2.to_out.0".to_string()));
    }

    /// Permanent M4 unified-graph proof: verifies trainable/frozen sets (LoRA & LoKr, freeze/thaw
    /// toggles), unchanged frozen base weights, dense vs gradient-checkpointed 2-step AdamW update
    /// delta parity (with `FrozenProjectionPack` and `prepare_training_context`), and checkpoint
    /// save/resume parity against uninterrupted 2-step execution.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn m4_unified_graph_two_step_update_and_resume_parity() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb_init = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let _template = WanTransformer::new(&cfg, vb_init).unwrap();
        let mut sorted_keys: Vec<String> = vm.data().lock().unwrap().keys().cloned().collect();
        sorted_keys.sort();
        let base_weights: HashMap<String, Tensor> = sorted_keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let dims = vm.data().lock().unwrap()[k].dims().to_vec();
                let t = splitmix_uniform(&dims, 1000 + i as u64, 0.1, 0.0, &dev).unwrap();
                (k.clone(), t)
            })
            .collect();
        let snapshot_base = |weights: &HashMap<String, Tensor>| -> HashMap<String, Vec<f32>> {
            weights
                .iter()
                .map(|(k, t)| {
                    (
                        k.clone(),
                        t.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                    )
                })
                .collect()
        };
        let initial_base_snapshot = snapshot_base(&base_weights);
        let suffixes: Vec<String> = WAN_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();

        let x0_1 = splitmix_uniform(&[1, cfg.in_channels, 1, 4, 4], 101, 1.0, 0.0, &dev).unwrap();
        let noise_1 =
            splitmix_uniform(&[1, cfg.in_channels, 1, 4, 4], 102, 1.0, 0.0, &dev).unwrap();
        let x0_2 = splitmix_uniform(&[1, cfg.in_channels, 1, 4, 4], 103, 1.0, 0.0, &dev).unwrap();
        let noise_2 =
            splitmix_uniform(&[1, cfg.in_channels, 1, 4, 4], 104, 1.0, 0.0, &dev).unwrap();
        let umt5 = splitmix_uniform(&[1, 3, cfg.text_dim], 105, 1.0, 0.0, &dev).unwrap();
        let (cos, sin) = WanRope::new(&cfg).cos_sin(1, 2, 2, &dev).unwrap();
        let steps_data = [(&x0_1, &noise_1, 0.6_f64), (&x0_2, &noise_2, 0.3_f64)];
        let max_abs = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        for net in [NetworkType::Lora, NetworkType::Lokr] {
            let train_cfg = TrainingConfig {
                network_type: net,
                rank: 4,
                alpha: 8.0,
                optimizer: "adamw".into(),
                learning_rate: 1e-2,
                weight_decay: 0.01,
                seed: 42,
                ..Default::default()
            };

            let build_model = |seed: u64| {
                let mut m = WanTransformer::new(
                    &cfg,
                    VarBuilder::from_tensors(base_weights.clone(), DType::F32, &dev),
                )
                .unwrap();
                let set =
                    install_adapt_adapters(&mut m, &train_cfg, &suffixes, seed, &dev).unwrap();
                m.prepare_training().unwrap();
                let ctx = m.prepare_training_context(&umt5).unwrap();
                (m, set, ctx)
            };

            let (mut dense_m, dense_set, dense_ctx) = build_model(42);
            let (ckpt_m, ckpt_set, ckpt_ctx) = build_model(42);

            // Verify trainable/frozen adapter surface and freeze/thaw toggles.
            let expected_per_proj = match net {
                NetworkType::Lora => 2,
                NetworkType::Lokr => 3,
            };
            assert_eq!(
                dense_set.named_vars().len(),
                4 * 2 * cfg.num_layers * expected_per_proj
            );
            freeze_adapt_adapters(&mut dense_m).unwrap();
            dense_m
                .visit_adapt_lora_mut(&mut |path, lin| {
                    assert!(lin.has_trainable_adapter(), "{path} must carry adapter");
                    assert!(lin.is_trainable_frozen(), "{path} must freeze");
                    Ok(())
                })
                .unwrap();
            thaw_adapt_adapters(&mut dense_m).unwrap();
            dense_m
                .visit_adapt_lora_mut(&mut |path, lin| {
                    assert!(!lin.is_trainable_frozen(), "{path} must thaw");
                    Ok(())
                })
                .unwrap();

            let dense_init: Vec<Tensor> = dense_set
                .vars
                .iter()
                .map(|v| v.as_tensor().detach().copy().unwrap())
                .collect();
            let ckpt_init: Vec<Tensor> = ckpt_set
                .vars
                .iter()
                .map(|v| v.as_tensor().detach().copy().unwrap())
                .collect();

            let mut dense_opt =
                TrainOptimizer::from_config("adamw", dense_set.vars.clone(), 1e-2, 0.01).unwrap();
            let mut ckpt_opt =
                TrainOptimizer::from_config("adamw", ckpt_set.vars.clone(), 1e-2, 0.01).unwrap();

            let tmp_dir = tempfile::tempdir().unwrap();
            let mut resume_path = None;

            let run_ckpt_step = |m: &WanTransformer,
                                 ctx: &Tensor,
                                 vars: &[candle_gen::candle_core::Var],
                                 x0: &Tensor,
                                 noise: &Tensor,
                                 t: f64| {
                let (x_t, target) = build_batch(x0, noise, t).unwrap();
                let ts = t * 1000.0;
                with_op_mode(OpMode::Composable, || {
                    let (h, mctx) = m.forward_pre_main(&x_t, ts).unwrap();
                    let hd = h.detach();
                    let mut segs = m.main_block_segments(&mctx, ctx, &cos, &sin);
                    let target_c = target.clone();
                    let mctx_ref = &mctx;
                    segs.push(Box::new(move |st: &[Tensor]| {
                        let v = m.velocity_out(&st[0], mctx_ref)?;
                        Ok(vec![weighted_velocity_loss(&v, &target_c, None, false)?])
                    }));
                    checkpointed_backward(&segs, std::slice::from_ref(&hd), vars).unwrap()
                })
            };

            for (step_idx, &(x0, noise, t)) in steps_data.iter().enumerate() {
                let (x_t, target) = build_batch(x0, noise, t).unwrap();
                let ts = t * 1000.0;

                let (dense_loss, dense_grads) = with_op_mode(OpMode::Composable, || {
                    let v = dense_m.forward(&x_t, &dense_ctx, ts, &cos, &sin).unwrap();
                    let loss = weighted_velocity_loss(&v, &target, None, false).unwrap();
                    let val = loss.to_scalar::<f32>().unwrap();
                    let grads = loss.backward().unwrap();
                    (val, grads)
                });
                let (ckpt_loss, ckpt_grads) =
                    run_ckpt_step(&ckpt_m, &ckpt_ctx, &ckpt_set.vars, x0, noise, t);

                assert!(
                    (dense_loss - ckpt_loss).abs() < 1e-5,
                    "{net:?} step {step_idx}: dense loss {dense_loss} vs ckpt {ckpt_loss}"
                );
                for (dv, cv) in dense_set.vars.iter().zip(&ckpt_set.vars) {
                    let dg = dense_grads.get(dv.as_tensor()).unwrap();
                    let cg = ckpt_grads.get(cv.as_tensor()).unwrap();
                    let gd = max_abs(dg, cg);
                    assert!(gd < 1e-5, "{net:?} step {step_idx}: grad diff {gd}");
                }

                dense_opt.step(&dense_grads).unwrap();
                ckpt_opt.step(&ckpt_grads).unwrap();

                if step_idx == 0 {
                    resume_path = Some(
                        save_resume(
                            tmp_dir.path(),
                            "wan-m4-perm",
                            1,
                            1,
                            &ckpt_opt,
                            &ckpt_set,
                            &train_cfg,
                            "fp-m4-perm",
                        )
                        .unwrap(),
                    );
                }
            }

            // Dense vs gradient-checkpointed 2-step update delta parity.
            let mut max_delta_diff = 0.0f32;
            let mut max_update_mag = 0.0f32;
            for ((dv, di), (cv, ci)) in dense_set
                .vars
                .iter()
                .zip(&dense_init)
                .zip(ckpt_set.vars.iter().zip(&ckpt_init))
            {
                let d_delta = (dv.as_tensor() - di).unwrap();
                let c_delta = (cv.as_tensor() - ci).unwrap();
                max_delta_diff = max_delta_diff.max(max_abs(&d_delta, &c_delta));
                max_update_mag = max_update_mag.max(
                    c_delta
                        .abs()
                        .unwrap()
                        .max_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap(),
                );
            }
            assert!(
                max_update_mag > 1e-4,
                "{net:?}: non-trivial update expected"
            );
            assert!(
                max_delta_diff < 1e-5,
                "{net:?}: dense vs ckpt delta diff {max_delta_diff}"
            );

            // Frozen base weights must remain untouched.
            assert_eq!(snapshot_base(&base_weights), initial_base_snapshot);

            // Resume after step 1 into a fresh WanTransformer + fresh TrainOptimizer and run step 2.
            let (resumed_m, resumed_set, resumed_ctx) = build_model(999);
            let mut resumed_opt =
                TrainOptimizer::from_config("adamw", resumed_set.vars.clone(), 1e-2, 0.01).unwrap();
            let meta = load_resume(
                resume_path.as_ref().unwrap(),
                &mut resumed_opt,
                &resumed_set,
                &train_cfg,
                "fp-m4-perm",
            )
            .unwrap();
            assert_eq!((meta.step, meta.update_idx), (1, 1));
            let (_, resumed_grads) = run_ckpt_step(
                &resumed_m,
                &resumed_ctx,
                &resumed_set.vars,
                &x0_2,
                &noise_2,
                0.3,
            );
            resumed_opt.step(&resumed_grads).unwrap();

            for (cv, rv) in ckpt_set.vars.iter().zip(&resumed_set.vars) {
                let rd = max_abs(cv.as_tensor(), rv.as_tensor());
                assert!(rd < 1e-6, "{net:?}: resume diff {rd}");
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::parity_tests::m4_unified_graph_two_step_update_and_resume_parity"
        );
    }
}
