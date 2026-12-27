//! The Krea 2 dense single-stream DiT (`Krea2Transformer2DModel` / reference `mmdit.py`
//! `SingleStreamDiT`) forward. Port of `mlx-gen-krea`'s `transformer/mod.rs`.
//!
//! ```text
//!   img_in:        img tokens = Linear(patchify(latent, p=2))          [b, img_len, 6144]
//!   time_embed:    t   = Linear(GELU(Linear(sinusoid(timestep))))      [b, 1, 6144]
//!   time_mod_proj: tvec = Linear(GELU(t))                              [b, 1, 6·6144]   (shared modulation)
//!   text_fusion:   ctx = aggregate(stacked 12 Qwen3-VL layers)         [b, cap, 2560]
//!   txt_in:        ctx = Linear(GELU(Linear(RMSNorm(ctx))))            [b, cap, 6144]
//!   combined = [ctx ; img]                                            [b, cap+img_len, 6144]
//!   28× transformer_blocks (gated single-stream, DoubleSharedModulation, 3-axis RoPE)
//!   final_layer:   (1+scale)·RMSNorm(x) + shift → Linear(6144→64)      [b, cap+img_len, 64]
//!   slice image tokens → unpatchify                                   → velocity [b, 16, H, W]
//! ```
//!
//! Per-sample `B = 1`: the text stream arrives already trimmed to its valid length (the candle
//! tokenizer emits no padding) and the whole sequence runs **unmasked**.

pub mod block;
pub mod rope;

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationAction, BlockPerturbationPolicy,
    BlockStackConfig, BlockStackDiagnostics, BlockStackHooks, BlockStackLayout, BranchKind,
    BranchSet, CandleBlockStack, NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Result, Tensor};
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::AttnPerturbationSerde;
use candle_gen::gen_core::NagConfig;
use candle_gen::quant::{AdaptLinear, Nvfp4Context};
use candle_gen::train::gradient_checkpoint::Segment;
use candle_gen::train::lora::AdaptLoraHost;
#[cfg(test)]
use candle_gen::BlockPlan;

use crate::adapters::{PhaseAdapterBindings, PhaseAdapterSelection, PhaseAdapterTopology};
use crate::config::Krea2Config;
use crate::loader::{linear, linear_detect, linear_detect_planned, Weights};
use crate::nvfp4_dit::{DitPlan, Nvfp4Report};
use crate::quant::QLinear;
use block::{RmsScale, SingleStreamBlock, TextFusionTransformer};
use candle_gen::fused_attention::PvPrecision;
use rope::RopeTables;

/// Extract the Krea `perturb_after_prefix` token offset from a resolved [`BlockPerturbationAction`].
///
/// Honors [`AttnPerturbationSerde::PagPrefix`] (returning `Some(prefix_len)`) and
/// [`AttnPerturbationSerde::StgBypass`] (returning `Some(0)`, identity bypass for all tokens),
/// while leaving unperturbed or non-attention actions as `None`.
fn krea_perturb_after_prefix(action: BlockPerturbationAction) -> Option<usize> {
    // Block actions carry only the serializable perturbations (`PagPrefix`, `StgBypass`).
    match action {
        BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix { prefix_len }) => {
            Some(prefix_len)
        }
        BlockPerturbationAction::Attention(AttnPerturbationSerde::StgBypass) => Some(0),
        _ => None,
    }
}

/// Default LoRA target suffixes — the single-stream blocks' attention projections (`to_out.0` is the
/// first element of diffusers' `to_out` `ModuleList`, so the suffix literally carries the `.0`). With
/// 28 blocks this is the **112-target** default surface the MLX trainer uses (sc-7577); `to_gate` and
/// the SwiGLU FFN are intentionally not in the default set.
pub const KREA_ATTN_TARGETS: [&str; 4] = ["to_q", "to_k", "to_v", "to_out.0"];

/// The attention-scores element budget the Krea control **activation-chunking rung** (sc-11745) uses
/// once the fit-gate engages it ([`Krea2ControlPaths::chunk_attention`](crate::control_provider)). At
/// `128 Mi` elements each per-block joint `[ctx; img]` scores (and probs) block is ≤ ~256 MiB in bf16 —
/// ~8× under the i32 guard ([`candle_gen::ATTN_SCORES_BUDGET`], `1e9`) — so a 1024² render (per-block
/// scores ~8.9e8 elems: 48 heads × ~4.3k joint tokens²) splits into ~7 query-row chunks, trading a
/// small speed cost for the bounded activation peak. **Only** applied when the fit-gate flips the knob;
/// on a card with headroom the forward runs unchunked at the i32-guard budget (full speed). Set via
/// [`Krea2Transformer::set_attention_budget`] / [`crate::control::ControlBranch::set_attention_budget`]
/// and consumed by `sdpa_diff_budgeted` / [`GatedAttention`](block::GatedAttention).
pub const KREA_ATTN_CHUNK_BUDGET: usize = 128 * 1024 * 1024;

/// Composable `+1` RMSNorm — the differentiable twin of [`crate::loader::rms_scale`]. `weight` is
/// the pre-folded `scale + 1` f32 tensor; the reduction runs in f32 (the reference upcasts) and the
/// result is cast back to `x`'s dtype. Shared with [`crate::control`]'s `Var`-backed branch blocks.
pub(crate) fn rms_scale_diff(x: &Tensor, weight_f32: &Tensor, eps: f64) -> Result<Tensor> {
    candle_gen::train::profile::span("norm_forward", x.device(), || {
        candle_gen::train::norm::rms_norm_diff(x, weight_f32, eps)
    })
}

/// The sequence-major GQA kv broadcast (`[b,s,hkv,hd] → [b,s,hkv·groups,hd]`) matching the inference
/// block's (reference `enable_gqa`); shared with [`crate::control`] (sc-27283).
pub(crate) use candle_gen::attention::repeat_kv_bshd as repeat_kv;

/// Bidirectional, unmasked scaled-dot-product attention with differentiable standard softmax,
/// honoring query-row chunking `budget`. Shared with [`crate::control`]'s `Var`-backed branch blocks.
pub(crate) fn sdpa_diff_budgeted(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    budget: usize,
) -> Result<Tensor> {
    candle_gen::train::profile::span("attention_forward", q.device(), || {
        candle_gen::fused_attention::training_sdpa_standard_bhsd(
            q,
            k,
            v,
            scale,
            None,
            AttentionPlan::budgeted(candle_gen::attention::attention_budget_from_usize(budget)),
        )
        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))
    })
}

/// The constants the single-stream stack + final layer need, computed once in
/// [`Krea2Transformer::forward_pre_main`] and threaded (cloned) into the per-block segments / the
/// loss segment. None of these carry a trainable factor, so they are the detached boundary of the
/// checkpointed backward.
pub struct MainCtx {
    pub(crate) tvec: Tensor, // [b, 1, 6·hidden] shared modulation
    pub(crate) rcos: Tensor, // joint RoPE cos table
    pub(crate) rsin: Tensor, // joint RoPE sin table
    t: Tensor,               // [b, 1, hidden] for the final SimpleModulation
    pub(crate) cap_len: usize,
    pub(crate) img_len: usize,
    ht: usize,
    wt: usize,
    latent_ch: usize,
    patch: usize,
}

/// Request-owned base/control conditioning. The text-fusion projection, joint RoPE, and encoded
/// control-image tokens do not vary with Euler time or seed, so the control provider prepares them
/// once before entering its denoise loop.
#[derive(Clone)]
pub(crate) struct PreparedControlConditioning {
    lifecycle: Arc<()>,
    context: Tensor,
    pub(crate) ctrl_tokens: Tensor,
    cap_len: usize,
    img_len: usize,
    ht: usize,
    wt: usize,
    latent_ch: usize,
    dtype: DType,
    device: candle_gen::candle_core::DeviceLocation,
    rcos: Tensor,
    rsin: Tensor,
}

/// Frozen caption output owned by one installed model lifecycle. No evolving joint
/// state or image/time-dependent activation is retained here.
#[derive(Clone)]
pub(crate) struct PreparedCaption {
    context: Tensor,
    lifecycle: Arc<()>,
}

impl PreparedCaption {
    pub(crate) fn resident_bytes(&self) -> usize {
        self.context.elem_count() * self.context.dtype().size_in_bytes()
    }
    pub(crate) fn to_storage_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            context: self.context.to_device(device)?,
            lifecycle: self.lifecycle.clone(),
        })
    }
}

fn request_attention_plan<'a>(
    scores_budget: usize,
    cancel: &'a candle_gen::gen_core::CancelFlag,
) -> AttentionPlan<'a> {
    AttentionPlan::budgeted(candle_gen::attention::attention_budget_from_usize(
        scores_budget,
    ))
    .with_cancel(cancel)
}

/// `(text tokens, target rows, target columns, each reference's rows and columns)`.
type RopeGeometry = (usize, usize, usize, Vec<(usize, usize)>);

/// The Krea 2 single-stream DiT.
pub struct Krea2Transformer {
    #[cfg(test)]
    caption_projection_calls: AtomicUsize,
    lifecycle: Arc<()>,
    conditioning_preparable: bool,
    attn_budget: usize,
    cfg: Krea2Config,
    device: Device,
    dtype: DType,
    img_in: QLinear,
    time_embed_l1: QLinear,
    time_embed_l2: QLinear,
    time_mod_proj: QLinear,
    txt_in_norm: RmsScale,
    txt_in_l1: QLinear,
    txt_in_l2: QLinear,
    text_fusion: TextFusionTransformer,
    blocks: TransformerBlocks,
    final_norm: RmsScale,
    final_linear: QLinear,
    final_sstable: Tensor, // [1, 2, hidden]
    phase_adapters: PhaseAdapterBindings,
    /// Per-render RoPE-table cache (sc-8992 / F-012, made multi-entry in sc-11201 / F-089). The joint
    /// `(cos, sin)` table depends only on the fixed geometry `(cap_len, ht, wt, reference grids)` — not on the
    /// flow time / the current latent — so it is identical across every denoise step. Keyed on that
    /// geometry; hits Arc-clone the stored handles. Bounded to a few entries so the two true-CFG legs
    /// (cond + uncond, which usually differ in `cap_len`) stay resident and don't evict each other.
    rope_cache: RopeCache<RopeGeometry, (Tensor, Tensor)>,
    /// The `int8_attention` engine option (SW-6131): `Some(pv)` runs the single-stream blocks'
    /// attention through the opt-in, lossy INT8 QK kernel
    /// ([`candle_gen::fused_attention::with_int8_attention_config`]) with that `P·V` mode instead
    /// of FlashAttention. `None` (the default) is off; see [`Self::set_int8_attention`].
    int8_attention: Option<PvPrecision>,
    /// Target device for 1-block-window training block swap (`SW-7433`). When `Some(dev)`, the
    /// frozen base weights of [`Self::blocks`] are resident on CPU host memory while trainable
    /// adapter `Var`s stay resident on `dev`.
    block_swap_device: Option<Device>,
}

thread_local! {
    /// The generator-level `int8_attention` engine option for the render running on this thread
    /// (see [`with_dit_int8_attention`]); the DiT's own [`Krea2Transformer::set_int8_attention`]
    /// takes precedence when set.
    static DIT_INT8_ATTENTION: std::cell::Cell<Option<PvPrecision>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` (one render) with the `int8_attention` engine option set to `mode` for every
/// [`Krea2Transformer`] denoise forward on this thread; restores the previous value on exit and
/// unwind. Only the single-stream block attention is affected — the text encoder, the
/// request-once text fusion and the VAE keep their attention routes.
pub(crate) fn with_dit_int8_attention<T>(mode: Option<PvPrecision>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<PvPrecision>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIT_INT8_ATTENTION.set(self.0);
        }
    }
    let _restore = Restore(DIT_INT8_ATTENTION.replace(mode));
    f()
}

/// Request-owned conditioning that is invariant throughout a Krea denoise trajectory.  The text
/// fusion/projection and joint RoPE only depend on the admitted context and target geometry; keeping
/// them here prevents every Euler step (and every image in a batched request) from rebuilding them.
///
/// The latent itself deliberately remains outside this value: its image tokens and timestep modulation
/// change at every step.  `forward_prepared*` validates that those changing inputs still match the
/// request geometry that admitted this state before doing any denoise work.
#[derive(Clone)]
pub(crate) struct PreparedConditioning {
    context: Tensor,
    cap_len: usize,
    ht: usize,
    wt: usize,
    img_len: usize,
    latent_ch: usize,
    dtype: DType,
    device: candle_gen::candle_core::DeviceLocation,
    rcos: Tensor,
    rsin: Tensor,
    refs: Vec<Tensor>,
    nag: Option<PreparedNag>,
}

/// The negative prompt bound to the positive conditioning of the same target.
#[derive(Clone)]
struct PreparedNag {
    config: NagConfig,
    text: Tensor,
    layout: NagLayout,
}

impl PreparedConditioning {
    /// Bind the negative caption to the same target trajectory; CFG alone retains a second prep.
    pub(crate) fn bind_negative(
        mut self,
        negative: Option<Self>,
        nag: Option<&NagConfig>,
    ) -> candle_gen::Result<(Self, Option<Self>)> {
        let Some(config) = nag else {
            return Ok((self, negative));
        };
        let negative = negative.ok_or_else(|| {
            candle_gen::CandleError::Msg("active NAG requires prepared negative text".into())
        })?;
        self.rcos = Tensor::cat(
            &[&self.rcos, &negative.rcos.narrow(1, 0, negative.cap_len)?],
            1,
        )?;
        self.rsin = Tensor::cat(
            &[&self.rsin, &negative.rsin.narrow(1, 0, negative.cap_len)?],
            1,
        )?;
        let layout = NagLayout::joint([
            NagSpan::positive(self.cap_len),
            NagSpan::shared(self.ref_len()?),
            NagSpan::target(self.img_len),
            NagSpan::negative(negative.cap_len),
        ])?;
        self.nag = Some(PreparedNag {
            config: config.clone(),
            text: negative.context,
            layout,
        });
        Ok((self, None))
    }

    /// Reference tokens between the text and the target.
    fn ref_len(&self) -> Result<usize> {
        self.refs.iter().map(|tokens| tokens.dim(1)).sum()
    }

    fn block_guidance(&self, perturb: Option<usize>) -> block::BlockGuidance<'_> {
        match &self.nag {
            Some(nag) => block::BlockGuidance::Nag(AttnNag {
                layout: &nag.layout,
                config: &nag.config,
            }),
            None => block::BlockGuidance::Ordinary(perturb),
        }
    }

    fn joint_tokens(&self, target: &Tensor) -> Result<Tensor> {
        if self.nag.is_none() && self.refs.is_empty() {
            return Tensor::cat(&[&self.context, target], 1);
        }
        let mut parts = Vec::with_capacity(self.refs.len() + 3);
        parts.push(&self.context);
        parts.extend(&self.refs);
        parts.push(target);
        if let Some(nag) = &self.nag {
            parts.push(&nag.text);
        }
        Tensor::cat(&parts, 1)
    }
}

#[cfg(test)]
static PREPARED_CONDITIONING_BUILDS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn prepared_conditioning_builds() -> usize {
    PREPARED_CONDITIONING_BUILDS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_prepared_conditioning_builds() {
    PREPARED_CONDITIONING_BUILDS.store(0, Ordering::Relaxed);
}

/// Trunk-block residency. The normal path keeps every block resident. The constrained-card path
/// retains the read-only mmap and materializes only the current window of blocks on the compute
/// device, driven by [`candle_gen::block_window::run_windowed`] (SC-15792). The per-block
/// `Device::synchronize()` this arm used to carry is gone: SC-15791 ablated it at **1.00x** peak on
/// both the live and reserved counters, so it bought nothing per window. The synchronize that does
/// matter runs once per forward instead of once per block — 1 per denoise step rather than 28 — and
/// the driver owns it, on every exit path including cancellation and failure.
enum TransformerBlocks {
    Resident(Vec<SingleStreamBlock>),
    Streamed(std::sync::Arc<Weights>),
}

/// The shipped rung-4 window for the Candle realization: **one block**.
///
/// This deliberately contradicts MLX, where SC-15744 recommended 2–4 to amortize page-cache re-reads.
/// SC-16096 invalidated SC-15791's original timing mechanism by replacing per-window format
/// conversion with device-format sidecars. SC-16154 therefore measured the new path rather than
/// inheriting the old answer: release build, real q4 packed weights, 12 balanced interleaved samples
/// per window on device 0 of a 2× RTX PRO 6000 Blackwell host (**95.6 GiB VRAM per GPU**), with
/// sidecar preparation and a full warm-up excluded from the clock.
///
/// | window | median step | full min–max spread | paired mean delta vs 1 (95% CI) |
/// |---:|---:|---:|---:|
/// | 1 | 2.0423 s | 1.6311–2.3491 s | reference |
/// | 2 | 2.0027 s | 1.6234–2.4844 s | +0.0416 s (-0.0984–+0.1817) |
/// | 4 | 1.9914 s | 1.6957–2.4211 s | -0.0091 s (-0.1403–+0.1222) |
/// | 8 | 1.8468 s | 1.7265–2.2018 s | -0.0651 s (-0.2120–+0.0818) |
/// | 15 | 1.9286 s | 1.7662–2.4683 s | +0.0193 s (-0.1461–+0.1847) |
/// | 30 | 2.0813 s | 1.7697–2.6964 s | +0.1911 s (+0.0298–+0.3524) |
///
/// **Paired time is flat through window 15 and increasing at window 30.** Every window 2–15
/// confidence interval includes zero. Window 30 is +191 ms slower within round and its interval
/// excludes zero; the fitted median gradient across all windows is +2.0 ms per additional block.
/// Window 8's apparent -9.6% median is not a demonstrated decrease because its paired interval spans
/// -212 to +82 ms. There is no resolved speed case that favours a wider rung-4 window.
///
/// The memory half remains linear through the shipped driver:
/// `peak(window) ≈ 107.9·window + 153.4 MiB` (SC-15792), a 13.0× live reduction at window 1 against
/// resident. A wider window therefore spends 107.9 MiB per additional block for no resolved time
/// saving. Rung 4 is reached only after cheaper strategies cannot fit, so its caller is by
/// construction VRAM-constrained; latency-sensitive callers with enough VRAM use a cheaper
/// resident/staged rung instead. The explicit trade is therefore to keep window 1 as both the
/// minimum-peak default and the only published candidate.
///
/// The driver still takes the window as a parameter rather than baking this in: a bound that is only
/// ever exercised at its tightest setting is a bound nothing has measured, and the peak-by-window
/// evidence for this rung is produced by driving the real implementation across `w`.
pub const DEFAULT_TRANSFORMER_WINDOW: usize = 1;

/// Materialize a whole rung-4 window's trunk blocks onto the compute device, in order.
///
/// A named function rather than a closure inside the driver call, and that is the point. The rung's
/// bound is `window x per-block bytes`, which holds only if every block in the window is live at
/// once: loading each block inside the forward loop instead would hold **one** at a time and
/// silently execute a window of 1 whatever was asked for — correct output, no bound, no error, and
/// no test would notice. Adversarial review of SC-15792 confirmed that by hand-mutation: inlining
/// the load left all 199 crate tests green. Extracted so the regression is a visible deletion and so
/// `a_window_materializes_every_block_before_any_of_them_runs` can assert the count directly.
fn materialize_window(
    view: &Weights,
    cfg: &Krea2Config,
    dit_plan: &DitPlan,
    range: std::ops::Range<usize>,
) -> Result<Vec<SingleStreamBlock>> {
    range
        .map(|i| {
            SingleStreamBlock::load_planned(
                view,
                &format!("transformer_blocks.{i}"),
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.attention_head_dim,
                cfg.hidden_size,
                cfg.norm_eps,
                dit_plan,
            )
        })
        .collect()
}

/// Fold a render state through a block sequence with a cancellation checkpoint before every block.
///
/// Used by the **resident** trunk paths. The streamed path runs on
/// [`candle_gen::block_window::run_windowed`] instead (SC-15792) — it needs window arithmetic and a
/// release discipline this helper does not model, and re-deriving those per family is the fork that
/// rung 4 exists to prevent. The two agree on cancellation granularity: one checkpoint per block.
#[cfg(test)]
fn fold_block_sequence<T>(
    num_blocks: usize,
    cancel: &candle_gen::gen_core::CancelFlag,
    state: T,
    mut apply: impl FnMut(usize, T) -> candle_gen::Result<T>,
) -> candle_gen::Result<T> {
    if num_blocks == 0 {
        return Ok(state);
    }
    let layout = BlockStackLayout::single_group(
        "krea_2_test_fold",
        BlockGroupLayout::new(
            "transformer_blocks",
            "transformer_blocks.",
            BlockGroupKind::SingleStream,
            num_blocks,
        ),
    );
    let stack = CandleBlockStack::new(layout)?;
    let indices: Vec<usize> = (0..num_blocks).collect();
    let config = BlockStackConfig::resident_default().with_cancel_per_block(true);
    let (out, _) = stack.run_resident(
        0,
        &indices,
        &config,
        cancel,
        state,
        &mut NoopBlockHooks,
        |&index, state, _kv, _ctx| apply(index, state),
    )?;
    Ok(out)
}

/// How many distinct RoPE geometries to keep cached per render. Under true CFG each denoise step
/// runs two forwards (cond + uncond) whose contexts usually differ in `cap_len`, i.e. two geometries
/// alternate across the render. A single-entry cache thrashed — evicting + rebuilding the host trig
/// tables (plus an H2D upload) on every forward (sc-11201 / F-089). Holding a few entries keeps both
/// legs resident; the small headroom absorbs any incidental extra geometry.
pub(crate) const ROPE_CACHE_CAP: usize = 4;

/// The bounded geometry-keyed per-render RoPE cache (sc-8992, sc-11201), held at
/// [`ROPE_CACHE_CAP`] so both true-CFG legs stay resident — the shared
/// [`GeometryCache`](candle_gen::rope::GeometryCache) (sc-27286).
pub(crate) type RopeCache<K, V> = candle_gen::rope::GeometryCache<K, V>;

impl Krea2Transformer {
    /// Build from a loaded `transformer/` weight set (inference / packed / ConvRot / NVFP4 / W4A8).
    pub fn load(w: &Weights, cfg: &Krea2Config) -> Result<Self> {
        if w.is_native_nvfp4() {
            Self::load_planned(w, cfg, &DitPlan::nvfp4(crate::nvfp4_dit::Nvfp4Quant::Mixed))
        } else {
            Self::load_planned(w, cfg, &DitPlan::baseline())
        }
    }

    /// Build for the inference / control-inference lane — preserves packed Q4/Q8, INT8-ConvRot,
    /// NVFP4, and W4A8 representations. Alias of [`Self::load`].
    pub fn load_inference(w: &Weights, cfg: &Krea2Config) -> Result<Self> {
        Self::load(w, cfg)
    }

    /// Build for **training** (LoRA/LoKr or control-branch training): every adaptable attention
    /// projection and global front-end/head leaf loads as a dense [`AdaptLinear`] (dequantizing an
    /// MLX-packed tier if present and refusing packed-native inference rows).
    pub fn load_dense(w: &Weights, cfg: &Krea2Config) -> Result<Self> {
        let (heads, kv, hd, eps) = (
            cfg.num_attention_heads,
            cfg.num_kv_heads,
            cfg.attention_head_dim,
            cfg.norm_eps,
        );
        let (theads, tkv) = (cfg.text_num_attention_heads, cfg.text_num_kv_heads);
        let hidden = cfg.hidden_size;
        let final_sstable = w
            .get("final_layer.scale_shift_table")?
            .reshape((1, 2, hidden))?;
        let blocks = (0..cfg.num_layers)
            .map(|i| {
                SingleStreamBlock::load_dense(
                    w,
                    &format!("transformer_blocks.{i}"),
                    heads,
                    kv,
                    hd,
                    hidden,
                    eps,
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            #[cfg(test)]
            caption_projection_calls: AtomicUsize::new(0),
            lifecycle: Arc::new(()),
            conditioning_preparable: true,
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
            cfg: cfg.clone(),
            device: w.device().clone(),
            dtype: w.dtype(),
            img_in: QLinear::dense(linear(w, "img_in", true)?),
            time_embed_l1: QLinear::dense(linear(w, "time_embed.linear_1", true)?),
            time_embed_l2: QLinear::dense(linear(w, "time_embed.linear_2", true)?),
            time_mod_proj: QLinear::dense(linear(w, "time_mod_proj", true)?),
            txt_in_norm: RmsScale::load(w, "txt_in.norm.weight", eps)?,
            txt_in_l1: QLinear::dense(linear(w, "txt_in.linear_1", true)?),
            txt_in_l2: QLinear::dense(linear(w, "txt_in.linear_2", true)?),
            text_fusion: TextFusionTransformer::load(
                w,
                cfg.num_layerwise_text_blocks,
                cfg.num_refiner_text_blocks,
                theads,
                tkv,
                hd,
                eps,
            )?,
            blocks: TransformerBlocks::Resident(blocks),
            final_norm: RmsScale::load(w, "final_layer.norm.weight", eps)?,
            final_linear: QLinear::dense(linear(w, "final_layer.linear", true)?),
            final_sstable,
            phase_adapters: PhaseAdapterBindings::default(),
            rope_cache: RopeCache::new(ROPE_CACHE_CAP),
            int8_attention: None,
            block_swap_device: None,
        })
    }

    /// [`Self::load`] under an NVFP4 [`DitPlan`] (sc-12110, epic 11037) — the seam that serves the
    /// trunk's linear projections through [`candle_gen::quant::Nvfp4Linear`], so Krea 2 Turbo can settle
    /// SC#1 (throughput vs the dense bf16 path) and SC#2 (parity vs the Q4 tier) on real weights.
    ///
    /// `DitPlan::baseline()` reproduces [`Self::load`] byte-for-byte — the plan is inert unless it asks
    /// for NVFP4 or attaches a probe.
    ///
    /// # What is served through the plan, and what is not
    ///
    /// **In the lane** (260 projections): the 28 single-stream blocks' attention + SwiGLU, the
    /// `text_fusion` layerwise/refiner blocks', `img_in`, `txt_in.linear_{1,2}`, and
    /// `final_layer.linear`.
    ///
    /// **Out of the lane, deliberately** — `time_embed.linear_{1,2}` and `time_mod_proj`. These are
    /// batch-1 `[B, 256] → [B, …]` embedders: the FP4 GEMM has nothing to win at `M = 1`, while padding
    /// M to [`candle_gen::quant::NVFP4_M_ALIGN`] would dominate the call. SANA drew the same line
    /// (sc-11045). `text_fusion.projector` is excluded too — see `TextFusionTransformer::load_planned`.
    ///
    /// # `final_layer.linear` is stated, not inferred
    ///
    /// The trunk head is named [`crate::nvfp4_dit::KreaSite::TrunkHead`] by Krea's own role table and
    /// resolved through [`DitPlan::act_for_layer`] (sc-12121). No name anchor in any crate fires on
    /// `final_layer.linear` — the shared crate's fallback wants a trailing `proj_out` segment — and
    /// relying on one would silently leave the head (measured Dense, crush 909× on Krea) on W4A4.
    /// That is the sc-12140 defect class, pinned by
    /// `final_head_is_guarded_by_the_role_table_not_by_its_name`.
    pub fn load_planned(w: &Weights, cfg: &Krea2Config, plan: &DitPlan) -> Result<Self> {
        // Bind the plan to THIS trunk's block count so `is_edge_block` names the right last block.
        let plan = &plan.clone().with_num_layers(cfg.num_layers);
        // sc-12274: build ONE cuBLASLt handle for this trunk and thread it to every NVFP4 projection.
        // A handle eagerly allocates a 32 MiB workspace and holds it for life, and nothing on it is
        // per-layer (its caches are keyed by shape, and every handle on a device already resolves to
        // the same stream), so one per layer meant 260 × 32 MiB ≈ 6.6 GiB of duplicated scratch that
        // the weights-only SC#6 sum cannot see. Skipped for a baseline plan, which builds no
        // `Nvfp4Linear` at all and must stay byte-identical to `load`.
        let plan = &if plan.is_nvfp4() {
            plan.clone()
                .with_nvfp4_context(Nvfp4Context::new(w.device())?)
        } else {
            plan.clone()
        };
        let (heads, kv, hd, eps) = (
            cfg.num_attention_heads,
            cfg.num_kv_heads,
            cfg.attention_head_dim,
            cfg.norm_eps,
        );
        let hidden = cfg.hidden_size;
        let blocks = (0..cfg.num_layers)
            .map(|i| {
                SingleStreamBlock::load_planned(
                    w,
                    &format!("transformer_blocks.{i}"),
                    heads,
                    kv,
                    hd,
                    hidden,
                    eps,
                    plan,
                )
            })
            .collect::<Result<_>>()?;
        Self::load_front(w, cfg, plan, TransformerBlocks::Resident(blocks))
    }

    /// Build the DiT front-end/head resident while retaining the block checkpoint as a read-only mmap.
    /// Each trunk block is loaded, evaluated, synchronized, and dropped in turn by
    /// [`Self::forward_with_memory`]. This is deliberately limited to the baseline packed/dense path;
    /// NVFP4 and ConvRot retain their existing resident implementations.
    pub fn load_block_streamed(
        weights: std::sync::Arc<Weights>,
        cfg: &Krea2Config,
    ) -> Result<Self> {
        let plan = DitPlan::baseline().with_num_layers(cfg.num_layers);
        Self::load_front(
            weights.as_ref(),
            cfg,
            &plan,
            TransformerBlocks::Streamed(weights.clone()),
        )
    }

    fn load_front(
        w: &Weights,
        cfg: &Krea2Config,
        plan: &DitPlan,
        blocks: TransformerBlocks,
    ) -> Result<Self> {
        let (hd, eps) = (cfg.attention_head_dim, cfg.norm_eps);
        let (theads, tkv) = (cfg.text_num_attention_heads, cfg.text_num_kv_heads);
        let hidden = cfg.hidden_size;

        let final_sstable = w
            .get("final_layer.scale_shift_table")?
            .reshape((1, 2, hidden))?;

        Ok(Self {
            #[cfg(test)]
            caption_projection_calls: AtomicUsize::new(0),
            lifecycle: Arc::new(()),
            conditioning_preparable: true,
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
            cfg: cfg.clone(),
            device: w.device().clone(),
            dtype: w.dtype(),
            img_in: linear_detect_planned(w, "img_in", true, plan)?,
            // Batch-1 embedders: out of the NVFP4 lane by design (see the fn docs).
            time_embed_l1: linear_detect(w, "time_embed.linear_1", true)?,
            time_embed_l2: linear_detect(w, "time_embed.linear_2", true)?,
            time_mod_proj: linear_detect(w, "time_mod_proj", true)?,
            txt_in_norm: RmsScale::load(w, "txt_in.norm.weight", eps)?,
            txt_in_l1: linear_detect_planned(w, "txt_in.linear_1", true, plan)?,
            txt_in_l2: linear_detect_planned(w, "txt_in.linear_2", true, plan)?,
            text_fusion: TextFusionTransformer::load_planned(
                w,
                cfg.num_layerwise_text_blocks,
                cfg.num_refiner_text_blocks,
                theads,
                tkv,
                hd,
                eps,
                plan,
            )?,
            blocks,
            final_norm: RmsScale::load(w, "final_layer.norm.weight", eps)?,
            final_linear: linear_detect_planned(w, "final_layer.linear", true, plan)?,
            final_sstable,
            phase_adapters: PhaseAdapterBindings::default(),
            rope_cache: RopeCache::new(ROPE_CACHE_CAP),
            int8_attention: None,
            block_swap_device: None,
        })
    }

    /// The `int8_attention` engine option (SW-6131, default `None` = off): `Some(pv)` runs every
    /// denoise forward's single-stream block attention inside
    /// [`candle_gen::fused_attention::enter_int8_attention`] (adaptive K centering, `pv` as the
    /// `P·V` mode), so eligible calls take the INT8 QK kernel and the rest keep FlashAttention /
    /// the budgeted path, counted. Lossy (epic E2): an explicit choice, never a default.
    pub fn set_int8_attention(&mut self, mode: Option<PvPrecision>) {
        self.int8_attention = mode;
    }

    /// The INT8 mode this forward requests (the DiT's option, else the render's).
    pub fn int8_attention(&self) -> Option<PvPrecision> {
        self.int8_attention.or_else(|| DIT_INT8_ATTENTION.get())
    }

    /// The INT8 attention scope for one denoise forward, when requested.
    fn int8_scope(&self) -> Option<candle_gen::fused_attention::Int8AttentionScope> {
        self.int8_attention().map(|pv| {
            candle_gen::fused_attention::enter_int8_attention(
                candle_gen::fused_attention::Int8AttentionConfig {
                    k_centering: candle_gen::fused_attention::KCentering::Adaptive,
                    pv,
                },
            )
        })
    }

    /// The device the DiT weights live on — the forward-time residual factors are read on the CPU and
    /// moved here at install (else the residual matmul is a device mismatch). sc-11105.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Every projection the NVFP4 plan covers, paired with its canonical dotted key — the walk
    /// [`Self::nvfp4_report`] accounts over. Ordered front-end → text-fusion → blocks → head.
    fn planned_projections(&self) -> Vec<(String, &QLinear)> {
        let mut v: Vec<(String, &QLinear)> = vec![
            ("img_in".to_string(), &self.img_in),
            ("txt_in.linear_1".to_string(), &self.txt_in_l1),
            ("txt_in.linear_2".to_string(), &self.txt_in_l2),
        ];
        v.extend(self.text_fusion.projections());
        if let TransformerBlocks::Resident(blocks) = &self.blocks {
            for (i, b) in blocks.iter().enumerate() {
                v.extend(b.projections(&format!("transformer_blocks.{i}")));
            }
        }
        v.push(("final_layer.linear".to_string(), &self.final_linear));
        v
    }

    pub(crate) fn set_phase_adapters(&mut self, bindings: PhaseAdapterBindings) {
        self.phase_adapters = bindings;
    }

    pub(crate) fn phase_topology(&self) -> candle_gen::Result<PhaseAdapterTopology<'_>> {
        let mut projections = self.planned_projections();
        // The NVFP4 footprint traversal excludes these intentionally dense front-end leaves.
        projections.extend([
            ("time_embed.linear_1".into(), &self.time_embed_l1),
            ("time_embed.linear_2".into(), &self.time_embed_l2),
            ("time_mod_proj".into(), &self.time_mod_proj),
        ]);
        self.phase_adapters.bind(projections)
    }

    #[cfg(test)]
    pub(crate) fn phase_projection_scales(
        &self,
        path: &str,
        selection: &PhaseAdapterSelection<'_>,
    ) -> Vec<f64> {
        let (_, projection) = self
            .planned_projections()
            .into_iter()
            .find(|(key, _)| key == path)
            .unwrap();
        selection
            .selected(projection)
            .map(|(_, scale, _)| scale)
            .collect()
    }

    pub(crate) fn verify_phase_sources(&self) -> candle_gen::Result<()> {
        self.phase_adapters.ensure_unchanged()
    }

    /// **Model-level NVFP4 accounting** over the built trunk (sc-12110 SC#6 / SC#4).
    ///
    /// Byte-accounting over the actual resident weight buffers — not an `nvidia-smi` free-memory delta —
    /// so it is immune to GPU contention and allocator/workspace noise. Returns a zeroed report on a
    /// baseline trunk (nothing quantized), which is itself the SC#4 negative observation off Blackwell:
    /// an NVFP4 plan on a non-`sm_120` device reports `n_quantized > 0` with `fp4_lit == 0`.
    pub fn nvfp4_report(&self) -> Nvfp4Report {
        let mut r = Nvfp4Report::default();
        for (_, p) in self.planned_projections() {
            if let Some(l) = p.nvfp4() {
                r.add(l);
            }
        }
        r
    }

    /// The canonical dotted keys of every projection the NVFP4 plan covers — so a harness can assert the
    /// lane's surface (and its size) without reaching into the trunk's private structure.
    pub fn nvfp4_layer_names(&self) -> Vec<String> {
        self.planned_projections()
            .into_iter()
            .map(|(n, _)| n)
            .collect()
    }

    /// Walk every adaptable projection, invoking `f(path, &mut QLinear)` once each with the
    /// projection's canonical DiT dotted path — the single-stream `transformer_blocks.{i}` attention +
    /// SwiGLU projections plus the `text_fusion.{layerwise,refiner}_blocks.{i}` ones (exactly
    /// `crate::adapters::merge_surface_keys`). The additive installer
    /// ([`crate::adapters::install_additive`]) pushes a resolved LoRA/LoKr residual onto each matched
    /// projection so a user adapter applies on a packed q4/q8 tier with the base kept packed (sc-11105).
    /// This inner walk covers the per-block attention + FFN; the front-end (`img_in`/`txt_in.linear_{1,2}`/
    /// `time_embed.linear_{1,2}`/`time_mod_proj`/`final_layer.linear`) leaves are added on top by the
    /// [`crate::adapters::AdditiveDit`] impl below (sc-11720 wide surface; `time_mod_proj` added sc-14163),
    /// so they are NOT visited here. `text_fusion.projector` stays out of surface.
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "Krea streamed blocks cannot install job-local adapters; apply adapters before \
                 selecting block streaming"
                    .into(),
            ));
        };
        for (i, blk) in blocks.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("transformer_blocks.{i}"), f)?;
        }
        self.text_fusion.visit_adaptable_mut(f)?;
        Ok(())
    }

    /// Drop **every** forward-time additive LoRA/LoKr residual from every adaptable projection, reverting
    /// the DiT to its bare base — the per-phase adapter toggle-off a multi-phase render (epic 13879,
    /// sc-13887) runs on its **job-local** DiT between phases. It clears exactly the surface
    /// [`crate::adapters::install_additive`] pushes onto (the [`AdditiveDit`](crate::adapters::AdditiveDit)
    /// surface): the per-block attention + SwiGLU projections plus the `text_fusion` blocks (via the inner
    /// [`Self::visit_adaptable_mut`]) AND the front-end + final leaves (`img_in` / `time_embed.linear_1/2`
    /// / `time_mod_proj` / `txt_in.linear_1/2` / `final_layer.linear`, including ConvRot residual hosts).
    /// After clearing,
    /// the forward is byte-identical to the un-adapted base; a subsequent `install_additive` of the next
    /// phase's subset makes that phase's adapter set authoritative regardless of what the prior phase (or
    /// the load-time bake) installed. The base weight tensors are never touched, so this is a cheap, exact
    /// toggle that a concurrency-safe multi-phase driver runs only on a job-local DiT — never the shared
    /// resident. The candle twin of mlx-gen-krea's `Krea2Transformer::clear_adapters`.
    pub fn clear_adapters(&mut self) -> candle_gen::Result<()> {
        self.lifecycle = Arc::new(());
        self.phase_adapters = PhaseAdapterBindings::default();
        self.visit_adaptable_mut(&mut |_, projection| {
            projection.clear_adapters();
            Ok(())
        })?;
        for proj in [
            &mut self.img_in,
            &mut self.time_embed_l1,
            &mut self.time_embed_l2,
            &mut self.time_mod_proj,
            &mut self.txt_in_l1,
            &mut self.txt_in_l2,
            &mut self.final_linear,
        ] {
            if let Some(projection) = proj.as_additive_mut() {
                projection.clear_adapters();
            }
        }
        Ok(())
    }

    /// CPU-stage imported checkpoint fold. Quantized trunk projections land directly on `device`;
    /// dense-kept global leaves and norms migrate afterward, avoiding a full dense-DiT device peak.
    pub(crate) fn quantize_onto(
        &mut self,
        quant: candle_gen::gen_core::Quant,
        device: &Device,
    ) -> candle_gen::Result<()> {
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "Krea streamed blocks cannot be load-time quantized".into(),
            ));
        };
        for block in blocks {
            block.quantize_onto(quant, device)?;
        }
        self.text_fusion.quantize_onto(quant, device)?;
        for projection in [
            &mut self.img_in,
            &mut self.time_embed_l1,
            &mut self.time_embed_l2,
            &mut self.time_mod_proj,
            &mut self.txt_in_l1,
            &mut self.txt_in_l2,
            &mut self.final_linear,
        ] {
            projection.to_device(device)?;
        }
        self.txt_in_norm.move_to_device(device)?;
        self.final_norm.move_to_device(device)?;
        self.final_sstable = self.final_sstable.to_device(device)?;
        self.device = device.clone();
        self.rope_cache = RopeCache::new(ROPE_CACHE_CAP);
        self.lifecycle = Arc::new(());
        Ok(())
    }

    /// Match the generation transformer's CPU-staged Q4/Q8 fold for imported control checkpoints:
    /// quantize the trunk and text-fusion projections directly onto the compute device, keeping
    /// global leaves dense. This load-time operation precedes user-adapter installation and any
    /// prepared conditioning.
    pub(crate) fn quantize_imported_onto(
        &mut self,
        quant: candle_gen::gen_core::Quant,
        device: &Device,
    ) -> candle_gen::Result<()> {
        if !matches!(
            quant,
            candle_gen::gen_core::Quant::Q4 | candle_gen::gen_core::Quant::Q8
        ) {
            return Err(candle_gen::CandleError::Msg(format!(
                "Krea imported control cannot quantize a dense transformer as {quant:?}"
            )));
        }
        if !self.conditioning_preparable {
            return Err(candle_gen::CandleError::Msg(
                "Krea imported control must quantize before installing adapters".into(),
            ));
        }
        self.quantize_onto(quant, device)
    }

    /// Once per installed/resumed run. Source projections become views into the pack,
    /// so the packed allocation replaces their dense bases rather than retaining copies.
    pub(crate) fn prepare_training_projections(&mut self) -> Result<()> {
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            candle_gen::candle_core::bail!(
                "Krea streamed blocks cannot prepare frozen training projection packs"
            );
        };
        let mut count = 0usize;
        let mut bytes = 0usize;
        for block in blocks {
            if let Some(pack_bytes) = block.prepare_training_projections()? {
                count += 1;
                bytes += pack_bytes;
            }
        }
        eprintln!("krea training: {count} frozen Q/K/V/gate packs, {bytes} resident base bytes shared by source views");
        Ok(())
    }

    fn project_caption(&self, context: &Tensor) -> Result<Tensor> {
        #[cfg(test)]
        self.caption_projection_calls
            .fetch_add(1, Ordering::Relaxed);
        let context = self.text_fusion.forward(&context.to_dtype(self.dtype)?)?;
        let context = self.txt_in_norm.forward(&context)?;
        self.txt_in_l2
            .forward(&self.txt_in_l1.forward(&context)?.gelu()?)
    }

    /// Admission is conservative after an additive walk: it may have installed a
    /// trainable text target or changed a frozen text weight. A tracked source must
    /// also stay live. Raw training only installs adapters in the main block stack.
    pub(crate) fn prepare_caption(&self, context: &Tensor) -> Result<Option<PreparedCaption>> {
        if !self.conditioning_preparable || context.track_op() {
            return Ok(None);
        }
        Ok(Some(PreparedCaption {
            context: self.project_caption(context)?,
            lifecycle: self.lifecycle.clone(),
        }))
    }

    pub(crate) fn forward_pre_main_caption(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedCaption,
    ) -> Result<(Tensor, MainCtx)> {
        if !Arc::ptr_eq(&self.lifecycle, &prepared.lifecycle)
            || self.dtype != prepared.context.dtype()
            || self.device.location() != prepared.context.device().location()
            || latent.device().location() != self.device.location()
        {
            candle_gen::candle_core::bail!(
                "krea training: stale prepared caption lifecycle, dtype, or device"
            )
        }
        self.forward_pre_main_projected(latent, timestep, &prepared.context)
    }

    /// Prepare the seed/step-invariant text/control state for a strict-pose request.
    pub(crate) fn prepare_control_conditioning(
        &self,
        context: &Tensor,
        ctrl_latent: &Tensor,
    ) -> candle_gen::Result<PreparedControlConditioning> {
        let caption = PreparedCaption {
            context: self.project_caption(context)?,
            lifecycle: self.lifecycle.clone(),
        };
        self.prepare_control_from_caption(&caption, ctrl_latent)
    }

    pub(crate) fn prepare_control_from_caption(
        &self,
        caption: &PreparedCaption,
        ctrl_latent: &Tensor,
    ) -> candle_gen::Result<PreparedControlConditioning> {
        if !Arc::ptr_eq(&self.lifecycle, &caption.lifecycle)
            || caption.context.dtype() != self.dtype
        {
            return Err(candle_gen::CandleError::Msg(
                "krea control: stale caption lifecycle".into(),
            ));
        }
        let (batch, channels, h, w) = ctrl_latent.dims4()?;
        let p = self.cfg.patch_size;
        if channels != self.cfg.in_channels / (p * p)
            || h == 0
            || w == 0
            || h % p != 0
            || w % p != 0
            || batch != caption.context.dim(0)?
            || caption.context.dim(2)? != self.cfg.hidden_size
            || ctrl_latent.device().location() != self.device.location()
        {
            return Err(candle_gen::CandleError::Msg(
                "krea control: prepared conditioning has an invalid control latent geometry".into(),
            ));
        }
        let (ht, wt) = (h / p, w / p);
        let cap_len = caption.context.dim(1)?;
        let context = caption.context.to_device(&self.device)?;
        let ctrl_tokens = self.embed_latent(ctrl_latent)?;
        let (rcos, rsin) = self.rope_tables(cap_len, ht, wt, &[])?;
        Ok(PreparedControlConditioning {
            lifecycle: self.lifecycle.clone(),
            context,
            ctrl_tokens,
            cap_len,
            img_len: ht * wt,
            ht,
            wt,
            latent_ch: channels,
            dtype: self.dtype,
            device: self.device.location(),
            rcos,
            rsin,
        })
    }

    pub(crate) fn forward_pre_main_prepared(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedControlConditioning,
    ) -> candle_gen::Result<(Tensor, MainCtx)> {
        let (_, channels, h, w) = latent.dims4()?;
        let p = self.cfg.patch_size;
        let latent_ch = self.cfg.in_channels / (p * p);
        if !Arc::ptr_eq(&self.lifecycle, &prepared.lifecycle)
            || prepared.latent_ch != latent_ch
            || channels != prepared.latent_ch
            || (h / p, w / p) != (prepared.ht, prepared.wt)
            || h % p != 0
            || w % p != 0
            || self.dtype != prepared.dtype
            || self.device.location() != prepared.device
            || latent.device().location() != prepared.device
            || prepared.context.device().location() != prepared.device
            || prepared.ctrl_tokens.device().location() != prepared.device
            || prepared.rcos.device().location() != prepared.device
            || prepared.rsin.device().location() != prepared.device
            || prepared.context.dtype() != self.dtype
            || prepared.ctrl_tokens.dtype() != self.dtype
        {
            return Err(candle_gen::CandleError::Msg(
                "krea control: prepared conditioning request identity, geometry, dtype, or device does not match latent".into(),
            ));
        }
        let img = self.embed_image(latent)?;
        let (t, tvec) = self.prepared_time_front_end(timestep)?;
        let combined = Tensor::cat(&[&prepared.context, &img], 1)?;
        Ok((
            combined,
            MainCtx {
                tvec,
                rcos: prepared.rcos.clone(),
                rsin: prepared.rsin.clone(),
                t,
                cap_len: prepared.cap_len,
                img_len: prepared.img_len,
                ht: prepared.ht,
                wt: prepared.wt,
                latent_ch: prepared.latent_ch,
                patch: p,
            },
        ))
    }

    /// Run the frozen front-end: patch-embed the latent, build the shared modulation, aggregate +
    /// project the text conditioning, and fuse to the joint `[ctx; img]` sequence. Returns that joint
    /// sequence (the differentiable boundary entering block 0) plus the `MainCtx` the stack/final
    /// need. `latent`: `[b, 16, H, W]`; `timestep`: `[b]` (the raw flow σ); `context`:
    /// `[b, n_tok, num_text_layers, text_hidden]` (the stacked Qwen3-VL select layers).
    pub fn forward_pre_main(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
    ) -> Result<(Tensor, MainCtx)> {
        self.forward_pre_main_projected(latent, timestep, &self.project_caption(context)?)
    }

    fn forward_pre_main_projected(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
    ) -> Result<(Tensor, MainCtx)> {
        let cfg = &self.cfg;
        let p = cfg.patch_size;
        let (batch, channels, h, w) = latent.dims4()?;
        if h == 0
            || w == 0
            || h % p != 0
            || w % p != 0
            || channels != cfg.in_channels / (p * p)
            || context.dim(0)? != batch
            || context.dim(2)? != cfg.hidden_size
        {
            candle_gen::candle_core::bail!(
                "krea training: conditioning batch or latent bucket geometry mismatch"
            )
        }
        let (ht, wt) = (h / p, w / p);
        let img_len = ht * wt;
        let latent_ch = cfg.in_channels / (p * p);
        let cap_len = context.dim(1)?;

        let img = self.embed_image(latent)?;
        let (t, tvec) = self.prepared_time_front_end(timestep)?;

        let combined = Tensor::cat(&[context, &img], 1)?;
        let (rcos, rsin) = self.rope_tables(cap_len, ht, wt, &[])?;
        Ok((
            combined,
            MainCtx {
                tvec,
                rcos,
                rsin,
                t,
                cap_len,
                img_len,
                ht,
                wt,
                latent_ch,
                patch: p,
            },
        ))
    }

    /// One [`Segment`] per single-stream block (for the checkpointed backward): each recomputes its
    /// block forward over the incoming joint sequence, threading the (constant) shared modulation +
    /// RoPE tables borrowed from `ctx`. Refuses streamed trunks with a typed error.
    pub fn main_layer_segments<'a>(
        &'a self,
        ctx: &'a MainCtx,
    ) -> candle_gen::Result<Vec<Segment<'a>>> {
        let blocks = self.blocks()?;
        Ok(blocks
            .iter()
            .map(|blk| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    Ok(vec![blk.forward(&st[0], &ctx.tvec, &ctx.rcos, &ctx.rsin)?])
                })
            })
            .collect())
    }

    /// 1-block-window streamed variant of [`Self::main_layer_segments`] (`SW-7433`): each segment
    /// stages only its own frozen base block onto the training device for the forward/recompute
    /// call and immediately drops it afterwards, keeping peak device block residency at 1 block.
    pub(crate) fn main_layer_segments_windowed<'a>(
        &'a self,
        ctx: &'a MainCtx,
        window: &'a candle_gen::train::block_swap::HostBlockWindow<'a, SingleStreamBlock>,
    ) -> candle_gen::Result<Vec<Segment<'a>>> {
        let count = self.blocks()?.len();
        Ok((0..count)
            .map(|i| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    let blk = window
                        .stage_block(i)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![blk.forward(&st[0], &ctx.tvec, &ctx.rcos, &ctx.rsin)?])
                })
            })
            .collect())
    }

    /// Resident frozen trunk bytes outside [`Self::blocks`] (`SW-7433`).
    pub(crate) fn trunk_weight_bytes(&self) -> u64 {
        self.img_in.base_weight_bytes()
            + self.time_embed_l1.base_weight_bytes()
            + self.time_embed_l2.base_weight_bytes()
            + self.time_mod_proj.base_weight_bytes()
            + self.txt_in_norm.weight_bytes()
            + self.txt_in_l1.base_weight_bytes()
            + self.txt_in_l2.base_weight_bytes()
            + self.text_fusion.base_weight_bytes()
            + self.final_norm.weight_bytes()
            + self.final_linear.base_weight_bytes()
            + candle_gen::train::block_swap::tensor_bytes(&self.final_sstable)
    }

    /// Plan training block residency (`Resident` vs `Streamed1Block`) for this Krea DiT (`SW-7433`).
    pub(crate) fn plan_block_residency(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        extra_trunk_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> candle_gen::Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let blocks = self.blocks()?;
        candle_gen::train::block_swap::plan_swappable_blocks(
            blocks,
            cfg,
            self.trunk_weight_bytes().saturating_add(extra_trunk_bytes),
            0,
            budget_bytes,
        )
    }

    /// Offload frozen single-stream block base weights to host CPU while keeping installed
    /// trainable adapter `Var`s resident on `device` (`SW-7433`).
    pub(crate) fn offload_blocks_for_training(
        &mut self,
        device: &Device,
    ) -> candle_gen::Result<usize> {
        let blocks = match &mut self.blocks {
            TransformerBlocks::Resident(blocks) => blocks,
            TransformerBlocks::Streamed(_) => {
                return Err(candle_gen::CandleError::Msg(
                    "Krea streamed blocks cannot be offloaded for training".into(),
                ));
            }
        };
        let count = blocks.len();
        let _bytes = candle_gen::train::block_swap::offload_blocks_to_host(blocks)?;
        self.block_swap_device = Some(device.clone());
        Ok(count)
    }

    /// Whether [`Self::blocks`] are host-offloaded for 1-block-window streaming (`SW-7433`).
    pub(crate) fn is_block_swapped(&self) -> bool {
        self.block_swap_device.is_some()
    }

    /// Build a 1-block-window host stager targeting `device` (`SW-7433`).
    pub(crate) fn host_block_window<'a>(
        &'a self,
        device: &Device,
    ) -> candle_gen::Result<candle_gen::train::block_swap::HostBlockWindow<'a, SingleStreamBlock>>
    {
        let blocks = self.blocks()?;
        let target = self.block_swap_device.as_ref().unwrap_or(device);
        let residency = if self.block_swap_device.is_some() {
            gen_core_train::block_residency::ResolvedBlockResidency::Streamed1Block
        } else {
            gen_core_train::block_residency::ResolvedBlockResidency::Resident
        };
        Ok(candle_gen::train::block_swap::HostBlockWindow::new(
            blocks,
            target.clone(),
            residency,
        ))
    }

    /// Forward pass staging 1 frozen block at a time (for previews while host-offloaded, `SW-7433`).
    pub(crate) fn forward_windowed(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
    ) -> candle_gen::Result<Tensor> {
        let (mut combined, ctx) = self.forward_pre_main(latent, timestep, context)?;
        let window = self.host_block_window(latent.device())?;
        let count = self.blocks()?.len();
        for i in 0..count {
            let blk = window.stage_block(i)?;
            combined = blk.forward(&combined, &ctx.tvec, &ctx.rcos, &ctx.rsin)?;
        }
        Ok(self.velocity_out(&combined, &ctx)?)
    }

    /// The continuous-AdaLN output head: `LastLayer` (SimpleModulation on `t`) over the joint
    /// sequence, then slice the image tokens and unpatchify back to a velocity `[b, 16, H, W]`.
    pub fn velocity_out(&self, combined: &Tensor, ctx: &MainCtx) -> Result<Tensor> {
        let out = self.final_layer(combined, &ctx.t)?;
        let img_out = out.narrow(1, ctx.cap_len, ctx.img_len)?;
        unpatchify(&img_out, ctx.ht, ctx.wt, ctx.patch, ctx.latent_ch)
    }

    /// Declarative [`BlockStackLayout`] for Krea 2 given layer count and streamability.
    pub fn block_stack_layout_for(num_layers: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "krea_2",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::SingleStream,
                num_layers,
            )
            .with_streamable(streamable)
            .with_default_window_size(Some(DEFAULT_TRANSFORMER_WINDOW))
            .with_checkpoint(true)
            .with_perturbation(true),
        )
    }

    /// Declarative [`BlockStackLayout`] describing Krea 2's single-stream DiT block stack
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(
            self.cfg.num_layers,
            matches!(self.blocks, TransformerBlocks::Streamed(_)),
        )
    }

    pub(crate) fn forward_main(
        &self,
        combined: Tensor,
        ctx: &MainCtx,
    ) -> candle_gen::Result<Tensor> {
        let blocks = self.blocks()?;
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let config = BlockStackConfig::resident_default();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let (combined, _) = stack.run_resident(
            0,
            blocks,
            &config,
            &cancel,
            combined,
            &mut NoopBlockHooks,
            |blk, state, _kv, _hook_ctx| Ok(blk.forward(&state, &ctx.tvec, &ctx.rcos, &ctx.rsin)?),
        )?;
        Ok(self.velocity_out(&combined, ctx)?)
    }

    /// The resident single-stream stack, exposed for control-branch injection and checkpointed
    /// training. Refuses streamed trunks with a typed error.
    /// Execute the main single-stream block stack through [`CandleBlockStack`] (supporting both
    /// resident and windowed-streamed `Krea2Transformer` instances) with a per-block pre-hook for
    /// control-branch residual injection (`SW-7439` / OPT-12).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_main_blocks_with_hook<F>(
        &self,
        combined: Tensor,
        tvec: &Tensor,
        rcos: &Tensor,
        rsin: &Tensor,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        mut pre_block: F,
    ) -> candle_gen::Result<Tensor>
    where
        F: FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
    {
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let stack_config = BlockStackConfig::resident_default();
        let (out, _diag) = match &self.blocks {
            TransformerBlocks::Resident(blocks) => stack.run_resident(
                0,
                blocks,
                &stack_config,
                cancel,
                combined,
                &mut NoopBlockHooks,
                |blk, state, _kv, ctx| {
                    let state = pre_block(ctx.local_index, state)?;
                    blk.forward(&state, tvec, rcos, rsin)
                        .map_err(candle_gen::CandleError::from)
                },
            )?,
            TransformerBlocks::Streamed(weights) => {
                let cfg = &self.cfg;
                let dit_plan = DitPlan::baseline().with_num_layers(cfg.num_layers);
                let streamed_cfg = stack_config
                    .with_window(Some(transformer_window))
                    .with_cancel_per_block(true);
                candle_gen::block_stack::run_streamed_windows(
                    &stack,
                    &self.device,
                    0,
                    &streamed_cfg,
                    cancel,
                    combined,
                    &mut NoopBlockHooks,
                    || {
                        weights.ensure_source_unchanged()?;
                        Ok(std::sync::Arc::clone(weights))
                    },
                    |view, range| {
                        let blocks = view.read_source_unchanged(|| {
                            let blocks = materialize_window(view, cfg, &dit_plan, range)?;
                            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                                &candle_gen::exec_policy::CandleExecPolicy::new(
                                    view.device().clone(),
                                ),
                            )
                            .map_err(|err| match err {
                                candle_gen::CandleError::Candle(ce) => ce,
                                other => candle_gen::candle_core::Error::Msg(other.to_string()),
                            })?;
                            Ok(blocks)
                        })?;
                        Ok(blocks)
                    },
                    |block, state, _kv, ctx| {
                        let state = pre_block(ctx.local_index, state)?;
                        block
                            .forward(&state, tvec, rcos, rsin)
                            .map_err(candle_gen::CandleError::from)
                    },
                )?
            }
        };
        Ok(out)
    }

    pub(crate) fn blocks(&self) -> candle_gen::Result<&[SingleStreamBlock]> {
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => Ok(blocks),
            TransformerBlocks::Streamed(_) => Err(candle_gen::CandleError::Msg(
                "Krea streamed blocks are not directly indexable; load a resident transformer"
                    .into(),
            )),
        }
    }

    /// Patch-embed an extra (control) latent through `img_in` (`[b, 16, H, W]` → `[b, img_len,
    /// hidden]`), matching [`forward_pre_main`](Self::forward_pre_main) identically.
    pub(crate) fn embed_latent(&self, latent: &Tensor) -> Result<Tensor> {
        self.embed_image(latent)
    }

    /// Set the per-block joint-attention scores budget on the resident single-stream stack — the
    /// Krea control **activation-chunking rung** (sc-11745). The load default (`ATTN_SCORES_BUDGET`)
    /// leaves the forward unchunked at ≤1024²; the fit-gate lowers it to [`KREA_ATTN_CHUNK_BUDGET`]
    /// on constrained cards. Idempotent; call before the sampler loop.
    pub fn set_attention_budget(&mut self, budget: usize) {
        self.attn_budget = budget;
        if let TransformerBlocks::Resident(blocks) = &mut self.blocks {
            for blk in blocks {
                blk.set_attention_budget(budget);
            }
        }
    }

    /// Configured joint-attention scores element budget used by [`forward`](Self::forward) and
    /// [`forward_edit`](Self::forward_edit).
    pub fn attention_budget(&self) -> usize {
        self.attn_budget
    }

    fn rope_tables(
        &self,
        cap_len: usize,
        ht: usize,
        wt: usize,
        refs: &[(usize, usize)],
    ) -> Result<(Tensor, Tensor)> {
        self.rope_cache
            .get_or_build((cap_len, ht, wt, refs.to_vec()), || {
                let (axes, theta) = (self.cfg.axes_dims_rope, self.cfg.rope_theta as f64);
                let rope = if refs.is_empty() {
                    RopeTables::build_t2i(cap_len, ht, wt, axes, theta, &self.device)?
                } else {
                    RopeTables::build_edit(cap_len, ht, wt, refs, axes, theta, &self.device)?
                };
                Ok(rope.joint())
            })
    }

    /// Patch-embed a normalized `[b, 16, H, W]` latent through the (adapter-carrying) `img_in` →
    /// `[b, img_len, hidden]`. Shared by the target-latent embed and the edit reference-latent embeds
    /// (sc-10877) so every image token — noise or reference — goes through the identical projection.
    fn embed_image(&self, latent: &Tensor) -> Result<Tensor> {
        self.embed_image_phase(latent, None)
    }

    fn embed_image_phase(
        &self,
        latent: &Tensor,
        phase: Option<&PhaseAdapterSelection<'_>>,
    ) -> Result<Tensor> {
        self.img_in.forward_phase(
            &patchify(&latent.to_dtype(self.dtype)?, self.cfg.patch_size)?,
            phase,
        )
    }

    /// Build request-owned t2i conditioning. This is intentionally separate from the denoise forward:
    /// text fusion and RoPE are invariant for every step and seed at one request geometry.
    pub(crate) fn prepare_conditioning(
        &self,
        context: &Tensor,
        width: u32,
        height: u32,
    ) -> candle_gen::Result<PreparedConditioning> {
        self.prepare_conditioning_with_refs(context, &[], width, height, None)
    }

    pub(crate) fn prepare_phase_conditioning(
        &self,
        context: &Tensor,
        width: u32,
        height: u32,
        phase: &PhaseAdapterSelection<'_>,
    ) -> candle_gen::Result<PreparedConditioning> {
        self.prepare_conditioning_with_refs(context, &[], width, height, Some(phase))
    }

    /// Edit twin of [`Self::prepare_conditioning`]. Reference image tokens are patch-embedded once and
    /// retained alongside the text prep; each reference must already be encoded at the target geometry.
    pub(crate) fn prepare_edit_conditioning(
        &self,
        context: &Tensor,
        refs: &[Tensor],
        width: u32,
        height: u32,
    ) -> candle_gen::Result<PreparedConditioning> {
        self.prepare_conditioning_with_refs(context, refs, width, height, None)
    }

    /// Rebuild `whole`'s conditioning for another target size and references, keeping its fused text:
    /// an edit that finishes on a region keeps the prompt encoded from the full pictures. A reference
    /// smaller than the target is centred on it.
    pub(crate) fn prepare_edit_region(
        &self,
        whole: &PreparedConditioning,
        refs: &[Tensor],
        width: u32,
        height: u32,
    ) -> candle_gen::Result<PreparedConditioning> {
        let (ht, wt) = self.token_grid(width, height)?;
        let grids = refs
            .iter()
            .map(|reference| {
                let (_, _, h, w) = reference.dims4()?;
                Ok((h / self.cfg.patch_size, w / self.cfg.patch_size))
            })
            .collect::<Result<Vec<_>>>()?;
        if grids.iter().any(|&(h, w)| h > ht || w > wt) {
            return Err(candle_gen::CandleError::Msg(format!(
                "krea: an edit reference is larger than its {width}x{height} region"
            )));
        }
        let (rcos, rsin) = self.rope_tables(whole.cap_len, ht, wt, &grids)?;
        Ok(PreparedConditioning {
            ht,
            wt,
            img_len: ht * wt,
            rcos,
            rsin,
            refs: refs
                .iter()
                .map(|reference| self.embed_image(reference))
                .collect::<Result<_>>()?,
            nag: None,
            ..whole.clone()
        })
    }

    /// `(rows, columns)` of target tokens for a `width × height` picture.
    fn token_grid(&self, width: u32, height: u32) -> candle_gen::Result<(usize, usize)> {
        let token = self.cfg.patch_size * 8;
        let (width, height) = (width as usize, height as usize);
        if width == 0
            || height == 0
            || !width.is_multiple_of(token)
            || !height.is_multiple_of(token)
        {
            return Err(candle_gen::CandleError::Msg(format!(
                "krea: prepared conditioning requires a {token}-aligned non-zero render geometry, got {width}x{height}"
            )));
        }
        Ok((height / token, width / token))
    }

    fn prepare_conditioning_with_refs(
        &self,
        context: &Tensor,
        refs: &[Tensor],
        width: u32,
        height: u32,
        phase: Option<&PhaseAdapterSelection<'_>>,
    ) -> candle_gen::Result<PreparedConditioning> {
        let (ht, wt) = self.token_grid(width, height)?;
        let cap_len = context.dim(1)?;
        let context = context.to_dtype(self.dtype)?;
        let context = self.text_fusion.forward_phase(&context, phase)?;
        let context = self.txt_in_norm.forward(&context)?;
        let context = self.txt_in_l2.forward_phase(
            &self.txt_in_l1.forward_phase(&context, phase)?.gelu()?,
            phase,
        )?;
        let mut ref_tokens = Vec::with_capacity(refs.len());
        for (index, reference) in refs.iter().enumerate() {
            let (_, _, h, w) = reference.dims4()?;
            if (h, w) != (ht * self.cfg.patch_size, wt * self.cfg.patch_size) {
                return Err(candle_gen::CandleError::Msg(format!(
                    "krea: prepared edit reference {index} is {h}x{w} latent cells, expected {}x{}",
                    ht * self.cfg.patch_size,
                    wt * self.cfg.patch_size,
                )));
            }
            ref_tokens.push(self.embed_image(reference)?);
        }
        let (rcos, rsin) = self.rope_tables(cap_len, ht, wt, &vec![(ht, wt); refs.len()])?;
        #[cfg(test)]
        PREPARED_CONDITIONING_BUILDS.fetch_add(1, Ordering::Relaxed);
        Ok(PreparedConditioning {
            context,
            cap_len,
            ht,
            wt,
            img_len: ht * wt,
            latent_ch: self.cfg.in_channels / (self.cfg.patch_size * self.cfg.patch_size),
            dtype: self.dtype,
            device: self.device.location(),
            rcos,
            rsin,
            refs: ref_tokens,
            nag: None,
        })
    }

    fn validate_prepared(
        &self,
        latent: &Tensor,
        prepared: &PreparedConditioning,
    ) -> candle_gen::Result<()> {
        let (_, channels, h, w) = latent.dims4()?;
        let latent_ch = self.cfg.in_channels / (self.cfg.patch_size * self.cfg.patch_size);
        let matches = prepared.latent_ch == latent_ch
            && channels == prepared.latent_ch
            && (h / self.cfg.patch_size, w / self.cfg.patch_size) == (prepared.ht, prepared.wt)
            && h % self.cfg.patch_size == 0
            && w % self.cfg.patch_size == 0
            && self.dtype == prepared.dtype
            && self.device.location() == prepared.device
            && latent.device().location() == prepared.device;
        if !matches {
            return Err(candle_gen::CandleError::Msg(
                "krea: prepared conditioning request identity, geometry, dtype, or device does not match latent".into(),
            ));
        }
        Ok(())
    }

    /// The changing timestep front-end. The text side was already prepared once for this request.
    fn prepared_time_front_end(&self, timestep: &Tensor) -> Result<(Tensor, Tensor)> {
        self.phase_time_front_end(timestep, None)
    }

    fn phase_time_front_end(
        &self,
        timestep: &Tensor,
        phase: Option<&PhaseAdapterSelection<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let cfg = &self.cfg;
        let dt = self.dtype;

        // Timestep embed → `t`; shared modulation `tvec = time_mod_proj(GELU(t))`.
        let t_sin = temb(timestep, cfg.timestep_embed_dim, &self.device)?.to_dtype(dt)?; // [b, 1, tdim]
        let t = self.time_embed_l2.forward_phase(
            &self.time_embed_l1.forward_phase(&t_sin, phase)?.gelu()?,
            phase,
        )?; // [b, 1, hidden]
        let tvec = self.time_mod_proj.forward_phase(&t.gelu()?, phase)?; // [b, 1, 6·hidden]
        Ok((t, tvec))
    }

    /// Velocity prediction.
    ///
    /// - `latent`: `[b, 16, H, W]` (H, W multiples of `patch_size`),
    /// - `timestep`: `[b]` f32 (raw flow time in `[0, 1]`),
    /// - `context`: `[b, n_tokens, num_text_layers, text_hidden]` — the stacked Qwen3-VL select-layer
    ///   hidden states (sc-7569), already trimmed to the valid token count (no padding).
    ///
    /// Returns the velocity `[b, 16, H, W]`.
    pub fn forward(&self, latent: &Tensor, timestep: &Tensor, context: &Tensor) -> Result<Tensor> {
        self.forward_with_memory(
            latent,
            timestep,
            context,
            self.attn_budget,
            DEFAULT_TRANSFORMER_WINDOW,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|error| match error {
            candle_gen::CandleError::Candle(error) => error,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })
    }

    /// Hook-accepting forward pass through [`CandleBlockStack`] (`SW-7007` / `COMP-3`),
    /// returning `(velocity, diagnostics)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_hooks<H>(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> candle_gen::Result<(Tensor, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Tensor>,
    {
        let (_, _, h, w) = latent.dims4()?;
        let prepared = self.prepare_conditioning(context, (w * 8) as u32, (h * 8) as u32)?;
        self.forward_prepared_with_hooks(
            latent,
            timestep,
            &prepared,
            &[],
            self.attn_budget,
            transformer_window,
            cancel,
            None,
            stack_config,
            hooks,
        )
    }

    /// [`Self::forward`] with the constrained-card attention budget, the rung-4 block window, and
    /// cancellation threaded through the block loop.
    ///
    /// On a streamed trunk the window's blocks are the only block weights resident on the accelerator
    /// at once — the schedule, the release discipline and the typed cancellation all come from
    /// [`candle_gen::block_window::run_windowed`] rather than being re-derived here. `transformer_window`
    /// is the number of consecutive blocks held materialized; see [`DEFAULT_TRANSFORMER_WINDOW`] for
    /// why the shipped value is 1 and why it is still a parameter. It is ignored by the resident arm.
    pub fn forward_with_memory(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_with_memory_and_pag(
            latent,
            timestep,
            context,
            &[],
            attention_scores_budget,
            transformer_window,
            cancel,
        )
    }

    /// [`Self::forward_with_memory`] with optional PAG block perturbation (`perturbed_layers` must
    /// be sorted ascending; empty runs the unperturbed baseline, SW-7176).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_and_pag(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        perturbed_layers: &[u32],
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        let (_, _, h, w) = latent.dims4()?;
        let prepared = self.prepare_conditioning(context, (w * 8) as u32, (h * 8) as u32)?;
        self.forward_prepared_with_memory_and_pag(
            latent,
            timestep,
            &prepared,
            perturbed_layers,
            attention_scores_budget,
            transformer_window,
            cancel,
        )
    }

    /// Denoise from request-owned text conditioning. This is the production count/step-loop seam;
    /// callers build [`PreparedConditioning`] once and reuse it for every seed and Euler step.
    pub(crate) fn forward_prepared_with_memory(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_prepared_with_memory_and_pag(
            latent,
            timestep,
            prepared,
            &[],
            attention_scores_budget,
            transformer_window,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_with_memory_and_pag(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        perturbed_layers: &[u32],
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_prepared_phase(
            latent,
            timestep,
            prepared,
            perturbed_layers,
            attention_scores_budget,
            transformer_window,
            cancel,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_phase(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        perturbed_layers: &[u32],
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        phase: Option<&PhaseAdapterSelection<'_>>,
    ) -> candle_gen::Result<Tensor> {
        let (out, _) = self.forward_prepared_with_hooks(
            latent,
            timestep,
            prepared,
            perturbed_layers,
            attention_scores_budget,
            transformer_window,
            cancel,
            phase,
            None,
            &mut NoopBlockHooks,
        )?;
        Ok(out)
    }

    /// Hook-accepting prepared forward through [`CandleBlockStack`] so callers can attach
    /// `observe`, `perturb`, `checkpoint`, `extra_kv`, and `on_window_open`/`on_window_evict`
    /// hooks to both resident and rung-4 streamed Krea 2 trunks while preserving SC-15792's
    /// window-level batch materialization contract.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_with_hooks<H>(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        perturbed_layers: &[u32],
        attention_scores_budget: usize,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        phase: Option<&PhaseAdapterSelection<'_>>,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> candle_gen::Result<(Tensor, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Tensor>,
    {
        self.validate_prepared(latent, prepared)?;
        let cfg = &self.cfg;
        let p = cfg.patch_size;
        let attention_plan = request_attention_plan(attention_scores_budget, cancel);
        let _int8 = (!candle_gen::op_mode::is_composable_mode())
            .then(|| self.int8_scope())
            .flatten();

        // Image patch embed + changing timestep front-end; text projection/RoPE are request-owned.
        let img = self.embed_image_phase(latent, phase)?; // [b, img_len, hidden]
        candle_gen::execution::component_runtime("krea/transformer", img.device(), img.dtype());
        let (t, tvec) = self.phase_time_front_end(timestep, phase)?;

        // Fuse to the joint sequence and run the single-stream stack under the joint RoPE via
        // the shared CandleBlockStack driver (`SW-7007` / `COMP-3`).
        let combined = prepared.joint_tokens(&img)?; // [b, cap+img_len, hidden]
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let stack_config = match stack_config {
            Some(cfg) => cfg.with_cancel_per_block(true),
            None => {
                let mut cfg = BlockStackConfig::resident_default().with_cancel_per_block(true);
                if !perturbed_layers.is_empty() {
                    cfg = cfg.with_branch(BranchKind::Pag).with_perturbation(
                        BlockPerturbationPolicy::pag_layers(
                            perturbed_layers,
                            prepared.cap_len,
                            BranchSet::PAG,
                        ),
                    );
                }
                cfg
            }
        };
        let (combined, diag) = match &self.blocks {
            TransformerBlocks::Resident(blocks) => stack.run_resident(
                0,
                blocks,
                &stack_config,
                cancel,
                combined,
                hooks,
                |blk, state, _kv, ctx| {
                    let perturb = krea_perturb_after_prefix(ctx.perturbation);
                    blk.forward_with_attention_and_phase(
                        &state,
                        &tvec,
                        &prepared.rcos,
                        &prepared.rsin,
                        attention_plan,
                        prepared.block_guidance(perturb),
                        phase,
                    )
                },
            )?,
            TransformerBlocks::Streamed(weights) => {
                let cfg = &self.cfg;
                let dit_plan = DitPlan::baseline().with_num_layers(cfg.num_layers);
                let streamed_cfg = stack_config
                    .with_window(Some(transformer_window))
                    .with_cancel_per_block(true);
                // SC-15792 rung-4 contract: materialize the entire window (`range`) at once,
                // validate source identity, and drain async CUDA copies ONCE per window so all
                // `window` blocks are simultaneously resident before any block in the window runs.
                candle_gen::block_stack::run_streamed_windows(
                    &stack,
                    &self.device,
                    0,
                    &streamed_cfg,
                    cancel,
                    combined,
                    hooks,
                    // The view is the retained read-only mmap. It caches no tensors — every `get`
                    // reads the mapping and produces a new device tensor — so an `Arc` clone IS a
                    // fresh view, and re-`mmap`ing per window would buy a guarantee the type
                    // already gives.
                    || {
                        weights.ensure_source_unchanged()?;
                        Ok(std::sync::Arc::clone(weights))
                    },
                    |view, range| {
                        let blocks = view.read_source_unchanged(|| {
                            let blocks = materialize_window(view, cfg, &dit_plan, range)?;
                            // Candle's CUDA copies are asynchronous. Drain them before the pin's
                            // post-read check so source replacement during the last/single window
                            // is rejected before the materialized window can execute.
                            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                                &candle_gen::exec_policy::CandleExecPolicy::new(
                                    view.device().clone(),
                                ),
                            )
                            .map_err(|err| match err {
                                candle_gen::CandleError::Candle(ce) => ce,
                                other => candle_gen::candle_core::Error::Msg(other.to_string()),
                            })?;
                            Ok(blocks)
                        })?;
                        Ok(blocks)
                    },
                    |block, state, _kv, ctx| {
                        let perturb = krea_perturb_after_prefix(ctx.perturbation);
                        block.forward_with_attention_and_phase(
                            &state,
                            &tvec,
                            &prepared.rcos,
                            &prepared.rsin,
                            attention_plan,
                            prepared.block_guidance(perturb),
                            phase,
                        )
                    },
                )?
            }
        };

        // Continuous-AdaLN output (SimpleModulation on `t`), then slice the image tokens + unpatchify.
        let out = self.final_layer_phase(&combined, &t, phase)?; // [b, cap+img_len, in_channels]
        let img_out = out.narrow(1, prepared.cap_len, prepared.img_len)?;
        Ok((
            unpatchify(&img_out, prepared.ht, prepared.wt, p, prepared.latent_ch)?,
            diag,
        ))
    }

    /// **Kontext-style edit velocity prediction** (epic 10871 / sc-10877). Identical to
    /// [`forward`](Self::forward) but with one or more in-context reference latents prepended between the
    /// text and the noise: the joint sequence is `[text, refs…, target]`, each reference embedded through
    /// the same frozen `img_in` and positioned at its own RoPE frame ([`RopeTables::build_edit`]). The
    /// `in_channels` is unchanged (64) — this is **sequence** concat, not channel concat.
    ///
    /// - `latent`: the noise target `[b, 16, H, W]`.
    /// - `refs`: the VAE-encoded reference latents, **each at the target resolution** `[b, 16, H, W]`
    ///   (they share the target patch grid); fixed order (image 1, then image 2 — sc-10878). Empty ⇒
    ///   byte-identical to [`forward`](Self::forward) (the rope table falls back to `build_t2i`).
    /// - `context`: the (optionally image-grounded, P2) `[b, n_tokens, num_text_layers, text_hidden]`.
    ///
    /// Returns the velocity for the **target** tokens only `[b, 16, H, W]` (the reference tokens are
    /// conditioning; their output slice is discarded).
    pub fn forward_edit(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        refs: &[Tensor],
    ) -> Result<Tensor> {
        self.forward_edit_with_memory(
            latent,
            timestep,
            context,
            refs,
            self.attn_budget,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|error| match error {
            candle_gen::CandleError::Candle(error) => error,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })
    }

    /// [`Self::forward_edit`] with the constrained-card attention budget and cancellation threaded
    /// through the block loop — the edit twin of [`Self::forward_with_memory`].
    ///
    /// The cancel checkpoint is what makes a **long** step interruptible (sc-16003). The sampler's
    /// between-steps poll reads the flag once per step, immediately before calling the model, which is
    /// useless when one step runs for minutes: an edit's joint sequence is `cap_len + (n_refs + 1) ·
    /// img_len`, so a 2048² edit runs ~37k tokens and ~45 s per step. With no checkpoint inside the
    /// forward the consumer trips the flag, nothing reads it until the step ends, and the worker's
    /// bounded wind-down exhausts its grace and abandons the join — `abort()` is inert on a
    /// `spawn_blocking` task, so the GPU work keeps running unattributed while the UI shows
    /// "Cancelling…". Per block bounds that to one block (~2 s at 2048²).
    pub fn forward_edit_with_memory(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        refs: &[Tensor],
        attention_scores_budget: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        let prepared = self.prepare_edit_conditioning(
            context,
            refs,
            // The prepared state takes pixel geometry; derive it from the target latent.
            (latent.dim(3)? * 8) as u32,
            (latent.dim(2)? * 8) as u32,
        )?;
        self.forward_edit_prepared_with_memory(
            latent,
            timestep,
            &prepared,
            attention_scores_budget,
            cancel,
        )
    }

    /// Edit denoise from prepared text/reference conditioning. References are embedded exactly once
    /// by [`Self::prepare_edit_conditioning`], then retained across the complete seed/step loop.
    pub(crate) fn forward_edit_prepared_with_memory(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        attention_scores_budget: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_edit_prepared_with_memory_and_pag(
            latent,
            timestep,
            prepared,
            &[],
            attention_scores_budget,
            cancel,
        )
    }

    pub(crate) fn forward_edit_prepared_with_memory_and_pag(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        perturbed_layers: &[u32],
        attention_scores_budget: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.validate_prepared(latent, prepared)?;
        let cfg = &self.cfg;
        let p = cfg.patch_size;
        let attention_plan = request_attention_plan(attention_scores_budget, cancel);
        let _int8 = (!candle_gen::op_mode::is_composable_mode())
            .then(|| self.int8_scope())
            .flatten();
        let target_offset = prepared.cap_len + prepared.ref_len()?;

        // Target image tokens change per denoise step; text/reference tokens were prepared once.
        let img = self.embed_image(latent)?;
        candle_gen::execution::component_runtime("krea/transformer", img.device(), img.dtype());
        let (t, tvec) = self.prepared_time_front_end(timestep)?;

        // Joint sequence `[ctx, refs…, target]` (references BEFORE the noise — the Krea2Edit contract).
        let combined = prepared.joint_tokens(&img)?;

        let TransformerBlocks::Resident(blocks) = &self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "Krea block streaming is supported only for ordinary text-to-image denoise".into(),
            ));
        };
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let mut edit_cfg = BlockStackConfig::resident_default().with_cancel_per_block(true);
        if !perturbed_layers.is_empty() {
            edit_cfg = edit_cfg.with_branch(BranchKind::Pag).with_perturbation(
                BlockPerturbationPolicy::pag_layers(
                    perturbed_layers,
                    target_offset,
                    BranchSet::PAG,
                ),
            );
        }
        let (combined, _) = stack.run_resident(
            0,
            blocks,
            &edit_cfg,
            cancel,
            combined,
            &mut NoopBlockHooks,
            |blk, state, _kv, ctx| {
                let perturb = krea_perturb_after_prefix(ctx.perturbation);
                blk.forward_with_attention_and_phase(
                    &state,
                    &tvec,
                    &prepared.rcos,
                    &prepared.rsin,
                    attention_plan,
                    prepared.block_guidance(perturb),
                    None,
                )
            },
        )?;

        // Slice the TARGET tokens (they sit last, after the text + all reference blocks) + unpatchify.
        let out = self.final_layer(&combined, &t)?;
        let img_out = out.narrow(1, target_offset, prepared.img_len)?;
        Ok(unpatchify(
            &img_out,
            prepared.ht,
            prepared.wt,
            p,
            prepared.latent_ch,
        )?)
    }

    /// Reference `LastLayer`: `SimpleModulation(t) = t + scale_shift_table` → `(scale, shift)`;
    /// `Linear((1+scale)·RMSNorm(x) + shift)`.
    fn final_layer(&self, x: &Tensor, t: &Tensor) -> Result<Tensor> {
        self.final_layer_phase(x, t, None)
    }

    fn final_layer_phase(
        &self,
        x: &Tensor,
        t: &Tensor,
        phase: Option<&PhaseAdapterSelection<'_>>,
    ) -> Result<Tensor> {
        let m = t.broadcast_add(&self.final_sstable)?; // [b, 2, hidden] (t broadcasts 1→2)
        let scale = m.narrow(1, 0, 1)?; // [b, 1, hidden]
        let shift = m.narrow(1, 1, 1)?;
        let normed = self.final_norm.modulate(x, &scale, &shift)?;
        self.final_linear.forward_phase(&normed, phase)
    }
}

impl AdaptLoraHost for Krea2Transformer {
    /// Visit ONLY the resident single-stream attention targets (`transformer_blocks.{i}.attn.{to_q,
    /// to_k,to_v,to_out.0}`) in exact install order — matching the historical training surface
    /// ([`KREA_ATTN_TARGETS`], disjoint from [`crate::adapters::AdditiveDit`]). Refuses streamed
    /// trunks and non-`Adapt` projections with a typed error.
    fn visit_adapt_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "Krea streamed blocks cannot host trainable LoRA/LoKr adapters".into(),
            ));
        };
        for (i, blk) in blocks.iter_mut().enumerate() {
            blk.visit_trainable_attn_mut(&format!("transformer_blocks.{i}"), f)?;
        }
        Ok(())
    }
}

impl crate::adapters::AdditiveDit for Krea2Transformer {
    /// The txt2img adapter surface: per-block attention + SwiGLU FFN (via the inner
    /// [`Self::visit_adaptable_mut`]) PLUS the front-end + final leaves (sc-11720 wide surface). The
    /// Every shipping dense, MLX-packed, and INT8-ConvRot `QLinear` is residual-capable; bench-only
    /// NVFP4/probed projections are never selected by the registered generator route.
    fn visit_additive(
        &mut self,
        f: &mut dyn FnMut(&str, &mut dyn crate::adapters::AdditiveProj) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.lifecycle = Arc::new(());
        self.conditioning_preparable = false;
        self.visit_adaptable_mut(&mut |path, a| f(path, a))?;
        for (path, proj) in [
            ("img_in", &mut self.img_in),
            ("time_embed.linear_1", &mut self.time_embed_l1),
            ("time_embed.linear_2", &mut self.time_embed_l2),
            ("time_mod_proj", &mut self.time_mod_proj),
            ("txt_in.linear_1", &mut self.txt_in_l1),
            ("txt_in.linear_2", &mut self.txt_in_l2),
            ("final_layer.linear", &mut self.final_linear),
        ] {
            if let Some(projection) = proj.as_additive_mut() {
                f(path, projection)?;
            }
        }
        Ok(())
    }

    fn adapter_device(&self) -> Device {
        self.device.clone()
    }

    fn adapter_surface_hint(&self) -> &'static str {
        "expected bare/PEFT `<path>.lora_A/B.weight` (LoRA) or `<module>.lokr_w1/w2` (LoKr) over the DiT \
         attention (to_q|to_k|to_v|to_gate|to_out.0) + SwiGLU FFN (ff.gate|ff.up|ff.down) across the \
         single-stream transformer_blocks and text_fusion blocks, plus the front-end \
         (img_in|time_embed.linear_1/2|time_mod_proj|txt_in.linear_1/2|final_layer.linear) projections; \
         or a ComfyUI/\
         lightx2v `<module>.diff`/`.diff_b` diff-patch (full-weight/bias delta, incl. the \
         text_fusion.projector 12→1 collapse). Conv-layer / text-encoder adapters are out of surface"
    }
}

/// Reference `temb`: `freqs = exp(−ln(1e4)·arange(half)/half)`, `args = (timestep·1e3)·freqs`,
/// `concat([cos, sin], −1)` (cos-first). `timestep`: `[b]` → `[b, 1, dim]` (a per-sample vector that
/// broadcasts over the sequence). Built in f32 (the reference upcasts).
pub(crate) fn temb(timestep: &Tensor, dim: usize, _device: &Device) -> Result<Tensor> {
    candle_gen::timestep::timestep_sincos_with_spec(
        timestep,
        dim,
        &candle_gen::timestep::SinusoidSpec::diffusers_scaled(1000.0),
    )?
    .unsqueeze(1)
}

/// Reference `rearrange("b c (h ph) (w pw) -> b (h w) (c ph pw)")`: `[b, C, H, W] →
/// [b, (H/p)(W/p), C·p·p]` with **channel-major** patch flattening (NOT boogu's `(ph pw c)`).
pub(crate) fn patchify(latent: &Tensor, p: usize) -> Result<Tensor> {
    candle_gen::patchify::patchify_2d(latent, p, candle_gen::patchify::PatchOrder::ChannelFirst)
}

/// Inverse of [`patchify`] (`"b (h w) (c ph pw) -> b c (h ph) (w pw)"`): `[b, (h)(w), C·p·p] →
/// [b, C, h·p, w·p]`.
pub(crate) fn unpatchify(
    tokens: &Tensor,
    ht: usize,
    wt: usize,
    p: usize,
    c: usize,
) -> Result<Tensor> {
    candle_gen::patchify::unpatchify_2d(
        tokens,
        ht,
        wt,
        p,
        c,
        candle_gen::patchify::PatchOrder::ChannelFirst,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    /// The resident/edit trunk's per-block cancel checkpoint. (The streamed trunk moved onto
    /// `candle_gen::block_window::run_windowed` in SC-15792 and no longer uses this helper; its
    /// cancellation is covered by `streamed_cancel_is_typed_and_stops_inside_the_trunk` below.)
    #[test]
    fn resident_block_fold_stops_before_loading_the_next_block_after_cancel() {
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let cancel_from_block = cancel.clone();
        let mut visited = Vec::new();
        let error = fold_block_sequence(4, &cancel, 0usize, |index, count| {
            visited.push(index);
            if index == 0 {
                cancel_from_block.cancel();
            }
            Ok(count + 1)
        })
        .unwrap_err();
        assert!(matches!(error, candle_gen::CandleError::Canceled));
        assert_eq!(visited, vec![0]);
    }

    /// Fixture-driven `(resident, streamed, cfg, latent, timestep, context)` for the rung-4 tests.
    /// Six blocks so window 4 leaves a ragged 2-block tail.
    #[allow(clippy::type_complexity)]
    fn streamed_pair(
        tmp: &tempfile::TempDir,
    ) -> (Krea2Transformer, Krea2Transformer, Tensor, Tensor, Tensor) {
        let (resident, streamed, cfg) = crate::testfix::tiny_transformer_streamed_pair(tmp, 6);
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let latent = crate::testfix::rnd(&[1, latent_ch, 4, 4]);
        let timestep = Tensor::from_vec(vec![0.3f32], 1, &Device::Cpu).unwrap();
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        (resident, streamed, latent, timestep, context)
    }

    /// **SC-15792's parity criterion.** The windowed trunk must produce the resident trunk's output
    /// exactly — not to a tolerance — at every window size including one with a ragged tail.
    ///
    /// Exactness is available and therefore required: rung 4 re-orders *when* weights are read, never
    /// what arithmetic runs on them, so any deviation is a defect rather than accumulated error. The
    /// ragged case (window 4 over 6 blocks) is the arm that catches a driver whose last window is
    /// mis-clamped — it would silently skip layers and still return a plausible tensor.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_trunk_is_bit_identical_to_the_resident_trunk_at_every_window() {
        let tmp = tempfile::tempdir().unwrap();
        let (resident, streamed, latent, timestep, context) = streamed_pair(&tmp);
        let cancel = candle_gen::gen_core::CancelFlag::default();

        let want = resident
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .expect("the resident trunk renders");

        for window in [1usize, 2, 3, 4, 6, 99] {
            let got = streamed
                .forward_with_memory(
                    &latent,
                    &timestep,
                    &context,
                    candle_gen::ATTN_SCORES_BUDGET,
                    window,
                    &cancel,
                )
                .unwrap_or_else(|e| panic!("streamed trunk at window {window}: {e:?}"));

            assert_eq!(got.dims(), want.dims(), "window {window}: shape");
            let max_delta = (&got - &want)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap();
            assert_eq!(
                max_delta, 0.0,
                "window {window}: streaming must not change the math (max |delta| {max_delta})"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::streamed_trunk_is_bit_identical_to_the_resident_trunk_at_every_window");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_krea_raw_and_control_streamed_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let (resident, streamed, latent, timestep, context) = streamed_pair(&tmp);
        let cancel = candle_gen::gen_core::CancelFlag::default();

        let want = resident
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .unwrap();
        let got = streamed
            .forward_with_memory(&latent, &timestep, &context, 32, 1, &cancel)
            .unwrap();
        let max_diff = (&got - &want)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "krea resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_krea_raw_and_control_streamed_parity");
    }

    /// The parity assertion above is only worth its green if it can go red. A window that silently
    /// dropped its ragged tail — the exact failure `BlockPlan`'s clamping prevents — must produce a
    /// DIFFERENT tensor, or `streamed_trunk_is_bit_identical_to_the_resident_trunk_at_every_window`
    /// would pass with the last blocks never running.
    ///
    /// Stated as a property of the fixture rather than by mutating the driver: running the trunk
    /// truncated to 4 of its 6 blocks must not coincidentally equal the full trunk.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_trunk_that_skipped_its_tail_would_not_match() {
        let tmp = tempfile::tempdir().unwrap();
        let (resident, _streamed, latent, timestep, context) = streamed_pair(&tmp);
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let full = resident
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .unwrap();

        // A 4-block trunk over the same weights = "window 4 dropped the ragged tail".
        let (truncated, _, _) = crate::testfix::tiny_transformer_streamed_pair(&tmp, 4);
        let short = truncated
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .unwrap();

        let delta = (&short - &full)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert!(
            delta > 0.0,
            "the parity test would be vacuous: a trunk missing two blocks matched the full one"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::a_trunk_that_skipped_its_tail_would_not_match");
    }

    /// A cancel tripped mid-trunk surfaces as the TYPED `Canceled` through the streamed driver, and
    /// bridges to `gen_core::Error::Canceled`. A stringified `Msg` here would report a cancelled
    /// render as a failed job (sc-4481) — the exact regression SC-15754 had to fix on the MLX twin,
    /// and the path now crosses two `From` conversions either of which could flatten it.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_cancel_is_typed_and_stops_inside_the_trunk() {
        let tmp = tempfile::tempdir().unwrap();
        let (_resident, streamed, latent, timestep, context) = streamed_pair(&tmp);

        let cancelled = candle_gen::gen_core::CancelFlag::default();
        cancelled.cancel();
        let error = streamed
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancelled,
            )
            .expect_err("a tripped flag must abort the streamed trunk");

        assert!(
            matches!(error, candle_gen::CandleError::Canceled),
            "expected the typed Canceled, got {error:?}"
        );
        assert!(matches!(
            candle_gen::gen_core::Error::from(error),
            candle_gen::gen_core::Error::Canceled
        ));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::streamed_cancel_is_typed_and_stops_inside_the_trunk");
    }

    /// A degenerate window is a typed error, not a hang. `BlockPlan::new` rejects 0, and the streamed
    /// arm must surface that rather than looping forever on a zero-length step.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_zero_window_is_rejected_rather_than_looping() {
        let tmp = tempfile::tempdir().unwrap();
        let (_resident, streamed, latent, timestep, context) = streamed_pair(&tmp);
        let error = streamed
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                0,
                &candle_gen::gen_core::CancelFlag::default(),
            )
            .expect_err("a zero window must be rejected");
        assert!(
            matches!(error, candle_gen::CandleError::Msg(ref m) if m.contains("window")),
            "{error:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::a_zero_window_is_rejected_rather_than_looping");
    }

    /// **The CPU half of the rung's mutation check.** Every block in the window must be live at
    /// once, because that — not the loop shape — is what makes peak `window x per-block bytes`.
    ///
    /// This exists because the failure mode is silent in the worst way: loading blocks one at a time
    /// inside the forward loop produces identical output, raises no error, and executes a window of 1
    /// whatever the selector asked for. Adversarial review of SC-15792 demonstrated it — inlining the
    /// materialization left all 199 tests in this crate green — so a comment warning about it was not
    /// coverage. The GPU twin (`defeating_the_release_restores_the_resident_peak`) measures the peak;
    /// this one runs on every CI lane and needs no accelerator.
    #[test]
    fn a_window_materializes_every_block_before_any_of_them_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let (_resident, streamed, cfg) = crate::testfix::tiny_transformer_streamed_pair(&tmp, 6);
        let dit_plan = DitPlan::baseline().with_num_layers(cfg.num_layers);
        let TransformerBlocks::Streamed(weights) = &streamed.blocks else {
            panic!("the fixture must produce a streamed trunk");
        };

        for window in [1usize, 2, 3, 4] {
            let plan = BlockPlan::new(cfg.num_layers, window).unwrap();
            for range in plan.windows() {
                let want = range.len();
                let blocks = materialize_window(weights, &cfg, &dit_plan, range.clone())
                    .unwrap_or_else(|e| panic!("window {window}, blocks {range:?}: {e:?}"));
                assert_eq!(
                    blocks.len(),
                    want,
                    "window {window}, blocks {range:?}: {} blocks were materialized together, not \
                     {want}. Peak is then `1 x per-block bytes` regardless of the selected window, \
                     and the rung reports a bound it does not hold.",
                    blocks.len()
                );
            }
        }
    }

    /// **The configuration SC-15791 flagged as untested.** Its release-semantics arms all ran on one
    /// device and one stream, where CUDA's stream-ordered allocator guarantees reuse ordering a
    /// priori; it said so explicitly and refused to treat that as licence to relax sc-12195's
    /// phase-boundary sync. The nearest untested shape is a window driver materializing from a worker
    /// thread, so it is driven here rather than left as an assumption.
    ///
    /// CPU cannot reproduce a CUDA stream race — what this pins is that the driver is `Send`-safe and
    /// order-preserving off the main thread, so the CUDA arm in
    /// `rung4_block_window_real_weights.rs` has a compiled, exercised path to run.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_output_is_identical_when_driven_from_a_worker_thread() {
        let tmp = tempfile::tempdir().unwrap();
        let (_resident, streamed, latent, timestep, context) = streamed_pair(&tmp);
        let cancel = candle_gen::gen_core::CancelFlag::default();

        let run = |dit: &Krea2Transformer| {
            dit.forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
        };

        let on_main = run(&streamed).expect("main-thread render");
        let on_worker = std::thread::scope(|s| s.spawn(|| run(&streamed)).join().unwrap())
            .expect("worker-thread render");

        let delta = (&on_worker - &on_main)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert_eq!(
            delta, 0.0,
            "materializing windows from a worker thread must not change the output"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::streamed_output_is_identical_when_driven_from_a_worker_thread");
    }

    /// The packed rows carry the role their tokens have: references are context of both prompts,
    /// not guided media. Every token is filled with a number that names its source.
    #[test]
    fn nag_layout_labels_references_as_shared() {
        let dev = Device::Cpu;
        let tokens = |rows: usize, fill: f32| Tensor::full(fill, (1, rows, 4), &dev).unwrap();
        // The image is 2x2 tokens; the rope of a caption row holds its fill, the image rope is 0.
        let prepared = |cap_len: usize, fill: f32, refs: &[f32]| {
            let image = tokens(4 * (refs.len() + 1), 0.0);
            let rope = Tensor::cat(&[&tokens(cap_len, fill), &image], 1).unwrap();
            PreparedConditioning {
                context: tokens(cap_len, fill),
                cap_len,
                ht: 2,
                wt: 2,
                img_len: 4,
                latent_ch: 1,
                dtype: DType::F32,
                device: dev.location(),
                rcos: rope.clone(),
                rsin: rope,
                refs: refs.iter().map(|&fill| tokens(4, fill)).collect(),
                nag: None,
            }
        };
        let column = |x: &Tensor| {
            let x = x.narrow(2, 0, 1).unwrap().flatten_all().unwrap();
            x.to_vec1::<f32>().unwrap()
        };
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        for refs in [&[][..], &[21.0, 22.0]] {
            let (joint, separate) = prepared(3, 1.0, refs)
                .bind_negative(Some(prepared(5, 9.0, refs)), Some(&config))
                .unwrap();
            assert!(separate.is_none());
            let block::BlockGuidance::Nag(nag) = joint.block_guidance(None) else {
                panic!("bound conditioning must declare NAG");
            };
            let shared = 4 * refs.len();
            let expected = NagLayout::joint([
                NagSpan::positive(3),
                NagSpan::shared(shared),
                NagSpan::target(4),
                NagSpan::negative(5),
            ])
            .unwrap();
            assert_eq!(*nag.layout, expected);

            let packed = joint.joint_tokens(&tokens(4, 30.0)).unwrap();
            let mut rows = vec![1.0; 3];
            rows.extend(refs.iter().flat_map(|&fill| [fill; 4]));
            rows.extend([30.0; 4]);
            rows.extend([9.0; 5]);
            assert_eq!(column(&packed), rows);
            let mut rope = vec![1.0; 3];
            rope.extend(vec![0.0; shared + 4]);
            rope.extend([9.0; 5]);
            assert_eq!(column(&joint.rcos), rope);
            assert_eq!(column(&joint.rsin), rope);
        }

        // Without resolved NAG the pair stays two ordinary conditionings.
        let (positive, negative) = prepared(3, 1.0, &[])
            .bind_negative(Some(prepared(5, 9.0, &[])), None)
            .unwrap();
        assert_eq!((positive.cap_len, negative.unwrap().cap_len), (3, 5));
        assert!(matches!(
            positive.block_guidance(Some(3)),
            block::BlockGuidance::Ordinary(Some(3))
        ));
    }

    /// The prepared seam owns text fusion + RoPE once for a complete request, while each seeded
    /// denoise step retains byte-identical output. The tiny CPU fixture covers the resident and the
    /// streamed storage variants without model weights or accelerator hardware.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_conditioning_is_once_per_request_and_matches_unprepared_for_every_storage_variant()
    {
        let tmp = tempfile::tempdir().unwrap();
        let (resident, streamed, latent, timestep, context) = streamed_pair(&tmp);
        let cancel = candle_gen::gen_core::CancelFlag::default();
        for (name, dit) in [("resident", &resident), ("streamed", &streamed)] {
            reset_prepared_conditioning_builds();
            let prepared = dit
                .prepare_conditioning(&context, 32, 32)
                .unwrap_or_else(|error| panic!("{name}: prepare: {error}"));
            assert_eq!(
                prepared_conditioning_builds(),
                1,
                "{name}: one request plan"
            );
            for time in [0.1_f32, 0.7] {
                let t = Tensor::from_vec(vec![time], 1, &Device::Cpu).unwrap();
                let expected = dit
                    .forward_with_memory(
                        &latent,
                        &t,
                        &context,
                        candle_gen::ATTN_SCORES_BUDGET,
                        DEFAULT_TRANSFORMER_WINDOW,
                        &cancel,
                    )
                    .unwrap_or_else(|error| panic!("{name}: baseline: {error}"));
                // The baseline convenience wrapper constructs its own one-shot plan; reset the test
                // counter before asserting the production reused-plan path does no new prep work.
                reset_prepared_conditioning_builds();
                let got = dit
                    .forward_prepared_with_memory(
                        &latent,
                        &t,
                        &prepared,
                        candle_gen::ATTN_SCORES_BUDGET,
                        DEFAULT_TRANSFORMER_WINDOW,
                        &cancel,
                    )
                    .unwrap_or_else(|error| panic!("{name}: prepared: {error}"));
                assert_eq!(
                    prepared_conditioning_builds(),
                    0,
                    "{name}: step reused plan"
                );
                let max = (&got - &expected)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_vec0::<f32>()
                    .unwrap();
                assert_eq!(max, 0.0, "{name}: prepared output parity at t={time}");
            }
        }

        let negative = context.narrow(1, 0, 1).unwrap();
        let config = candle_gen::gen_core::NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        };
        let guided = |dit: &Krea2Transformer| {
            let positive = dit.prepare_conditioning(&context, 32, 32).unwrap();
            let negative = dit.prepare_conditioning(&negative, 32, 32).unwrap();
            let (joint, separate) = positive
                .bind_negative(Some(negative), Some(&config))
                .unwrap();
            assert!(
                separate.is_none(),
                "the negative caption must share the denoiser"
            );
            dit.forward_prepared_with_memory(&latent, &timestep, &joint, 128, 1, &cancel)
                .unwrap()
        };
        let reference = guided(&resident);
        let bounded = guided(&streamed);
        let baseline = resident
            .forward_with_memory(&latent, &timestep, &context, 128, 1, &cancel)
            .unwrap();
        let values = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let reference = values(reference);
        assert!(reference.iter().all(|x| x.is_finite()));
        assert_eq!(
            reference,
            values(bounded),
            "staging must preserve every guided value"
        );
        assert_ne!(
            reference,
            values(baseline),
            "changing the caption must steer the fixture"
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_conditioning_is_once_per_request_and_matches_unprepared_for_every_storage_variant");
    }

    /// Krea deliberately keeps sampler state independent of the DiT compute dtype. The image embed
    /// normalizes each changing latent to the model dtype, so request-owned conditioning must accept
    /// a same-device, same-geometry source dtype and remain byte-identical to the convenience seam.
    /// The CPU fixture uses the inverse of production's F32-sampler/BF16-model pairing because Candle
    /// CPU does not implement BF16 matmul; the validator and embed conversion contract are symmetric.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_conditioning_accepts_a_normalizable_sampler_dtype_and_binds_model_dtype() {
        let tmp = tempfile::tempdir().unwrap();
        let (dit, cfg) = crate::testfix::tiny_transformer(&tmp);
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let latent = crate::testfix::rnd(&[1, latent_ch, 4, 4])
            .to_dtype(DType::BF16)
            .unwrap();
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        let timestep = Tensor::from_vec(vec![0.5_f32], 1, &Device::Cpu).unwrap();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        assert_eq!(
            latent.dtype(),
            DType::BF16,
            "source dtype differs from the model"
        );

        let expected = dit
            .forward_with_memory(
                &latent,
                &timestep,
                &context,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .expect("the convenience seam accepts mixed sampler/model dtypes");
        let prepared = dit.prepare_conditioning(&context, 32, 32).unwrap();
        let got = dit
            .forward_prepared_with_memory(
                &latent,
                &timestep,
                &prepared,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &cancel,
            )
            .expect("request-owned conditioning accepts the normalizable sampler state");
        let max = (&got - &expected)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert_eq!(max, 0.0, "mixed-dtype prepared output parity");

        let mut wrong_model = dit.prepare_conditioning(&context, 32, 32).unwrap();
        wrong_model.dtype = DType::BF16;
        let error = dit
            .validate_prepared(&latent, &wrong_model)
            .expect_err("prepared provider dtype must stay bound to the model");
        assert!(
            matches!(error, candle_gen::CandleError::Msg(ref message) if message.contains("prepared conditioning request identity")),
            "expected model-identity rejection, got {error:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_conditioning_accepts_a_normalizable_sampler_dtype_and_binds_model_dtype");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_conditioning_rejects_a_mismatched_geometry_before_denoising() {
        let tmp = tempfile::tempdir().unwrap();
        let (dit, cfg) = crate::testfix::tiny_transformer(&tmp);
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        let prepared = dit.prepare_conditioning(&context, 32, 32).unwrap();
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let wrong = crate::testfix::rnd(&[1, latent_ch, 8, 4]);
        let t = Tensor::from_vec(vec![0.5_f32], 1, &Device::Cpu).unwrap();
        let error = dit
            .forward_prepared_with_memory(
                &wrong,
                &t,
                &prepared,
                candle_gen::ATTN_SCORES_BUDGET,
                DEFAULT_TRANSFORMER_WINDOW,
                &candle_gen::gen_core::CancelFlag::default(),
            )
            .expect_err("stale prepared geometry must be rejected before a block runs");
        assert!(
            matches!(error, candle_gen::CandleError::Msg(ref message) if message.contains("prepared conditioning request identity")),
            "expected typed prepared-state rejection, got {error:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_conditioning_rejects_a_mismatched_geometry_before_denoising");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_edit_conditioning_reuses_reference_tokens_with_output_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let (dit, cfg) = crate::testfix::tiny_transformer(&tmp);
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let latent = crate::testfix::rnd(&[1, latent_ch, 4, 4]);
        let reference = crate::testfix::rnd(&[1, latent_ch, 4, 4]);
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        let cancel = candle_gen::gen_core::CancelFlag::default();

        reset_prepared_conditioning_builds();
        let prepared = dit
            .prepare_edit_conditioning(&context, std::slice::from_ref(&reference), 32, 32)
            .unwrap();
        assert_eq!(prepared_conditioning_builds(), 1, "one edit request plan");
        for sigma in [0.2_f32, 0.8] {
            let t = Tensor::from_vec(vec![sigma], 1, &Device::Cpu).unwrap();
            let expected = dit
                .forward_edit_with_memory(
                    &latent,
                    &t,
                    &context,
                    std::slice::from_ref(&reference),
                    candle_gen::ATTN_SCORES_BUDGET,
                    &cancel,
                )
                .unwrap();
            reset_prepared_conditioning_builds();
            let got = dit
                .forward_edit_prepared_with_memory(
                    &latent,
                    &t,
                    &prepared,
                    candle_gen::ATTN_SCORES_BUDGET,
                    &cancel,
                )
                .unwrap();
            assert_eq!(prepared_conditioning_builds(), 0, "edit step reused plan");
            let max = (&got - &expected)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap();
            assert_eq!(max, 0.0, "prepared edit parity at sigma={sigma}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_edit_conditioning_reuses_reference_tokens_with_output_parity");
    }

    #[test]
    fn patchify_roundtrips_channel_major() {
        let dev = Device::Cpu;
        // [1, 4, 4, 6] with p=2 → 2×3 grid, 4·2·2 = 16 packed channels.
        let x = Tensor::arange(0f32, (4 * 4 * 6) as f32, &dev)
            .unwrap()
            .reshape((1, 4, 4, 6))
            .unwrap();
        let packed = patchify(&x, 2).unwrap();
        assert_eq!(packed.dims(), &[1, 2 * 3, 4 * 2 * 2]);
        let back = unpatchify(&packed, 2, 3, 2, 4).unwrap();
        assert_eq!(back.dims(), x.dims());
        let a = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = back.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(a, b, "patchify∘unpatchify must be the identity");
    }

    #[test]
    fn temb_is_cos_first_and_scaled() {
        let dev = Device::Cpu;
        // t = 0 → all angles 0 → cos half = 1, sin half = 0.
        let t = Tensor::from_vec(vec![0f32], (1,), &dev).unwrap();
        let e = temb(&t, 8, &dev).unwrap();
        assert_eq!(e.dims(), &[1, 1, 8]);
        let v = e.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            v[..4].iter().all(|&x| (x - 1.0).abs() < 1e-6),
            "cos-first half = 1 at t=0"
        );
        assert!(
            v[4..].iter().all(|&x| x.abs() < 1e-6),
            "sin half = 0 at t=0"
        );
    }

    /// sc-14163 (candle parity, real-transformer coverage): the inference [`Krea2Transformer`]'s
    /// additive-adapter surface — [`AdditiveDit::visit_additive`], the surface `install_additive` pushes
    /// residuals onto and `clear_adapters` resets — must include ALL SEVEN front-end/global projections,
    /// crucially `time_mod_proj`. Its native `tproj.1` turbo-LoRA target carries an essential low-rank
    /// residual; MLX already routes it via `adaptable_mut`, and this PR added it to candle's surface.
    /// Built on a REAL dense-tier DiT (not the string normalizer, not a hand-rolled `MockDit`): on a dense
    /// tier every front-end `QLinear` yields an adapter-capable `AdaptLinear`, so all seven are visited.
    /// **Discriminating:** a future edit that re-drops `time_mod_proj` from `visit_additive` fails here —
    /// the exact false-green this test exists to prevent.
    #[test]
    fn additive_surface_includes_all_seven_global_projections() {
        use crate::adapters::AdditiveDit;

        let tmp = tempfile::tempdir().unwrap();
        let (mut dit, _cfg) = crate::testfix::tiny_transformer(&tmp);

        let mut visited: Vec<String> = Vec::new();
        dit.visit_additive(&mut |p, _proj| {
            visited.push(p.to_string());
            Ok(())
        })
        .unwrap();

        // All seven front-end/global projections must be on the surface. `time_mod_proj` is the leaf this
        // PR added (sc-14163); dropping it again would fail this assertion.
        for leaf in [
            "img_in",
            "time_embed.linear_1",
            "time_embed.linear_2",
            "time_mod_proj",
            "txt_in.linear_1",
            "txt_in.linear_2",
            "final_layer.linear",
        ] {
            assert!(
                visited.iter().any(|p| p == leaf),
                "additive surface missing front-end leaf `{leaf}` — visited: {visited:?}"
            );
        }
        // Sanity that the walk actually yielded the block targets too (so the front-end match is not a
        // walk that produced nothing): one representative block-0 attention target suffices.
        assert!(
            visited
                .iter()
                .any(|p| p == "transformer_blocks.0.attn.to_q"),
            "additive surface missing the block attention targets — visited: {visited:?}"
        );
    }

    // sc-11201 / F-089: the RoPE cache must hold both true-CFG geometries at once so alternating
    // cond/uncond forwards don't thrash it (rebuild every step). We exercise the bounded cache
    // directly (it is model-independent) rather than standing up a full DiT.
    #[test]
    fn rope_cache_keeps_both_cfg_legs_resident() {
        let cache: RopeCache<usize, i32> = RopeCache::new(ROPE_CACHE_CAP);
        // Two alternating geometries stand in for the CFG cond (cap_len=77) and uncond (cap_len=12)
        // token counts. `builds` counts how many times the (expensive) table build actually runs.
        let mut builds = 0usize;
        let (cond, uncond) = (77usize, 12usize);
        for step in 0..52 {
            for &cap in &[cond, uncond] {
                let v = cache
                    .get_or_build(cap, || {
                        builds += 1;
                        Ok::<_, ()>(cap as i32 * 10)
                    })
                    .unwrap();
                // Every hit returns exactly what a fresh build would (value keyed on geometry).
                assert_eq!(v, cap as i32 * 10, "cached value must equal a fresh build");
                let _ = step;
            }
        }
        // 52 steps × 2 legs = 104 forwards, but only the first touch of each geometry builds:
        // the single-entry cache would have rebuilt on all 104. This proves no thrash.
        assert_eq!(
            builds, 2,
            "each CFG geometry built exactly once across all steps"
        );
    }

    /// sc-16003: the **edit** forward must honor the request's cancel flag inside its block loop, and it
    /// must be otherwise byte-identical to the plain wrapper.
    ///
    /// The sampler's between-steps poll is not enough on this path: an edit's joint sequence is
    /// `cap_len + (n_refs + 1) · img_len`, so a 2048² edit step is ~45 s. A cancel tripped mid-step used
    /// to go unread until the step ended — by which time the worker's bounded wind-down had exhausted its
    /// grace and abandoned a `spawn_blocking` join `abort()` cannot stop, leaving live GPU work behind.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn edit_forward_honors_the_cancel_flag_per_block() {
        use candle_gen::gen_core::CancelFlag;

        let tmp = tempfile::tempdir().unwrap();
        let (dit, cfg) = crate::testfix::tiny_transformer(&tmp);
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let latent = crate::testfix::rnd(&[1, latent_ch, 4, 4]);
        let timestep = Tensor::from_vec(vec![0.7f32], 1, &Device::Cpu).unwrap();
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        let refs = [crate::testfix::rnd(&[1, latent_ch, 4, 4])];
        let run = |cancel: &CancelFlag| {
            dit.forward_edit_with_memory(
                &latent,
                &timestep,
                &context,
                &refs,
                candle_gen::ATTN_SCORES_BUDGET,
                cancel,
            )
        };

        // An untripped flag is inert: identical to the plain `forward_edit` wrapper, value for value.
        let live = run(&CancelFlag::default()).expect("an untripped flag must not cancel");
        let plain = dit
            .forward_edit(&latent, &timestep, &context, &refs)
            .expect("the plain wrapper still works");
        assert_eq!(live.dims(), plain.dims(), "edit output shape");
        let diff = (&live - &plain)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert_eq!(
            diff, 0.0,
            "threading the cancel flag must not change the math"
        );

        // Tripped: the TYPED `Canceled`, which bridges to `gen_core::Error::Canceled` — the worker and
        // the gen-core conformance suite key off it (sc-4481), so a stringified `Msg` would read as a
        // backend failure and surface as "generation failed" instead of a clean cancel.
        let cancelled = CancelFlag::default();
        cancelled.cancel();
        let error = run(&cancelled).expect_err("a tripped flag must abort the edit forward");
        assert!(
            matches!(error, candle_gen::CandleError::Canceled),
            "expected the typed Canceled, got {error:?}"
        );
        assert!(matches!(
            candle_gen::gen_core::Error::from(error),
            candle_gen::gen_core::Error::Canceled
        ));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::edit_forward_honors_the_cancel_flag_per_block");
    }

    #[test]
    fn imported_control_quantizes_trunk_and_text_fusion_but_keeps_global_leaves_dense() {
        use candle_gen::gen_core::Quant;
        let tmp = tempfile::tempdir().unwrap();
        let (_, path, mut cfg) = crate::testfix::tiny_native_transformer_fixture(&tmp);
        // Keep GGUF block boundaries valid in this deliberately tiny transformer.
        cfg.intermediate_size = 32;
        cfg.text_intermediate_size = 32;
        let mut tensors = candle_gen::candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        for prefix in [
            "transformer_blocks.0",
            "text_fusion.layerwise_blocks.0",
            "text_fusion.refiner_blocks.0",
        ] {
            for leaf in ["gate", "up", "down"] {
                let native = crate::loader::convrot_diffusers_to_native(&format!(
                    "{prefix}.ff.{leaf}.weight"
                ))
                .unwrap();
                tensors.insert(
                    format!("model.diffusion_model.{native}"),
                    Tensor::zeros((32, 32), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        for quant in [Quant::Q4, Quant::Q8] {
            let (dit, native_nvfp4) = crate::control_provider::load_control_native_dit(
                &candle_gen::gen_core::PinnedWeightsFile::pin(&path).unwrap(),
                &cfg,
                &[],
                Some(quant),
                &Device::Cpu,
                &candle_gen::gen_core::CheckpointFactsSink::new(),
            )
            .unwrap();
            assert!(!native_nvfp4);
            let block = &dit.blocks().unwrap()[0];
            for (name, projection) in block
                .projections("transformer_blocks.0")
                .into_iter()
                .chain(dit.text_fusion.projections())
            {
                assert!(projection.is_packed(), "{quant:?} {name} stays packed");
            }
            for projection in [
                &dit.img_in,
                &dit.time_embed_l1,
                &dit.time_embed_l2,
                &dit.time_mod_proj,
                &dit.txt_in_l1,
                &dit.txt_in_l2,
                &dit.final_linear,
            ] {
                assert!(
                    projection.is_dense(),
                    "global leaves follow generation's dense floor"
                );
            }
        }
    }

    #[test]
    fn imported_control_refuses_requantizing_native_nvfp4() {
        let tmp = tempfile::tempdir().unwrap();
        let (path, cfg) = crate::testfix::tiny_native_nvfp4_fixture(&tmp);
        for quant in [
            candle_gen::gen_core::Quant::Q4,
            candle_gen::gen_core::Quant::Q8,
        ] {
            let error = crate::control_provider::load_control_native_dit(
                &candle_gen::gen_core::PinnedWeightsFile::pin(&path).unwrap(),
                &cfg,
                &[],
                Some(quant),
                &Device::Cpu,
                &candle_gen::gen_core::CheckpointFactsSink::new(),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(error.contains("cannot be requantized"), "{error}");
        }
    }

    #[test]
    fn native_nvfp4_control_constructor_consumes_packed_rows_across_the_transformer() {
        let tmp = tempfile::tempdir().unwrap();
        let (path, cfg) = crate::testfix::tiny_native_nvfp4_fixture(&tmp);
        let weights = crate::loader::Weights::from_native_file_forcing_packed_nvfp4(
            &path,
            &Device::Cpu,
            DType::F32,
            crate::native_mapping::DeclaredLogicalShapes::FromConfig(&cfg),
        )
        .unwrap();
        let dit = Krea2Transformer::load_inference(&weights, &cfg).unwrap();
        let report = dit.nvfp4_report();
        assert_eq!(
            report.n_quantized, 3,
            "attention, FFN, and text-fusion rows use the planned loader"
        );
        assert_eq!(
            report.dequant_bf16, 3,
            "CPU construction retains the honest hardware fallback"
        );
        assert_eq!(report.fp4_lit, 0);
        let error = Krea2Transformer::load_dense(&weights, &cfg)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("packed-native"),
            "training must not silently consume native inference rows: {error}"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn frozen_caption_lifecycle_and_live_input_guard() {
        use crate::adapters::AdditiveDit;
        let tmp = tempfile::tempdir().unwrap();
        let (mut dit, cfg, _) = crate::testfix::tiny_dit(&tmp);
        let (latent, cap, _) = crate::testfix::tiny_batch(&cfg);
        let context = cap.unsqueeze(0).unwrap();
        let t = Tensor::from_vec(vec![0.5_f32], 1, &Device::Cpu).unwrap();
        let prepared = dit.prepare_caption(&context).unwrap().unwrap();
        assert_eq!(dit.caption_projection_calls.load(Ordering::Relaxed), 1);
        for _ in 0..2 {
            let (got, _) = dit
                .forward_pre_main_caption(&latent, &t, &prepared)
                .unwrap();
            let (reference, _) = dit.forward_pre_main(&latent, &t, &context).unwrap();
            let delta = (&got - &reference)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap();
            assert_eq!(delta, 0.0);
        }
        assert_eq!(
            dit.caption_projection_calls.load(Ordering::Relaxed),
            3,
            "prepared calls never reproject"
        );
        let changed = (&context + 0.1).unwrap();
        let changed = dit.prepare_caption(&changed).unwrap().unwrap();
        assert!(
            (&changed.context - &prepared.context)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap()
                > 0.0
        );

        // Geometry lives in the existing bucket-keyed RopeCache, independently of text.
        let channels = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let other_bucket = Tensor::zeros((1, channels, 6, 4), DType::F32, &Device::Cpu).unwrap();
        let (_, geometry) = dit
            .forward_pre_main_caption(&other_bucket, &t, &prepared)
            .unwrap();
        assert_eq!(
            (geometry.ht, geometry.wt),
            (6 / cfg.patch_size, 4 / cfg.patch_size)
        );
        let live = candle_gen::candle_core::Var::from_tensor(&context).unwrap();
        assert!(
            dit.prepare_caption(live.as_tensor()).unwrap().is_none(),
            "tracked text cannot be detached"
        );
        let derived = (live.as_tensor() * 2.0).unwrap();
        assert!(dit.prepare_caption(&derived).unwrap().is_none());

        let tmp2 = tempfile::tempdir().unwrap();
        let (other, _, _) = crate::testfix::tiny_dit(&tmp2);
        assert!(other
            .forward_pre_main_caption(&latent, &t, &prepared)
            .is_err());
        let mut wrong_dtype = prepared.clone();
        wrong_dtype.context = wrong_dtype.context.to_dtype(DType::BF16).unwrap();
        assert!(dit
            .forward_pre_main_caption(&latent, &t, &wrong_dtype)
            .is_err());

        // An additive install/fold visit can change text weights or target ownership.
        // Reject all previous state and keep future text execution live conservatively.
        let mut factors = None;
        dit.visit_additive(&mut |path, projection| {
            if path == "txt_in.linear_2" {
                let (out, input) = projection.out_in();
                let a = candle_gen::candle_core::Var::from_tensor(&Tensor::randn(
                    0_f32,
                    0.1_f32,
                    (input, 2),
                    &Device::Cpu,
                )?)?;
                let b = candle_gen::candle_core::Var::from_tensor(&Tensor::randn(
                    0_f32,
                    0.1_f32,
                    (2, out),
                    &Device::Cpu,
                )?)?;
                projection.add_lora(a.as_tensor().clone(), b.as_tensor().clone(), 1.0)?;
                factors = Some((a, b));
            }
            Ok(())
        })
        .unwrap();
        assert!(dit
            .forward_pre_main_caption(&latent, &t, &prepared)
            .is_err());
        assert!(dit.prepare_caption(&context).unwrap().is_none());
        let (a, b) = factors.expect("actual text target installed");
        let before = dit.project_caption(&context).unwrap();
        let grads = before.sum_all().unwrap().backward().unwrap();
        for factor in [&a, &b] {
            assert!(
                grads
                    .get(factor.as_tensor())
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_vec0::<f32>()
                    .unwrap()
                    > 0.0
            );
        }
        // Optimizer mutation bypasses model visitation; admission remains disabled.
        b.set(&(b.as_tensor() + 0.1).unwrap()).unwrap();
        assert!(dit.prepare_caption(&context).unwrap().is_none());
        let after = dit.project_caption(&context).unwrap();
        assert!(
            (&before - &after)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap()
                > 0.0
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::frozen_caption_lifecycle_and_live_input_guard");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn prepared_control_accepts_a_normalizable_sampler_dtype_and_binds_model_dtype() {
        let tmp = tempfile::tempdir().unwrap();
        let (dit, cfg, _) = crate::testfix::tiny_dit(&tmp);
        let latent_ch = cfg.in_channels / (cfg.patch_size * cfg.patch_size);
        let latent = crate::testfix::rnd(&[1, latent_ch, 4, 4])
            .to_dtype(DType::BF16)
            .unwrap();
        let control = crate::testfix::rnd(&[1, latent_ch, 4, 4])
            .to_dtype(DType::BF16)
            .unwrap();
        let context = crate::testfix::rnd(&[1, 3, cfg.num_text_layers, cfg.text_hidden_dim]);
        let timestep = Tensor::from_vec(vec![0.5_f32], 1, &Device::Cpu).unwrap();

        let (expected, _) = dit
            .forward_pre_main(&latent, &timestep, &context)
            .expect("the base control seam normalizes the sampler dtype");
        let prepared = dit
            .prepare_control_conditioning(&context, &control)
            .unwrap();
        let (got, _) = dit
            .forward_pre_main_prepared(&latent, &timestep, &prepared)
            .expect("prepared control accepts the same normalizable sampler dtype");
        let max = (&got - &expected)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec0::<f32>()
            .unwrap();
        assert_eq!(max, 0.0, "mixed-dtype prepared control parity");

        let mut wrong_model = dit
            .prepare_control_conditioning(&context, &control)
            .unwrap();
        wrong_model.dtype = DType::BF16;
        let error = match dit.forward_pre_main_prepared(&latent, &timestep, &wrong_model) {
            Ok(_) => panic!("prepared control dtype must stay bound to the model"),
            Err(error) => error,
        };
        assert!(
            matches!(error, candle_gen::CandleError::Msg(ref message) if message.contains("prepared conditioning request identity")),
            "expected control model-identity rejection, got {error:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::prepared_control_accepts_a_normalizable_sampler_dtype_and_binds_model_dtype");
    }

    /// sc-18477: the dense/training and inference constructors expose the identical canonical
    /// adapter surface, including native Krea's `tproj.1` target after it normalizes to
    /// `time_mod_proj`.
    #[test]
    fn control_adapter_surface_matches_base_and_installs_native_time_mod_projection() {
        use crate::adapters::{install_additive, AdditiveDit};
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};

        let dev = Device::Cpu;
        let tmp = tempfile::tempdir().unwrap();
        let (mut control, cfg, weights_path) = crate::testfix::tiny_dit(&tmp);
        let weights = Weights::from_file(&weights_path, &dev, DType::F32).unwrap();
        let mut base = Krea2Transformer::load(&weights, &cfg).unwrap();

        let surface = |dit: &mut dyn AdditiveDit| {
            let mut paths = Vec::new();
            dit.visit_additive(&mut |path, _| {
                paths.push(path.to_string());
                Ok(())
            })
            .unwrap();
            paths.sort();
            paths
        };
        let base_surface = surface(&mut base);
        let control_surface = surface(&mut control);
        assert_eq!(
            control_surface, base_surface,
            "strict-control and base DiTs must expose identical adapter targets"
        );
        assert_eq!(
            control_surface
                .iter()
                .filter(|path| path.as_str() == "time_mod_proj")
                .count(),
            1,
            "canonical time_mod_proj must be visited exactly once"
        );

        let adapter_path = tmp.path().join("native-time-mod-and-img-in.safetensors");
        let adapter = std::collections::HashMap::from([
            (
                "first.lora_A.weight".to_string(),
                Tensor::ones((1, cfg.in_channels), DType::F32, &dev).unwrap(),
            ),
            (
                "first.lora_B.weight".to_string(),
                Tensor::ones((cfg.hidden_size, 1), DType::F32, &dev).unwrap(),
            ),
            (
                "tproj.1.lora_A.weight".to_string(),
                Tensor::ones((1, cfg.hidden_size), DType::F32, &dev).unwrap(),
            ),
            (
                "tproj.1.lora_B.weight".to_string(),
                Tensor::ones((cfg.time_mod_dim(), 1), DType::F32, &dev).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&adapter, &adapter_path).unwrap();
        let specs = [AdapterSpec::new(adapter_path, 1.0, AdapterKind::Lora)];

        let base_report = install_additive(&mut base, &specs, 0).unwrap();
        let control_report = install_additive(&mut control, &specs, 0).unwrap();
        for (lane, report) in [("base", base_report), ("strict-control", control_report)] {
            assert_eq!(report.applied, 2, "{lane} must install both native targets");
            assert!(
                report.skipped_targets.is_empty(),
                "{lane} silently dropped targets: {:?}",
                report.skipped_targets
            );
            assert_eq!(report.skipped_keys, 0, "{lane} rejected adapter keys");
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn convrot_time_mod_projection_is_exposed_to_additive_adapter_walk() {
        use crate::adapters::AdditiveProj;

        let dev = Device::new_cuda(0).unwrap();
        let canonical = Tensor::ones((16, 64), DType::F32, &dev).unwrap();
        let rotation = candle_gen::quant::regular_hadamard(64, &dev).unwrap();
        let rotated = candle_gen::quant::convrot_rotate(&canonical, &rotation).unwrap();
        let parts = candle_gen::quant::quantize_weight_int8_per_channel(&rotated).unwrap();
        let mut projection = QLinear::convrot_int8(parts.q, parts.scale, 64, None, &dev).unwrap();
        let x = Tensor::ones((1, 64), DType::F32, &dev).unwrap();
        let bare = projection.forward(&x).unwrap();
        let mut visited = 0usize;
        if let Some(host) = projection.as_additive_mut() {
            host.add_lora(
                Tensor::ones((64, 1), DType::F32, &dev).unwrap(),
                Tensor::ones((1, 16), DType::F32, &dev).unwrap(),
                0.5,
            )
            .unwrap();
            visited += 1;
        }
        let adapted = projection.forward(&x).unwrap();
        let shift = (adapted - bare)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            visited, 1,
            "strict-control ConvRot host must be visited once"
        );
        assert!(shift > 1e-4, "visited ConvRot host must apply its residual");
        assert!(
            projection.is_convrot_int8(),
            "adapter must preserve the int8 base"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::convrot_time_mod_projection_is_exposed_to_additive_adapter_walk");
    }

    #[test]
    fn control_rope_cache_builds_once_and_matches_fresh_tables() -> Result<()> {
        use std::cell::Cell;

        let dev = Device::Cpu;
        let key = (3usize, 2usize, 2usize);
        let axes = [4usize, 6usize, 6usize];
        let cache: RopeCache<(usize, usize, usize), (Tensor, Tensor)> =
            RopeCache::new(ROPE_CACHE_CAP);
        let builds = Cell::new(0usize);
        let build = || {
            builds.set(builds.get() + 1);
            Ok::<_, candle_gen::candle_core::Error>(
                RopeTables::build_t2i(key.0, key.1, key.2, axes, 1000.0, &dev)?.joint(),
            )
        };

        let first = cache.get_or_build(key, build)?;
        let second = cache.get_or_build(key, build)?;
        let fresh = RopeTables::build_t2i(key.0, key.1, key.2, axes, 1000.0, &dev)?.joint();

        assert_eq!(builds.get(), 1, "fixed denoise geometry must build once");
        assert_eq!(
            first.0.flatten_all()?.to_vec1::<f32>()?,
            fresh.0.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            first.1.flatten_all()?.to_vec1::<f32>()?,
            fresh.1.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            second.0.flatten_all()?.to_vec1::<f32>()?,
            first.0.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }

    /// Permanent M4 proof test for the unified `Krea2Transformer` training graph:
    /// (a) verifies exact trainable parameter names/shapes/order, streamed refusal on `AdaptLoraHost`,
    ///     and unchanged frozen base weights after 2 AdamW steps,
    /// (b) verifies dense vs gradient-checkpointed 2-step gradient and parameter update parity,
    /// (c) verifies checkpoint save/resume after step 1 matches uninterrupted step-2 execution.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn m4_unified_graph_two_step_update_and_resume_parity() {
        use candle_gen::gen_core::train::TrainingConfig;
        use candle_gen::op_mode::{with_op_mode, OpMode};
        use candle_gen::train::checkpoint::{load_resume, save_resume};
        use candle_gen::train::flow_match::{build_batch, weighted_velocity_loss};
        use candle_gen::train::gradient_checkpoint::checkpointed_backward;
        use candle_gen::train::lora::build_adapt_lora_targets;
        use candle_gen::train::optim::{clip_grad_norm, TrainOptimizer};
        use rand::{rngs::StdRng, SeedableRng};

        let dev = Device::Cpu;
        let tmp = tempfile::tempdir().unwrap();
        let mut rng = StdRng::seed_from_u64(698_901);
        let (mut dense_dit, cfg, weights_path) = crate::testfix::tiny_dit_layers(&tmp, 2);
        let weights = Weights::from_file(&weights_path, &dev, DType::F32).unwrap();
        let mut ckpt_dit = Krea2Transformer::load_dense(&weights, &cfg).unwrap();

        // Streamed trunks must be refused with a typed error by `AdaptLoraHost`.
        let mut streamed = Krea2Transformer::load_block_streamed(Arc::new(weights), &cfg).unwrap();
        let suffixes: Vec<String> = KREA_ATTN_TARGETS.iter().map(|s| s.to_string()).collect();
        assert!(
            build_adapt_lora_targets(&mut streamed, &suffixes, 4, 8.0, 17, &dev).is_err(),
            "streamed trunk must refuse trainable LoRA install"
        );
        assert!(streamed.blocks().is_err());

        let snapshot_bases = |dit: &Krea2Transformer| -> Vec<(String, Vec<f32>)> {
            let mut out = Vec::new();
            for (name, proj) in dit.planned_projections() {
                if let QLinear::Adapt(a) = proj {
                    if let Some(lin) = a.dense_base() {
                        out.push((
                            name,
                            lin.weight()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap(),
                        ));
                    }
                }
            }
            out
        };
        let base_before = snapshot_bases(&dense_dit);
        assert!(!base_before.is_empty());

        let dense_set =
            build_adapt_lora_targets(&mut dense_dit, &suffixes, 4, 8.0, 17, &dev).unwrap();
        let ckpt_set =
            build_adapt_lora_targets(&mut ckpt_dit, &suffixes, 4, 8.0, 17, &dev).unwrap();

        let expected_names: Vec<String> = (0..cfg.num_layers)
            .flat_map(|i| {
                KREA_ATTN_TARGETS.iter().flat_map(move |leaf| {
                    [
                        format!("transformer_blocks.{i}.attn.{leaf}.lora_A.weight"),
                        format!("transformer_blocks.{i}.attn.{leaf}.lora_B.weight"),
                    ]
                })
            })
            .collect();
        let got_names: Vec<String> = dense_set.named_vars().into_iter().map(|(n, _)| n).collect();
        assert_eq!(got_names, expected_names, "trainable PEFT names and order");

        let max_abs = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_vec0::<f32>()
                .unwrap()
        };

        let (x0, cap, noise1) = crate::testfix::tiny_batch_seeded(&cfg, &mut rng);
        let (_, _, noise2) = crate::testfix::tiny_batch_seeded(&cfg, &mut rng);
        let ctx = cap.unsqueeze(0).unwrap();

        dense_dit.prepare_training_projections().unwrap();
        ckpt_dit.prepare_training_projections().unwrap();

        let run_step = |dit: &Krea2Transformer,
                        vars: &[candle_gen::candle_core::Var],
                        noise: &Tensor,
                        sigma: f32,
                        use_ckpt: bool|
         -> (f32, candle_gen::candle_core::backprop::GradStore) {
            with_op_mode(OpMode::Composable, || {
                let (xt, target) = build_batch(&x0, noise, sigma as f64).unwrap();
                let t = Tensor::from_vec(vec![sigma], (1,), &dev).unwrap();
                let (c, mctx) = dit.forward_pre_main(&xt, &t, &ctx).unwrap();
                if use_ckpt {
                    let mut segs = dit.main_layer_segments(&mctx).unwrap();
                    let target_owned = target.clone();
                    let mctx_ref = &mctx;
                    segs.push(Box::new(move |st: &[Tensor]| {
                        let v = dit.velocity_out(&st[0], mctx_ref)?;
                        let loss = weighted_velocity_loss(&v, &target_owned, None, false)
                            .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                        Ok(vec![loss])
                    }));
                    let cd = c.detach();
                    checkpointed_backward(&segs, std::slice::from_ref(&cd), vars).unwrap()
                } else {
                    let v = dit.forward_main(c, &mctx).unwrap();
                    let loss = weighted_velocity_loss(&v, &target, None, false).unwrap();
                    let lv = loss.to_scalar::<f32>().unwrap();
                    let g = loss.backward().unwrap();
                    (lv, g)
                }
            })
        };

        let mut opt_dense =
            TrainOptimizer::from_config("adamw", dense_set.vars.clone(), 1e-2, 0.01).unwrap();
        let mut opt_ckpt =
            TrainOptimizer::from_config("adamw", ckpt_set.vars.clone(), 1e-2, 0.01).unwrap();

        let train_cfg = TrainingConfig {
            rank: 4,
            alpha: 8.0,
            learning_rate: 1e-2,
            weight_decay: 0.01,
            optimizer: "adamw".into(),
            ..TrainingConfig::default()
        };
        let resume_dir = tmp.path().join("resume");
        let fp = "m4-krea-unified-fp";
        let mut resume_path = None;

        let initial_params: Vec<Tensor> = dense_set
            .vars
            .iter()
            .map(|v| v.as_tensor().copy().unwrap())
            .collect();

        for (step_idx, (sigma, noise)) in [(0.4_f32, &noise1), (0.7_f32, &noise2)]
            .into_iter()
            .enumerate()
        {
            let (l_dense, mut g_dense) = run_step(&dense_dit, &dense_set.vars, noise, sigma, false);
            let (l_ckpt, mut g_ckpt) = run_step(&ckpt_dit, &ckpt_set.vars, noise, sigma, true);
            assert!(
                (l_dense - l_ckpt).abs() < 1e-5,
                "step {step_idx} dense vs ckpt loss: {l_dense} vs {l_ckpt}"
            );
            for (dv, cv) in dense_set.vars.iter().zip(ckpt_set.vars.iter()) {
                let diff = max_abs(
                    g_dense.get(dv.as_tensor()).unwrap(),
                    g_ckpt.get(cv.as_tensor()).unwrap(),
                );
                assert!(
                    diff < 1e-5,
                    "step {step_idx} dense vs ckpt grad diff {diff}"
                );
            }
            clip_grad_norm(&mut g_dense, &dense_set.vars, 1.0).unwrap();
            clip_grad_norm(&mut g_ckpt, &ckpt_set.vars, 1.0).unwrap();
            opt_dense.step(&g_dense).unwrap();
            opt_ckpt.step(&g_ckpt).unwrap();

            for (dv, cv) in dense_set.vars.iter().zip(ckpt_set.vars.iter()) {
                let diff = max_abs(dv.as_tensor(), cv.as_tensor());
                assert!(
                    diff < 1e-5,
                    "step {step_idx} dense vs ckpt param diff {diff}"
                );
            }

            if step_idx == 0 {
                resume_path = Some(
                    save_resume(
                        &resume_dir,
                        "step1",
                        1,
                        1,
                        &opt_dense,
                        &dense_set,
                        &train_cfg,
                        fp,
                    )
                    .unwrap(),
                );
            }
        }

        // Verify trainable parameters actually updated.
        let max_update_delta = dense_set
            .vars
            .iter()
            .zip(initial_params.iter())
            .map(|(cur, init)| max_abs(cur.as_tensor(), init))
            .fold(0f32, f32::max);
        assert!(
            max_update_delta > 1e-4,
            "trainable params must move after 2 AdamW steps: {max_update_delta}"
        );

        // Verify frozen base weights are untouched.
        let base_after = snapshot_bases(&dense_dit);
        assert_eq!(base_before.len(), base_after.len());
        for ((n0, w0), (n1, w1)) in base_before.iter().zip(base_after.iter()) {
            assert_eq!(n0, n1);
            assert_eq!(w0, w1, "frozen base weight `{n0}` must remain unchanged");
        }

        // Checkpoint save/resume after step 1 -> step 2 matches uninterrupted 2-step execution.
        let fresh_weights = Weights::from_file(&weights_path, &dev, DType::F32).unwrap();
        let mut resumed_dit = Krea2Transformer::load_dense(&fresh_weights, &cfg).unwrap();
        let resumed_set =
            build_adapt_lora_targets(&mut resumed_dit, &suffixes, 4, 8.0, 99, &dev).unwrap();
        let mut resumed_opt =
            TrainOptimizer::from_config("adamw", resumed_set.vars.clone(), 1e-2, 0.01).unwrap();
        let meta = load_resume(
            resume_path.as_ref().unwrap(),
            &mut resumed_opt,
            &resumed_set,
            &train_cfg,
            fp,
        )
        .unwrap();
        assert_eq!(meta.step, 1);
        resumed_dit.prepare_training_projections().unwrap();
        let (_l_res, mut g_res) = run_step(&resumed_dit, &resumed_set.vars, &noise2, 0.7, false);
        clip_grad_norm(&mut g_res, &resumed_set.vars, 1.0).unwrap();
        resumed_opt.step(&g_res).unwrap();

        for (dv, rv) in dense_set.vars.iter().zip(resumed_set.vars.iter()) {
            let diff = max_abs(dv.as_tensor(), rv.as_tensor());
            assert!(diff < 1e-6, "resume vs uninterrupted param diff {diff}");
        }

        let (xt0, _) = build_batch(&x0, &noise1, 0.4).unwrap();
        let t0 = Tensor::from_vec(vec![0.4_f32], (1,), &dev).unwrap();
        let v_uninterrupted = with_op_mode(OpMode::Composable, || {
            let (c, mctx) = dense_dit.forward_pre_main(&xt0, &t0, &ctx).unwrap();
            dense_dit.forward_main(c, &mctx).unwrap()
        });
        let v_resumed = with_op_mode(OpMode::Composable, || {
            let (c, mctx) = resumed_dit.forward_pre_main(&xt0, &t0, &ctx).unwrap();
            resumed_dit.forward_main(c, &mctx).unwrap()
        });
        let fwd_diff = max_abs(&v_uninterrupted, &v_resumed);
        assert!(
            fwd_diff < 1e-6,
            "resume vs uninterrupted fwd diff {fwd_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::m4_unified_graph_two_step_update_and_resume_parity");
    }

    #[test]
    fn block_stack_layout_declares_krea_single_stream_group() {
        let layout =
            Krea2Transformer::block_stack_layout_for(Krea2Config::turbo().num_layers, true);
        layout.validate().expect("valid Krea 2 layout");
        assert_eq!(layout.architecture_id, "krea_2");
        assert_eq!(layout.groups.len(), 1);
        assert_eq!(layout.groups[0].kind, BlockGroupKind::SingleStream);
        assert_eq!(layout.groups[0].weight_prefix, "transformer_blocks.");
        assert!(layout.groups[0].supports_checkpoint);
        assert!(layout.groups[0].supports_perturbation);
        assert!(layout.is_streamable());
    }

    #[test]
    fn block_stack_krea_window_materialization_runs_once_per_window_with_full_hooks() {
        use candle_gen::block_stack::{
            BlockCheckpointPolicy, BlockHookContext, BlockObservationPolicy, BlockObservationTap,
            BlockPerturbationAction, BlockStackHooks, ExtraKvPayload,
        };
        use candle_gen::gen_core::CancelFlag;

        struct KreaContractHooks {
            events: Vec<String>,
            recomputes: usize,
        }

        impl BlockStackHooks<usize> for KreaContractHooks {
            type ExtraKv = usize;

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn on_window_open(
                &mut self,
                _group_index: usize,
                range: std::ops::Range<usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events
                    .push(format!("open:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: std::ops::Range<usize>) {
                self.events
                    .push(format!("evict:{}..{}", range.start, range.end));
            }

            fn perturb(
                &mut self,
                _ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                policy_action
            }

            fn extra_kv(
                &mut self,
                _state: &usize,
                ctx: &BlockHookContext<'_>,
            ) -> candle_gen::gen_core::Result<Option<ExtraKvPayload<usize>>> {
                Ok((ctx.local_index == 2).then(|| ExtraKvPayload::new(ctx.global_index, 10)))
            }

            fn checkpoint<F>(
                &mut self,
                state: usize,
                _ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> candle_gen::gen_core::Result<usize>
            where
                F: FnMut(usize) -> candle_gen::gen_core::Result<usize>,
            {
                let _ = run_block(state)?;
                self.recomputes += 1;
                run_block(state)
            }

            fn observe(
                &mut self,
                tap: BlockObservationTap<'_, usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events
                    .push(format!("observe:{}:{}", tap.ctx.local_index, tap.state));
                Ok(())
            }
        }

        let stack = CandleBlockStack::new(Krea2Transformer::block_stack_layout_for(4, true))
            .expect("valid 4-block Krea stack");
        let cfg = BlockStackConfig::windowed(2)
            .with_branch(BranchKind::Pag)
            .with_perturbation(BlockPerturbationPolicy::pag_layers(
                &[1],
                16,
                BranchSet::PAG,
            ))
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![2]))
            .with_observation(BlockObservationPolicy::Layers(vec![0, 3]));
        let mut hooks = KreaContractHooks {
            events: Vec::new(),
            recomputes: 0,
        };
        let mut window_materializations = Vec::new();
        let mut perturbed_seen = Vec::new();
        let (out, diag) = candle_gen::block_stack::run_streamed_windows(
            &stack,
            &Device::Cpu,
            0,
            &cfg,
            &CancelFlag::default(),
            0usize,
            &mut hooks,
            || Ok(()),
            |_view, range| {
                window_materializations.push(range.clone());
                Ok(range.map(|i| i + 1).collect())
            },
            |block, state, kv, ctx| {
                if ctx.perturbation.is_active() {
                    perturbed_seen.push(ctx.local_index);
                }
                Ok(state + *block + kv.map_or(0, |p| p.payload))
            },
        )
        .unwrap();

        // SC-15792 contract: window = 2 over 4 blocks materializes/validates 2 times, not 4.
        assert_eq!(window_materializations, vec![0..2, 2..4]);
        assert_eq!(out, 20); // (1 + 2 + 3 + 4) + 10 extra_kv
        assert_eq!(hooks.recomputes, 1);
        assert_eq!(perturbed_seen, vec![1]);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.blocks_materialized, 4);
        assert_eq!(diag.blocks_executed, 4);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 1);
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert!(hooks.events.contains(&"open:0..2".to_string()));
        assert!(hooks.events.contains(&"evict:0..2".to_string()));
        assert!(hooks.events.contains(&"open:2..4".to_string()));
        assert!(hooks.events.contains(&"evict:2..4".to_string()));
        assert!(hooks.events.contains(&"observe:0:1".to_string()));
        assert!(hooks.events.contains(&"observe:3:20".to_string()));
    }

    #[test]
    fn block_stack_krea_candle_perturbation_extracts_pag_prefix_for_resident_and_streamed_hooks() {
        use candle_gen::block_stack::{BlockHookContext, BlockPerturbationAction, BlockStackHooks};
        use candle_gen::gen_core::CancelFlag;

        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::None),
            None
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::pag_prefix(42)),
            Some(42)
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::stg_bypass()),
            Some(0)
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::SkipSelfAttention),
            None
        );
        assert_eq!(
            krea_perturb_after_prefix(BlockPerturbationAction::SkipBlock),
            None
        );

        struct DynamicPagHook;

        impl BlockStackHooks<usize> for DynamicPagHook {
            type ExtraKv = ();

            fn perturb(
                &mut self,
                ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                if ctx.local_index == 2 {
                    BlockPerturbationAction::pag_prefix(37)
                } else {
                    policy_action
                }
            }
        }

        let stack = CandleBlockStack::new(Krea2Transformer::block_stack_layout_for(4, true))
            .expect("valid 4-block Krea stack");
        let cfg = BlockStackConfig::resident_default()
            .with_branch(BranchKind::Pag)
            .with_perturbation(BlockPerturbationPolicy::pag_layers(
                &[1],
                19,
                BranchSet::PAG,
            ));

        let blocks = [0usize, 1, 2, 3];
        let mut resident_prefixes = Vec::new();
        let (_, resident_diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &CancelFlag::default(),
                0usize,
                &mut DynamicPagHook,
                |_blk, state, _kv, ctx| {
                    resident_prefixes.push(krea_perturb_after_prefix(ctx.perturbation));
                    Ok(state + 1)
                },
            )
            .unwrap();
        assert_eq!(resident_prefixes, vec![None, Some(19), Some(37), None]);
        assert_eq!(resident_diag.perturbations_applied, 2);

        let streamed_cfg = cfg.with_window(Some(2));
        let mut streamed_prefixes = Vec::new();
        let (_, streamed_diag) = candle_gen::block_stack::run_streamed_windows(
            &stack,
            &Device::Cpu,
            0,
            &streamed_cfg,
            &CancelFlag::default(),
            0usize,
            &mut DynamicPagHook,
            || Ok(()),
            |_view, range| Ok(range.collect()),
            |_blk, state, _kv, ctx| {
                streamed_prefixes.push(krea_perturb_after_prefix(ctx.perturbation));
                Ok(state + 1)
            },
        )
        .unwrap();
        assert_eq!(streamed_prefixes, vec![None, Some(19), Some(37), None]);
        assert_eq!(streamed_diag.perturbations_applied, 2);
    }
}
