//! The Qwen-Image 2.1 single-stream DiT — a faithful port of diffusers'
//! `QwenImage21Transformer2DModel` (`transformer_qwenimage21.py` @
//! [`crate::UPSTREAM_DIFFUSERS_REVISION`]): the prefill path (`QwenImage21AttnProcessor`) and the
//! prefix-KV-cached decode path (`QwenImage21KVCache`, sc-25904). The candle twin of
//! `mlx-gen-qwen-image-2-1`'s `src/transformer.rs`.
//!
//! Text and image latents share **one joint sequence** ([`JointLayout`]): the projected text tokens
//! in order, condition-image blocks substituted at the vision slots the encoder reserved for them
//! (a later story), and the target image's tokens appended. Two behaviours distinguish 2.1:
//!
//! * **Block-causal attention** — `(q ≥ kv) or same_image_block`: the joint sequence is causal,
//!   every image block is internally bidirectional, and the target block (last) therefore sees
//!   everything. Realised exactly as upstream's SDPA processor does: one attention call per prefix
//!   segment (text segments with a causal mask over keys `[0, end)`, image segments unmasked) plus
//!   one unmasked call for the target over all keys.
//! * **`causal_condition`** — the shared modulation is computed for two timestep rows, the sampled
//!   `t` and `t = 0`; text/condition tokens read the `t = 0` row, target tokens their own.
//!
//! Together those two make every block's **prefix** hidden states — and so its prefix keys and
//! values — independent of the denoise step: a prefix token never attends to the target and never
//! reads the sampled timestep. [`PrefixKvCache`] is upstream's `QwenImage21KVCache`: the first model
//! evaluation runs the full joint sequence and keeps each block's prefix K/V
//! ([`QwenImage21Transformer::forward_joint_extract`]); every later one feeds the blocks the target
//! tokens only and attends over `[cached prefix, target]`
//! ([`QwenImage21Transformer::forward_joint_cached`]).
//!
//! Numerics: the model computes in the `VarBuilder`'s dtype (f32 on the CPU parity lane, bf16 on a
//! GPU backend — [`crate::loader::compute_dtype`]); the zero-centred text norm, the affine-free
//! LayerNorms, the q/k RMSNorm, the RoPE rotation and the timestep sinusoids are computed in f32
//! and rounded back, as upstream does. The 3-axis RoPE (`axes_dims_rope = [16, 56, 56]`,
//! `θ = 10000`) rotates **adjacent** channel pairs (`view_as_complex`, `use_real=False`) — the
//! shared [`candle_gen::rope::apply_interleaved_rope`] — unlike the text tower's half-split RoPE,
//! and its table is built host-side in f32 because the centred image grid's positions are negative.
//!
//! Weight keys are the diffusers ones and every Linear is **bias-less** in this checkpoint:
//! `img_in`, `txt_in.{text_norm.weight, in_layer, out_layer}`,
//! `time_text_embed.timestep_embedder.linear_{1,2}`, `modulation.1`,
//! `transformer_blocks.{i}.attn.{to_q, to_k, to_v, to_out.0, norm_q.weight, norm_k.weight}`,
//! `transformer_blocks.{i}.img_mlp.{gate_layer, proj, out}`, `norm_out.linear`, `proj_out`. Each
//! Linear loads through [`AdaptLinear::linear_detect_gs`], so an already-MLX-packed snapshot binds
//! its `.scales`/`.biases` siblings without materialising a dense weight; with no packed sidecar the
//! dense path is a plain `candle_nn::Linear`.

use candle_core::{DType, Device, IndexOp, Tensor, TensorId, D};
use candle_gen::attention::{AttentionBudget, AttentionPlan};
use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationPolicy, BlockStackConfig, BlockStackLayout,
    BranchKind, BranchSet, CandleBlockStack, NoopBlockHooks,
};
use candle_gen::candle_nn::ops::{rms_norm, softmax, softmax_last_dim};
use candle_gen::candle_nn::rotary_emb::rope_i_slow;
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::CancelFlag;
use candle_gen::quant::AdaptLinear;
use candle_gen::train::block_swap::{tensor_bytes, HostBlockWindow, SwappableBlock};
use candle_gen::train::{norm::rms_normalize_f32, profile, projection::FrozenProjectionPack};
use candle_gen::{CandleError as Error, Result};

use crate::config::TransformerConfig;

/// Rotary base of the joint-sequence RoPE (`QwenImage21Rope(theta=10000)`).
const ROPE_THETA: f32 = 10_000.0;
/// Sinusoidal timestep projection width (`QwenImage21TemporalTimesteps(timestep_dim=256)`).
const TIMESTEP_DIM: usize = 256;
/// `max_period` of the timestep sinusoid (`get_timestep_embedding`).
const TIMESTEP_MAX_PERIOD: f64 = 10_000.0;
/// `time_factor`: the transformer receives `sigma` and scales it by 1000 inside.
const TIME_FACTOR: f32 = 1000.0;
/// Group size of a pre-quantized (MLX-packed) DiT — the codebase-wide default (64).
const GROUP_SIZE: usize = 64;

/// The MLX group size a packed Linear of this input width would have been written at — mirrors the
/// MLX twin's `quantize`: 64 where the width allows, 32 otherwise (the released DiT's widths — 64 /
/// 4096 / 12288 — all take 64; only the miniature parity snapshot has a narrower one, and it is
/// never packed).
fn group_for(in_dim: usize) -> usize {
    if in_dim.is_multiple_of(GROUP_SIZE) {
        GROUP_SIZE
    } else {
        32
    }
}

/// The per-block adapter targets — every Linear inside `transformer_blocks.{i}` — relative to the
/// block. The candle twin of `mlx_gen_qwen_image_2_1::transformer::BLOCK_ADAPTER_TARGETS` (same
/// spellings, same order), and the trainer's default target surface (sc-24160).
pub const BLOCK_ADAPTER_TARGETS: [&str; 7] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
];

/// The adaptable Linears outside the blocks — the twin of the MLX crate's
/// `GLOBAL_ADAPTER_TARGETS`. Reachable by an explicit trainer `lora_target_modules` list, never by
/// the default.
pub const GLOBAL_ADAPTER_TARGETS: [&str; 8] = [
    "img_in",
    "txt_in.in_layer",
    "txt_in.out_layer",
    "time_text_embed.timestep_embedder.linear_1",
    "time_text_embed.timestep_embedder.linear_2",
    "modulation.1",
    "norm_out.linear",
    "proj_out",
];

/// How the attention core's normalisation, rotation and softmax are realised.
///
/// Unified onto the shared Layer Kit II [`candle_gen::op_mode::OpMode`] (`SW-6988`):
///
/// * [`Ops::Fused`] — the fused kernels (`rms_norm`, the shared interleaved RoPE,
///   `softmax_last_dim`): the render path, byte-for-byte what it has always been on CPU (the RoPE is
///   within one product rounding of the former `rope_i` on CUDA, SW-6129).
/// * [`Ops::Composable`] — their composable equivalents (shared f32 RMS, `rope_i_slow`, an
///   f32-upcast `softmax`): the **training** path (sc-24160). The fused kernels are `CustomOp`s with
///   no backward, so a loss built through them cannot reach the adapter factors. The softmax is
///   taken in f32 whatever the compute dtype, so a bf16 CUDA run does not exponentiate in bf16.
pub use candle_gen::op_mode::OpMode as Ops;

/// Composable softmax over the last axis, computed in f32 and cast back.
fn softmax_f32(x: &Tensor) -> candle_core::Result<Tensor> {
    softmax(&x.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(x.dtype())
}

/// A bias-less, packed-detecting `[out, in]` projection at `base` (relative to `vb`). `base` is the
/// full dotted key so a `to_out.0`-style nesting keeps its `.scales`/`.biases` siblings.
fn lin(in_dim: usize, out_dim: usize, vb: &VarBuilder, base: &str) -> Result<AdaptLinear> {
    Ok(AdaptLinear::linear_detect_gs(
        in_dim,
        out_dim,
        vb,
        base,
        false,
        group_for(in_dim),
    )?)
}

/// One run of the joint sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    /// `len` prompt tokens (strictly causal among themselves).
    Text { len: usize },
    /// One image block of `height × width` latent tokens (row-major), internally bidirectional.
    /// The **last** image segment of a layout is the target being denoised; any earlier one is a
    /// condition image (edit path).
    Image { height: usize, width: usize },
}

/// The joint text/image token layout the transformer attends over. Built by the pipeline; for
/// text-to-image it is `[Text { len }, Image { target }]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointLayout {
    pub segments: Vec<Segment>,
}

impl JointLayout {
    /// The text-to-image layout: the prompt then the target image.
    pub fn text_to_image(text_len: usize, height: usize, width: usize) -> Self {
        Self {
            segments: vec![
                Segment::Text { len: text_len },
                Segment::Image { height, width },
            ],
        }
    }

    fn validate(&self) -> Result<()> {
        match self.segments.last() {
            Some(Segment::Image { height, width }) if *height > 0 && *width > 0 => Ok(()),
            _ => Err(Error::Msg(
                "qwen_image_2_1: the joint layout must end with the non-empty target image block"
                    .into(),
            )),
        }
    }

    fn segment_len(segment: &Segment) -> usize {
        match segment {
            Segment::Text { len } => *len,
            Segment::Image { height, width } => height * width,
        }
    }

    pub fn total_len(&self) -> usize {
        self.segments.iter().map(Self::segment_len).sum()
    }

    /// Tokens of the target image block.
    pub fn target_tokens(&self) -> usize {
        self.segments.last().map_or(0, Self::segment_len)
    }

    /// Everything before the target block.
    pub fn prefix_len(&self) -> usize {
        self.total_len() - self.target_tokens()
    }

    /// `(start, end, is_text)` runs over the prefix — `_qwenimage21_prefix_segments`.
    pub fn prefix_segments(&self) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        let mut cursor = 0;
        for segment in &self.segments[..self.segments.len().saturating_sub(1)] {
            let len = Self::segment_len(segment);
            if len > 0 {
                out.push((
                    cursor,
                    cursor + len,
                    matches!(segment, Segment::Text { .. }),
                ));
            }
            cursor += len;
        }
        out
    }

    /// `(frame, height, width)` RoPE position per token — `QwenImage21Rope.forward`: text tokens
    /// advance one shared position on all three axes; each image block freezes the frame axis at
    /// the position reached so far and lays its tokens on a zero-centred grid, then advances the
    /// shared position by `max(height, width)`.
    pub fn position_ids(&self) -> Vec<[i32; 3]> {
        let mut ids = Vec::with_capacity(self.total_len());
        let mut position: i32 = 0;
        for segment in &self.segments {
            match *segment {
                Segment::Text { len } => {
                    for _ in 0..len {
                        ids.push([position, position, position]);
                        position += 1;
                    }
                }
                Segment::Image { height, width } => {
                    let (h, w) = (height as i32, width as i32);
                    for y in -(h - h / 2)..(h / 2) {
                        for x in -(w - w / 2)..(w / 2) {
                            ids.push([position, y, x]);
                        }
                    }
                    position += h.max(w);
                }
            }
        }
        ids
    }

    /// `true` at the target image's tokens.
    pub fn target_mask(&self) -> Vec<bool> {
        let total = self.total_len();
        let target = self.target_tokens();
        (0..total).map(|i| i >= total - target).collect()
    }
}

/// Zero-centred RMSNorm (`QwenImage21ZeroCenterRMSNorm`): effective scale `weight + 1`, f32.
fn zero_center_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let normalized = rms_normalize_f32(x, eps)?;
    let scale = (weight.to_dtype(DType::F32)? + 1.0)?;
    Ok(normalized.broadcast_mul(&scale)?.to_dtype(dtype)?)
}

/// Affine-free LayerNorm over the last axis, computed in f32 (`mlx_rs::fast::layer_norm(x, None,
/// None, eps)`).
fn layer_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_gen::norm::layer_norm_no_affine(x, eps)?)
}

/// `x · (1 + scale)` — upstream's `1 + scale` in the modulation's own dtype.
fn scale_residual(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    Ok(x.broadcast_mul(&(scale + 1.0)?.to_dtype(x.dtype())?)?)
}

/// `scale_residual(layer_norm(x, eps), scale)`. With the modulation in `x`'s dtype (the cast after
/// `1 + scale` is then the identity) this is the shared fused scale-only AdaLN over the composable
/// f32 LayerNorm chain (SW-6129, `AdaLnChain::layer`): one launch on CUDA, bit-identical to that
/// chain, which it runs everywhere else (and for the trainer's gradient-tracked operands). A
/// modulation in another dtype rounds `1 + scale` there first, which the kernel does not replay:
/// it keeps the chain.
fn ln_scale_residual(x: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    if scale.dtype() != x.dtype() {
        return scale_residual(&layer_norm(x, eps)?, scale);
    }
    Ok(candle_gen::modulate::adaln_chain_scale_only(
        x,
        &candle_gen::modulate::AdaLnChain::layer(eps),
        scale,
    )?)
}

/// Adjacent-pair complex rotation of `x` `[B, H, S, D]` by `cos`/`sin` `[S, D/2]`, in f32. (The MLX
/// twin rotates `[B, S, H, D]`; the rotation is per token and per head, so the transpose commutes.)
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, ops: Ops) -> Result<Tensor> {
    // `Ops::Fused` is the shared `candle_gen::rope::apply_interleaved_rope` (SW-6129): the fused
    // strided kernel on CUDA (no f32 copy of `x`), elsewhere the shared chain — bit-identical on CPU
    // to the `rope_i` on an f32 contiguous copy this branch used to run, within one product rounding
    // of it on CUDA. The composable training twin keeps `rope_i_slow` (epic E9).
    match ops {
        Ops::Fused => Ok(candle_gen::rope::apply_interleaved_rope(x, cos, sin)?),
        Ops::Composable => {
            let x32 = x.to_dtype(DType::F32)?.contiguous()?;
            Ok(rope_i_slow(&x32, cos, sin)?.to_dtype(x.dtype())?)
        }
    }
}

/// Per-axis RoPE sinusoid table from the integer position ids `[N, 3]` (mlx-gen's
/// `rope_sincos_from_ids`): for each axis `i` with `dim = axes_dim[i]`, `omega[k] =
/// theta^-(2k/dim)` for `k < dim/2`, angles `ids[:, i]·omega`, then `(cos, sin)` **concatenated
/// across the axes** on the last dim → `([N, Σ dim/2], [N, Σ dim/2])`, f32. Computed host-side: the
/// centred image grid's positions are negative, and the MLX twin's table is the same arithmetic.
fn rope_sincos_from_ids(
    ids: &[[i32; 3]],
    axes_dim: &[usize; 3],
    theta: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half: usize = axes_dim.iter().map(|d| d / 2).sum();
    let n = ids.len();
    let mut cos = vec![0f32; n * half];
    let mut sin = vec![0f32; n * half];
    // `omega` is position-independent: build the concatenated `[Σ dim/2]` frequency vector once.
    let mut omega = Vec::with_capacity(half);
    let mut axis_of = Vec::with_capacity(half);
    for (axis, &dim) in axes_dim.iter().enumerate() {
        for k in 0..dim / 2 {
            omega.push(1.0f32 / theta.powf((2 * k) as f32 / dim as f32));
            axis_of.push(axis);
        }
    }
    for (row, id) in ids.iter().enumerate() {
        for (j, (&om, &axis)) in omega.iter().zip(&axis_of).enumerate() {
            let a = id[axis] as f32 * om;
            cos[row * half + j] = a.cos();
            sin[row * half + j] = a.sin();
        }
    }
    Ok((
        Tensor::from_vec(cos, (n, half), device)?,
        Tensor::from_vec(sin, (n, half), device)?,
    ))
}

/// diffusers `get_timestep_embedding(timesteps, dim, flip_sin_to_cos=True,
/// downscale_freq_shift=0, max_period)` in f32 → `[N, dim]` ordered `[cos | sin]` (the flip).
fn timestep_sincos(
    timesteps: &[f32],
    dim: usize,
    max_period: f64,
    device: &Device,
) -> Result<Tensor> {
    let spec =
        candle_gen::timestep::SinusoidSpec::diffusers_cos_first().with_max_period(max_period);
    Ok(
        candle_gen::timestep::sinusoidal_timestep_embedding_with_spec(
            timesteps, dim, &spec, device,
        )?,
    )
}

/// SiLU / swish: `x · sigmoid(x)`.
fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::mlp::silu(x)?)
}

/// GELU with the tanh approximation — candle's `Tensor::gelu` (`gelu_erf` is the exact one).
fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::mlp::gelu_tanh(x)?)
}

/// Block-causal SDPA over `q, k, v: [B, H, S, D]`, returning `[B, H, S, D]`. One call per prefix
/// segment — a text run gets an additive `-inf` mask over keys `[0, end)` whose diagonal is aligned
/// to the **last** key (query row `r` is absolute position `start + r` and may see keys
/// `[0, start + r]`), an image block is unmasked over the same keys — plus one unmasked call for
/// the target rows `[prefix_len, S)` over every key. The per-segment outputs concatenate back into
/// the full sequence.
///
/// `budget` is the F-003 i32-overflow guard's score-element budget, forwarded to every SDPA call.
/// Production passes [`candle_gen::ATTN_SCORES_BUDGET`] and **never** the un-chunked `usize::MAX`
/// sentinel: this family's joint sequence is long enough for the guard to be load-bearing at the
/// shipped sizes, not a formality. At the 1:1 2048² default the target block alone is
/// `2·(2048/32) = 128` latent tokens per side → 16384 image tokens, so the unmasked target call's
/// scores are `1 · 32 heads · 16384 · ~16.6k ≈ 8.7e9` elements — about 4× `i32::MAX`, which
/// candle's CUDA kernels index with. Unguarded that silently corrupts the tail of the scores
/// tensor: a green run, a wrong image.
///
/// The guard chunks the query rows, which is mathematically equivalent (each row's softmax is
/// independent) though not bitwise equal to a single pass. **That equivalence is a property of the
/// call shapes here, not a given** — a per-segment mask that does not narrow consistently along the
/// query axis would silently diverge under chunking — so it is a parameter rather than a constant
/// precisely so `chunked_and_unchunked_attention_agree_at_fixture_scale` can drive both branches on
/// the real fixture geometry. On CUDA at every shipped preset the target call always chunks; on the
/// fixtures it never would, which is why the test forces the budget instead of relying on size.
///
/// `softmax` is the score normaliser every call applies: the fused `softmax_last_dim` on the render
/// path, the composable f32 one on the training path ([`Ops`]).
/// Default Candle attention plan: enforces the F-003 i32-overflow score budget without rung-3
/// tightening.
pub(crate) fn default_attention_plan() -> AttentionPlan<'static> {
    AttentionPlan::budgeted(AttentionBudget::from_score_elements(
        candle_gen::ATTN_SCORES_BUDGET as u64,
        false,
    ))
}

#[allow(clippy::too_many_arguments)]
fn block_causal_attention_pag(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    prefix_segments: &[(usize, usize, bool)],
    prefix_len: usize,
    softmax: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>,
    attention_plan: AttentionPlan<'_>,
    training: bool,
    perturb_target: bool,
) -> Result<Tensor> {
    let (_b, _h, s, _d) = q.dims4()?;
    let attention = |q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>| -> Result<Tensor> {
        if training {
            let budget = usize::try_from(attention_plan.budget.max_score_elements())
                .unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
            // Pinned to the materialized path (SW-6130; the fused kernel has no backward).
            Ok(candle_gen::fused_attention::with_materialized_attention(
                || {
                    candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
                        q, k, v, scale, mask, softmax, budget,
                    )
                },
            )?)
        } else {
            candle_gen::sdpa_planned_bhsd(q, k, v, scale, mask, softmax, attention_plan)
        }
    };
    let device = q.device();
    let dtype = q.dtype();
    let mut outputs: Vec<Tensor> = Vec::with_capacity(prefix_segments.len() + 1);
    for &(start, end, is_text) in prefix_segments {
        let qs = q.narrow(2, start, end - start)?.contiguous()?;
        let ks = k.narrow(2, 0, end)?.contiguous()?;
        let vs = v.narrow(2, 0, end)?.contiguous()?;
        let mask = if is_text {
            let rows = end - start;
            let mut m = vec![0f32; rows * end];
            for (r, row) in m.chunks_mut(end).enumerate() {
                for entry in row.iter_mut().skip(start + r + 1) {
                    *entry = f32::NEG_INFINITY;
                }
            }
            Some(Tensor::from_vec(m, (1, 1, rows, end), device)?.to_dtype(dtype)?)
        } else {
            None
        };
        outputs.push(attention(&qs, &ks, &vs, mask.as_ref())?);
    }
    if perturb_target {
        outputs.push(v.narrow(2, prefix_len, s - prefix_len)?.contiguous()?);
    } else {
        let qt = q.narrow(2, prefix_len, s - prefix_len)?.contiguous()?;
        outputs.push(attention(&qt, &k.contiguous()?, &v.contiguous()?, None)?);
    }
    Ok(Tensor::cat(&outputs, 2)?)
}

struct Attention {
    to_q: AdaptLinear,
    to_k: AdaptLinear,
    to_v: AdaptLinear,
    to_out: AdaptLinear,
    qkv_pack: Option<FrozenProjectionPack>,
    norm_q: Tensor,
    norm_k: Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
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
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            qkv_pack: None,
            norm_q: self.norm_q.to_device(device)?,
            norm_k: self.norm_k.to_device(device)?,
            heads: self.heads,
            head_dim: self.head_dim,
            eps: self.eps,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.qkv_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        self.norm_q = self.norm_q.to_device(&Device::Cpu)?;
        self.norm_k = self.norm_k.to_device(&Device::Cpu)?;
        Ok(())
    }
}

impl Attention {
    fn new(cfg: &TransformerConfig, vb: &VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            to_q: lin(inner, inner, vb, "to_q")?,
            to_k: lin(inner, inner, vb, "to_k")?,
            to_v: lin(inner, inner, vb, "to_v")?,
            to_out: lin(inner, inner, vb, "to_out.0")?,
            qkv_pack: None,
            norm_q: vb.get(cfg.attention_head_dim, "norm_q.weight")?,
            norm_k: vb.get(cfg.attention_head_dim, "norm_k.weight")?,
            heads: cfg.num_attention_heads,
            head_dim: cfg.attention_head_dim,
            eps: cfg.eps,
        })
    }

    /// `_qwenimage21_prepare_qkv` up to the cache bookkeeping: project, split into heads, QK-norm
    /// and rotate. Returns `(q, k, v)` as `[B, heads, S, head_dim]` with `q`/`k` post-norm **and
    /// post-RoPE**, `v` the raw `to_v` projection.
    fn project(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        ops: Ops,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let (h, hd) = (self.heads, self.head_dim);
        let heads = |y: Tensor| -> Result<Tensor> {
            Ok(y.reshape((b, s, h, hd))?.transpose(1, 2)?.contiguous()?)
        };
        let projected = match &self.qkv_pack {
            Some(pack) => {
                profile::cohort_reuse("qwen21_frozen_qkv_pack");
                pack.forward_adapt(x, &[&self.to_q, &self.to_k, &self.to_v])?
            }
            None => vec![
                self.to_q.forward(x)?,
                self.to_k.forward(x)?,
                self.to_v.forward(x)?,
            ],
        };
        let q = heads(projected[0].clone())?;
        let k = heads(projected[1].clone())?;
        let v = heads(projected[2].clone())?;
        let norm = |y: &Tensor, w: &Tensor| -> Result<Tensor> {
            let (y32, w32) = (y.to_dtype(DType::F32)?, w.to_dtype(DType::F32)?);
            let normed = match ops {
                Ops::Fused => rms_norm(&y32, &w32, self.eps)?,
                Ops::Composable => {
                    profile::cohort_reuse("qwen21_shared_rms");
                    rms_normalize_f32(&y32, self.eps as f64)?.broadcast_mul(&w32)?
                }
            };
            Ok(normed.to_dtype(v.dtype())?)
        };
        let q = apply_rope(&norm(&q, &self.norm_q)?, cos, sin, ops)?;
        let k = apply_rope(&norm(&k, &self.norm_k)?, cos, sin, ops)?;
        Ok((q, k, v))
    }

    /// The attention core both paths share: `q` `[B, heads, Sq, head_dim]` over `k`/`v`
    /// `[B, heads, Sk, head_dim]` through [`block_causal_attention_pag`], then the head merge and
    /// `to_out`. This is the crate's **only** route to an SDPA call and the only place the scores
    /// budget is supplied, so the cached decode cannot leave the budgeted path the prefill is on.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        ops: Ops,
        attention_plan: AttentionPlan<'_>,
        perturb_target: bool,
    ) -> Result<Tensor> {
        let (b, _h, s, _d) = q.dims4()?;
        let (h, hd) = (self.heads, self.head_dim);
        let scale = (hd as f64).powf(-0.5);
        let softmax: &dyn Fn(&Tensor) -> candle_core::Result<Tensor> = match ops {
            Ops::Fused => &softmax_last_dim,
            Ops::Composable => &softmax_f32,
        };
        let o = block_causal_attention_pag(
            q,
            k,
            v,
            scale,
            prefix_segments,
            prefix_len,
            softmax,
            attention_plan,
            ops == Ops::Composable,
            perturb_target,
        )?;
        let o = o.transpose(1, 2)?.reshape((b, s, h * hd))?;
        Ok(self.to_out.forward(&o)?)
    }

    /// Block-causal attention over the joint sequence `x` `[B, S, inner]` — the prefill. With
    /// `capture`, the block's prefix `(k, v)` rows (exactly what the target's attention call
    /// consumes for those keys) are written to it as **owned, prefix-sized copies**
    /// ([`owned_prefix_rows`]): upstream's `kv_cache_mode == "extract"`.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_pag(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        ops: Ops,
        attention_plan: AttentionPlan<'_>,
        capture: Option<&mut Option<(Tensor, Tensor)>>,
        perturb_target: bool,
    ) -> Result<Tensor> {
        let (q, k, v) = self.project(x, cos, sin, ops)?;
        if let Some(capture) = capture {
            *capture = Some((
                owned_prefix_rows(&k, prefix_len)?,
                owned_prefix_rows(&v, prefix_len)?,
            ));
        }
        self.attend(
            &q,
            &k,
            &v,
            prefix_segments,
            prefix_len,
            ops,
            attention_plan,
            perturb_target,
        )
    }

    /// The cached decode (`kv_cache_mode == "cached"`): `x` is the **target tokens only**
    /// `[B, T, inner]`, `cos`/`sin` their RoPE rows, and the target attends — unmasked, as the
    /// block-causal mask degenerates to for target rows — over `[cached prefix, target]` keys and
    /// values (or skips attention and passes through `to_out(to_v(x))` when `perturb_target`).
    #[allow(clippy::too_many_arguments)]
    fn forward_cached_with_pag(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cached_k: &Tensor,
        cached_v: &Tensor,
        ops: Ops,
        attention_plan: AttentionPlan<'_>,
        perturb_target: bool,
    ) -> Result<Tensor> {
        if perturb_target {
            return Ok(self.to_out.forward(&self.to_v.forward(x)?)?);
        }
        let (q, k, v) = self.project(x, cos, sin, ops)?;
        // The prefix is never empty: a layout without text does not get through the prefill
        // (`prelude`), so no cache can be extracted for one.
        let k = Tensor::cat(&[cached_k, &k], 2)?;
        let v = Tensor::cat(&[cached_v, &v], 2)?;
        self.attend(&q, &k, &v, &[], 0, ops, attention_plan, false)
    }
}

/// An owned, exactly-sized copy of the first `rows` tokens of `x` `[B, heads, S, head_dim]`.
///
/// A candle `narrow` is a **view**: it shares (and keeps alive) the storage it was cut from, so
/// caching a block's prefix rows as a view would pin that block's whole prefill K or V — target
/// rows included — for every later step. This is upstream's `key[:, cache_write_slice].clone()`
/// ("`clone()`, not `contiguous()`"), and the same trap: `contiguous()` returns the view itself
/// whenever the view already counts as contiguous (one head, or a full-length prefix).
/// `force_contiguous` always allocates a storage of the view's own shape and copies into it. The
/// view is detached first so the copy carries no backprop edge back to it either (a tracked
/// tensor's copy keeps its source alive through the op graph).
fn owned_prefix_rows(x: &Tensor, rows: usize) -> Result<Tensor> {
    Ok(x.narrow(2, 0, rows)?.detach().force_contiguous()?)
}

struct FeedForward {
    gate_layer: AdaptLinear,
    proj: AdaptLinear,
    out: AdaptLinear,
}

impl FeedForward {
    fn new(cfg: &TransformerConfig, vb: &VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim();
        let hidden = inner * cfg.mlp_ratio;
        Ok(Self {
            gate_layer: lin(inner, hidden, vb, "gate_layer")?,
            proj: lin(inner, hidden, vb, "proj")?,
            out: lin(hidden, inner, vb, "out")?,
        })
    }

    /// `out(silu(gate(x)) · proj(x))`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = (silu(&self.gate_layer.forward(x)?)? * self.proj.forward(x)?)?;
        Ok(self.out.forward(&gated)?)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.gate_layer
            .base_weight_bytes()
            .saturating_add(self.proj.base_weight_bytes())
            .saturating_add(self.out.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            gate_layer: self.gate_layer.copy_base_to_device(device)?,
            proj: self.proj.copy_base_to_device(device)?,
            out: self.out.copy_base_to_device(device)?,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.gate_layer.offload_frozen_base_to_host()?;
        self.proj.offload_frozen_base_to_host()?;
        self.out.offload_frozen_base_to_host()?;
        Ok(())
    }
}

/// Optional per-stage capture for the parity tests: every named intermediate, cast to f32, in
/// forward order. `None` costs nothing on the production path.
#[derive(Default)]
pub(crate) struct Trace<'a>(Option<&'a mut Vec<(String, Tensor)>>);

impl Trace<'_> {
    fn push(&mut self, name: impl Into<String>, value: &Tensor) -> Result<()> {
        if let Some(sink) = self.0.as_deref_mut() {
            sink.push((name.into(), value.to_dtype(DType::F32)?));
        }
        Ok(())
    }
}

/// Per-token modulation rows for one forward: `[1, S, inner]` each, already selected between the
/// sampled-timestep row (target tokens) and the `t = 0` row (prefix tokens).
struct Modulation {
    scale1: Tensor,
    gate1: Tensor,
    scale2: Tensor,
    gate2: Tensor,
}

/// How one block's attention runs: the block-causal prefill over the whole joint sequence
/// (optionally capturing the prefix K/V), or the cached decode over the target tokens.
enum BlockAttention<'a> {
    Prefill {
        capture: Option<&'a mut Option<(Tensor, Tensor)>>,
    },
    Cached {
        k: &'a Tensor,
        v: &'a Tensor,
    },
}

pub(crate) struct Block {
    attn: Attention,
    mlp: FeedForward,
    eps: f64,
}

impl SwappableBlock for Block {
    fn base_weight_bytes(&self) -> u64 {
        self.attn
            .base_weight_bytes()
            .saturating_add(self.mlp.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        Ok(Self {
            attn: self.attn.stage_to_device(device)?,
            mlp: self.mlp.stage_to_device(device)?,
            eps: self.eps,
        })
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        self.attn.offload_base_to_host()?;
        self.mlp.offload_base_to_host()?;
        Ok(())
    }
}

impl Block {
    fn new(cfg: &TransformerConfig, vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(cfg, &vb.pp("attn"))?,
            mlp: FeedForward::new(cfg, &vb.pp("img_mlp"))?,
            eps: cfg.eps as f64,
        })
    }

    fn forward(
        &self,
        index: usize,
        x: &Tensor,
        m: &Modulation,
        geometry: &JointGeometry,
        ops: Ops,
        trace: &mut Trace<'_>,
    ) -> Result<Tensor> {
        self.forward_with(
            index,
            x,
            m,
            geometry,
            BlockAttention::Prefill { capture: None },
            ops,
            default_attention_plan(),
            trace,
        )
    }

    /// The block body, shared by the prefill and the cached decode — only the attention differs.
    #[allow(clippy::too_many_arguments)]
    fn forward_with(
        &self,
        index: usize,
        x: &Tensor,
        m: &Modulation,
        geometry: &JointGeometry,
        attention: BlockAttention<'_>,
        ops: Ops,
        attention_plan: AttentionPlan<'_>,
        trace: &mut Trace<'_>,
    ) -> Result<Tensor> {
        self.forward_with_pag(
            index,
            x,
            m,
            geometry,
            attention,
            ops,
            attention_plan,
            false,
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_pag(
        &self,
        index: usize,
        x: &Tensor,
        m: &Modulation,
        geometry: &JointGeometry,
        attention: BlockAttention<'_>,
        ops: Ops,
        attention_plan: AttentionPlan<'_>,
        perturb_target: bool,
        trace: &mut Trace<'_>,
    ) -> Result<Tensor> {
        let h = ln_scale_residual(x, self.eps, &m.scale1)?;
        let a = match attention {
            BlockAttention::Prefill { capture } => self.attn.forward_with_pag(
                &h,
                &geometry.cos,
                &geometry.sin,
                &geometry.prefix_segments,
                geometry.prefix_len,
                ops,
                attention_plan,
                capture,
                perturb_target,
            )?,
            BlockAttention::Cached { k, v } => self.attn.forward_cached_with_pag(
                &h,
                &geometry.cos,
                &geometry.sin,
                k,
                v,
                ops,
                attention_plan,
                perturb_target,
            )?,
        };
        trace.push(format!("block_{index}_attn"), &a)?;
        let x = (x + m.gate1.tanh()?.broadcast_mul(&a)?)?;
        let h = ln_scale_residual(&x, self.eps, &m.scale2)?;
        let f = self.mlp.forward(&h)?;
        trace.push(format!("block_{index}_mlp"), &f)?;
        let out = (&x + m.gate2.tanh()?.broadcast_mul(&f)?)?;
        trace.push(format!("block_{index}_out"), &out)?;
        Ok(out)
    }
}

/// The prefix K/V of every block for one prompt branch — the port of upstream's
/// `QwenImage21KVCache` (sc-25904), the candle twin of `mlx_gen_qwen_image_2_1::PrefixKvCache`.
///
/// Built **only** by [`QwenImage21Transformer::forward_joint_extract`], complete, and consumed by
/// [`QwenImage21Transformer::forward_joint_cached`]; there is no way to hold an empty or partly
/// filled one. It belongs to the branch (prompt + references + target geometry) it was extracted
/// from: true CFG keeps one for the positive branch and an independent one for the negative
/// branch, whose prompt is a different prefix.
///
/// Per block it stores `(k, v)` as `[1, heads, prefix_len, head_dim]` in the model's compute dtype
/// — `k` post-QK-norm **and post-RoPE**, `v` the raw `to_v` projection, i.e. exactly the rows the
/// target's attention consumes for the prefix keys. (Upstream and the MLX twin hold the same
/// values as `[1, prefix_len, heads, head_dim]`; this crate's attention runs heads-first, and
/// storing them that way saves a transposing copy of the whole prefix at every cached step.) Each
/// tensor owns a storage of exactly its own size: holding a cache holds [`Self::nbytes`] plus the
/// target block's RoPE rows, and nothing else of the forward that produced it.
pub struct PrefixKvCache {
    layers: Vec<(Tensor, Tensor)>,
    /// RoPE rows of the target block (`[target_tokens, head_dim / 2]` each, f32).
    target_cos: Tensor,
    target_sin: Tensor,
    prefix_len: usize,
    target_tokens: usize,
}

impl PrefixKvCache {
    /// Tokens of the cached prefix (text + condition-image blocks).
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Tokens of the target block this cache decodes for.
    pub fn target_tokens(&self) -> usize {
        self.target_tokens
    }

    /// Number of blocks cached — always the transformer's block count.
    pub fn num_blocks(&self) -> usize {
        self.layers.len()
    }

    /// Block `index`'s cached `(k, v)`, each `[1, heads, prefix_len, head_dim]`.
    pub fn layer(&self, index: usize) -> Option<(&Tensor, &Tensor)> {
        self.layers.get(index).map(|(k, v)| (k, v))
    }

    /// The geometry of a cached decode: the target block alone, with its own RoPE rows and no
    /// prefix segments.
    ///
    /// `modulation_mask[prefix_len:]` is all target tokens, so no token reads the `t = 0` row
    /// (`t0_tokens: 0`): `JointGeometry::select` broadcasts row 0 — the sampled timestep — to
    /// every token unchanged, exactly as upstream's `torch.where` and the MLX twin's
    /// `broadcast_to` do.
    fn target_geometry(&self, inner: usize) -> JointGeometry {
        JointGeometry {
            cos: self.target_cos.clone(),
            sin: self.target_sin.clone(),
            prefix_segments: Vec::new(),
            prefix_len: 0,
            seq_len: self.target_tokens,
            target_tokens: self.target_tokens,
            t0_tokens: 0,
            inner,
        }
    }

    /// Bytes the cached K/V hold: `2 · blocks · prefix_len · inner_dim · itemsize`.
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(k, v)| {
                k.elem_count() * k.dtype().size_in_bytes()
                    + v.elem_count() * v.dtype().size_in_bytes()
            })
            .sum()
    }
}

/// Only frozen initial projections and layout tables. No evolving joint stream or prefix KV.
#[derive(Default)]
struct TrainingPreparation {
    text: std::collections::HashMap<TensorId, PreparedText>,
    references: std::collections::HashMap<TensorId, Tensor>,
    geometry: Vec<(JointLayout, Tensor, Tensor)>,
    image_weights: Vec<TensorId>,
}

struct PreparedText {
    value: Tensor,
    stage: u8,
    weights: Vec<TensorId>,
}

fn frozen_projection_identity(linear: &AdaptLinear) -> Option<Vec<TensorId>> {
    if linear.is_adapted() {
        return None;
    }
    let base = linear.dense_base()?;
    if base.weight().track_op() || base.bias().is_some_and(Tensor::track_op) {
        return None;
    }
    let mut ids = vec![base.weight().id()];
    ids.extend(base.bias().map(Tensor::id));
    Some(ids)
}

enum TransformerBlocks {
    Resident(Vec<Block>),
    Streamed {
        weights: VarBuilder<'static>,
        config: TransformerConfig,
        count: usize,
    },
}

impl TransformerBlocks {
    fn len(&self) -> usize {
        match self {
            Self::Resident(blocks) => blocks.len(),
            Self::Streamed { count, .. } => *count,
        }
    }

    fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed { .. })
    }
}

/// The single-stream Qwen-Image 2.1 transformer.
pub struct QwenImage21Transformer {
    cfg: TransformerConfig,
    device: Device,
    dtype: DType,
    img_in: AdaptLinear,
    txt_norm: Tensor,
    txt_in: AdaptLinear,
    txt_out: AdaptLinear,
    time_in: AdaptLinear,
    time_out: AdaptLinear,
    modulation: AdaptLinear,
    blocks: TransformerBlocks,
    norm_out: AdaptLinear,
    proj_out: AdaptLinear,
    training_preparation: TrainingPreparation,
}

impl QwenImage21Transformer {
    /// Build from diffusers-keyed weights (`img_in.weight`, `transformer_blocks.{i}.…`, …) on
    /// `vb`'s device, computing in `vb`'s dtype.
    pub fn new(cfg: &TransformerConfig, vb: VarBuilder) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::new(cfg, &vb.pp(format!("transformer_blocks.{i}")))?);
        }
        Self::from_parts(cfg, &vb, TransformerBlocks::Resident(blocks))
    }

    /// Build in block-streamed mode (rung 4): only the non-block global projections materialize on
    /// `vb`'s device at load time; `transformer_blocks.{i}` are materialized per window through
    /// [`CandleBlockStack`].
    pub fn new_block_streamed(cfg: &TransformerConfig, vb: VarBuilder<'static>) -> Result<Self> {
        let blocks = TransformerBlocks::Streamed {
            weights: vb.clone(),
            config: cfg.clone(),
            count: cfg.num_layers,
        };
        Self::from_parts(cfg, &vb, blocks)
    }

    fn from_parts(
        cfg: &TransformerConfig,
        vb: &VarBuilder,
        blocks: TransformerBlocks,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            cfg: cfg.clone(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
            img_in: lin(cfg.in_channels, inner, vb, "img_in")?,
            txt_norm: vb.get(cfg.context_in_dim, "txt_in.text_norm.weight")?,
            txt_in: lin(cfg.context_in_dim, inner, vb, "txt_in.in_layer")?,
            txt_out: lin(inner, inner, vb, "txt_in.out_layer")?,
            time_in: lin(
                TIMESTEP_DIM,
                inner,
                vb,
                "time_text_embed.timestep_embedder.linear_1",
            )?,
            time_out: lin(
                inner,
                inner,
                vb,
                "time_text_embed.timestep_embedder.linear_2",
            )?,
            modulation: lin(inner, 4 * inner, vb, "modulation.1")?,
            blocks,
            norm_out: lin(inner, inner, vb, "norm_out.linear")?,
            proj_out: lin(inner, cfg.out_channels, vb, "proj_out")?,
            training_preparation: TrainingPreparation::default(),
        })
    }

    /// Whether the transformer streams `transformer_blocks.{i}` per window instead of holding all
    /// blocks resident on `self.device`.
    pub fn is_block_streamed(&self) -> bool {
        self.blocks.is_streamed()
    }

    /// Declarative [`BlockStackLayout`] for Qwen-Image 2.1 given block count and streamability.
    pub fn block_stack_layout_for(num_blocks: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "qwen_image_2_1",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::SingleStream,
                num_blocks,
            )
            .with_streamable(streamable)
            .with_perturbation(true),
        )
    }

    /// Declarative [`BlockStackLayout`] describing Qwen-Image 2.1's single-stream DiT stack.
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(self.num_blocks(), self.is_block_streamed())
    }

    /// Visit every adaptable projection under its diffusers dotted key — the candle twin of the MLX
    /// host's adapter module map, and the walk `candle_gen::quant::install_dotted_adapters` (and the
    /// LoHa dense fold in [`crate::adapters`]) resolve adapter targets against. Each projection is
    /// visited exactly once, in load order:
    ///
    /// * `img_in`, `txt_in.in_layer`, `txt_in.out_layer`,
    ///   `time_text_embed.timestep_embedder.linear_{1,2}`, `modulation.1`;
    /// * per block `transformer_blocks.{i}.attn.{to_q, to_k, to_v, to_out.0}` and
    ///   `transformer_blocks.{i}.img_mlp.{gate_layer, proj, out}`;
    /// * `norm_out.linear`, `proj_out`.
    ///
    /// These are exactly the weight keys the DiT loads (minus the norm vectors), so a PEFT/diffusers
    /// adapter trained against the upstream module tree resolves 1:1.
    pub fn visit_adaptable_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_core::Result<()>,
    ) -> candle_core::Result<()> {
        visitor("img_in", &mut self.img_in)?;
        visitor("txt_in.in_layer", &mut self.txt_in)?;
        visitor("txt_in.out_layer", &mut self.txt_out)?;
        visitor(
            "time_text_embed.timestep_embedder.linear_1",
            &mut self.time_in,
        )?;
        visitor(
            "time_text_embed.timestep_embedder.linear_2",
            &mut self.time_out,
        )?;
        visitor("modulation.1", &mut self.modulation)?;
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            return Err(candle_core::Error::Msg(
                "qwen_image_2_1: runtime adapters require a resident transformer (cannot install \
                 onto a block-streamed DiT)"
                    .to_owned(),
            ));
        };
        for (index, block) in blocks.iter_mut().enumerate() {
            let prefix = format!("transformer_blocks.{index}");
            for (name, linear) in [
                ("attn.to_q", &mut block.attn.to_q),
                ("attn.to_k", &mut block.attn.to_k),
                ("attn.to_v", &mut block.attn.to_v),
                ("attn.to_out.0", &mut block.attn.to_out),
                ("img_mlp.gate_layer", &mut block.mlp.gate_layer),
                ("img_mlp.proj", &mut block.mlp.proj),
                ("img_mlp.out", &mut block.mlp.out),
            ] {
                visitor(&format!("{prefix}.{name}"), linear)?;
            }
        }
        visitor("norm_out.linear", &mut self.norm_out)?;
        visitor("proj_out", &mut self.proj_out)
    }

    /// The weight-free twin of [`Self::visit_adaptable_mut`]: every adaptable projection's dotted
    /// key and `[out, in]` base shape, in the same order, derived from `cfg` alone (sc-24157). The
    /// adapter preflight and the memory contract resolve adapter targets against this before any
    /// DiT weight is read; a test pins it to the visitor walk of a loaded DiT.
    pub fn adaptable_projections(cfg: &TransformerConfig) -> Vec<(String, (usize, usize))> {
        let inner = cfg.inner_dim();
        let hidden = inner * cfg.mlp_ratio;
        let mut out = vec![
            ("img_in".to_owned(), (inner, cfg.in_channels)),
            ("txt_in.in_layer".to_owned(), (inner, cfg.context_in_dim)),
            ("txt_in.out_layer".to_owned(), (inner, inner)),
            (
                "time_text_embed.timestep_embedder.linear_1".to_owned(),
                (inner, TIMESTEP_DIM),
            ),
            (
                "time_text_embed.timestep_embedder.linear_2".to_owned(),
                (inner, inner),
            ),
            ("modulation.1".to_owned(), (4 * inner, inner)),
        ];
        for index in 0..cfg.num_layers {
            for (name, shape) in [
                ("attn.to_q", (inner, inner)),
                ("attn.to_k", (inner, inner)),
                ("attn.to_v", (inner, inner)),
                ("attn.to_out.0", (inner, inner)),
                ("img_mlp.gate_layer", (hidden, inner)),
                ("img_mlp.proj", (hidden, inner)),
                ("img_mlp.out", (inner, hidden)),
            ] {
                out.push((format!("transformer_blocks.{index}.{name}"), shape));
            }
        }
        out.push(("norm_out.linear".to_owned(), (inner, inner)));
        out.push(("proj_out".to_owned(), (cfg.out_channels, inner)));
        out
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The device the weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The dtype the model computes in — the `VarBuilder`'s (f32 on CPU, bf16 on a GPU backend).
    pub fn compute_dtype(&self) -> DType {
        self.dtype
    }

    /// The joint RoPE table `(cos, sin)`, each `[S, head_dim/2]` f32, for `layout`.
    pub fn rope(&self, layout: &JointLayout) -> Result<(Tensor, Tensor)> {
        self.rope_for_ids(&layout.position_ids())
    }

    /// The RoPE rows for explicit `(frame, height, width)` positions — [`Self::rope`] is this over
    /// the whole layout, the cached decode over the target block's rows alone.
    fn rope_for_ids(&self, ids: &[[i32; 3]]) -> Result<(Tensor, Tensor)> {
        rope_sincos_from_ids(ids, &self.cfg.axes_dims_rope, ROPE_THETA, &self.device)
    }

    /// `[1, target_tokens, in_channels]` latents + `[1, text_len, context_in_dim]` text → the
    /// target's velocity `[1, target_tokens, out_channels]` (f32), for the text-to-image layout.
    pub fn forward(
        &self,
        latents: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        height: usize,
        width: usize,
    ) -> Result<Tensor> {
        let layout = JointLayout::text_to_image(encoder_hidden_states.dim(1)?, height, width);
        self.forward_joint(encoder_hidden_states, &[latents], timestep, &layout)
    }

    /// The general joint forward: `text` `[1, L, context_in_dim]` and one `[1, h·w, in_channels]`
    /// tensor per [`Segment::Image`] of `layout` in order (condition images first, target last).
    /// Returns the **target block's** velocity `[1, target_tokens, out_channels]` in f32.
    pub fn forward_joint(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<Tensor> {
        self.run_joint(text, images, timestep, layout, Ops::Fused, Trace(None))
    }

    /// [`Self::forward_joint`] that also captures every named intermediate (`txt_in`, `img_in`,
    /// `temb`, `modulation`, `block_{i}_attn` / `_mlp` / `_out`, `norm_out`, `proj_out`) in
    /// forward order — the localisation seam the parity tests read. Returns the velocity and the
    /// trace.
    pub fn forward_joint_traced(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        let mut trace = Vec::new();
        let velocity = self.run_joint(
            text,
            images,
            timestep,
            layout,
            Ops::Fused,
            Trace(Some(&mut trace)),
        )?;
        Ok((velocity, trace))
    }

    /// [`Self::forward_joint_traced`] stopped after block `last`: the trace of the joint
    /// sequence's projections and of blocks `0..=last` only, with no head and no velocity. The
    /// prefill side of the real-weight suite's cached-vs-prefill block comparison — the whole
    /// trace of a ten-reference (~42k-token) joint sequence holds every block's `[1, S, inner]`
    /// f32 intermediates, tens of GiB, where this holds `last + 1` blocks' worth.
    pub fn forward_joint_traced_through(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        last: usize,
    ) -> Result<Vec<(String, Tensor)>> {
        let mut sink = Vec::new();
        let mut trace = Trace(Some(&mut sink));
        let prelude = self.prelude(text, images, timestep, layout, &mut trace)?;
        let geometry = &prelude.geometry;
        let m = geometry.modulation(&prelude.modulation)?;
        let mut x = prelude.x.clone();
        let take_count = (last + 1).min(self.num_blocks());
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => {
                for (index, block) in blocks.iter().enumerate().take(take_count) {
                    x = block.forward(index, &x, &m, geometry, Ops::Fused, &mut trace)?;
                }
            }
            TransformerBlocks::Streamed {
                weights, config, ..
            } => {
                for index in 0..take_count {
                    let block =
                        Block::new(config, &weights.pp(format!("transformer_blocks.{index}")))?;
                    x = block.forward(index, &x, &m, geometry, Ops::Fused, &mut trace)?;
                }
            }
        }
        Ok(sink)
    }

    fn run_block_stack(
        &self,
        init: Tensor,
        pag_perturb: Option<&[bool]>,
        prefix_len: usize,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut run_block: impl FnMut(&Block, usize, Tensor, bool) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let num_blocks = self.num_blocks();
        if let Some(mask) = pag_perturb {
            if mask.len() != num_blocks {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    num_blocks
                )));
            }
        }
        if num_blocks == 0 {
            return Ok(init);
        }
        let pag_layers: Vec<u32> = pag_perturb
            .map(|mask| {
                mask.iter()
                    .enumerate()
                    .filter_map(|(i, &p)| p.then_some(i as u32))
                    .collect()
            })
            .unwrap_or_default();
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let mut stack_config = BlockStackConfig::resident_default();
        if !pag_layers.is_empty() {
            stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                BlockPerturbationPolicy::pag_layers(&pag_layers, prefix_len, BranchSet::PAG),
            );
        }
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => {
                let mut hooks =
                    candle_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                let (out, _) = stack.run_resident(
                    0,
                    blocks,
                    &stack_config,
                    cancel,
                    init,
                    &mut hooks,
                    |block, x, _kv, ctx| {
                        run_block(block, ctx.local_index, x, ctx.perturbation.is_active())
                    },
                )?;
                Ok(out)
            }
            TransformerBlocks::Streamed {
                weights, config, ..
            } => {
                let window = transformer_window.unwrap_or(num_blocks).max(1);
                let streamed_cfg = stack_config
                    .with_window(Some(window))
                    .with_cancel_per_block(true);
                let mut hooks =
                    candle_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                let (out, _) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &streamed_cfg,
                    cancel,
                    init,
                    &mut hooks,
                    || Ok(weights.clone()),
                    |view, index| {
                        Block::new(config, &view.pp(format!("transformer_blocks.{index}")))
                    },
                    |block, x, _kv, ctx| {
                        run_block(block, ctx.local_index, x, ctx.perturbation.is_active())
                    },
                )?;
                Ok(out)
            }
        }
    }

    fn run_joint(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        ops: Ops,
        trace: Trace<'_>,
    ) -> Result<Tensor> {
        self.run_joint_pag(text, images, timestep, layout, ops, None, trace)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_joint_pag(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        ops: Ops,
        pag_perturb: Option<&[bool]>,
        trace: Trace<'_>,
    ) -> Result<Tensor> {
        self.run_joint_pag_planned(
            text,
            images,
            timestep,
            layout,
            ops,
            pag_perturb,
            default_attention_plan(),
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_joint_pag_planned(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        ops: Ops,
        pag_perturb: Option<&[bool]>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<Tensor> {
        let prelude = self.prelude(text, images, timestep, layout, &mut trace)?;
        let geometry = &prelude.geometry;
        let m = geometry.modulation(&prelude.modulation)?;
        let out_scale = geometry.select(&prelude.out_rows, 0)?;
        let x = self.run_block_stack(
            prelude.x.clone(),
            pag_perturb,
            geometry.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, perturb| {
                block.forward_with_pag(
                    index,
                    &x,
                    &m,
                    geometry,
                    BlockAttention::Prefill { capture: None },
                    ops,
                    attention_plan,
                    perturb,
                    &mut trace,
                )
            },
        )?;
        self.head(&x, &out_scale, geometry, &mut trace)
    }

    /// Everything before block 0: the text and image projections into one joint sequence, the
    /// RoPE table, and the shared modulation / `norm_out` rows (still **unselected** — one row per
    /// timestep; `JointGeometry::select` spreads them over the tokens).
    fn prelude(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        trace: &mut Trace<'_>,
    ) -> Result<JointPrelude> {
        layout.validate()?;
        let dtype = self.compute_dtype();
        let image_segments = layout
            .segments
            .iter()
            .filter(|s| matches!(s, Segment::Image { .. }))
            .count();
        if images.len() != image_segments {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: layout has {image_segments} image blocks but {} latent tensors were given",
                images.len()
            )));
        }
        let text_len: usize = layout
            .segments
            .iter()
            .map(|s| match s {
                Segment::Text { len } => *len,
                Segment::Image { .. } => 0,
            })
            .sum();
        if text.dim(1)? != text_len {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: layout expects {text_len} text tokens, got {}",
                text.dim(1)?
            )));
        }

        // Projections into the joint width.
        let prepared = &self.training_preparation;
        let txt = match prepared.text.get(&text.id()).filter(|_| {
            !text.track_op()
                && self
                    .frozen_text_identity(prepared.text[&text.id()].stage)
                    .as_ref()
                    == Some(&prepared.text[&text.id()].weights)
        }) {
            Some(value) => {
                profile::cohort_reuse("qwen21_frozen_initial_text");
                match value.stage {
                    2 => value.value.clone(),
                    1 => self.txt_out.forward(&value.value)?,
                    _ => self
                        .txt_out
                        .forward(&gelu_tanh(&self.txt_in.forward(&value.value)?)?)?,
                }
            }
            None => self.project_text(text)?,
        };
        trace.push("txt_in", &txt)?;
        let mut pieces: Vec<Tensor> = Vec::with_capacity(layout.segments.len());
        let (mut text_cursor, mut image_cursor) = (0usize, 0usize);
        for segment in &layout.segments {
            match *segment {
                Segment::Text { len } => {
                    pieces.push(txt.narrow(1, text_cursor, len)?);
                    text_cursor += len;
                }
                Segment::Image { height, width } => {
                    let img = images[image_cursor];
                    if img.dim(1)? != height * width {
                        return Err(Error::Msg(format!(
                            "qwen_image_2_1: image block {image_cursor} expects {} tokens, got {}",
                            height * width,
                            img.dim(1)?
                        )));
                    }
                    let projected = match prepared.references.get(&img.id()).filter(|_| {
                        image_cursor + 1 < images.len()
                            && !img.track_op()
                            && frozen_projection_identity(&self.img_in).as_ref()
                                == Some(&prepared.image_weights)
                    }) {
                        Some(value) => {
                            profile::cohort_reuse("qwen21_frozen_reference_input");
                            value.clone()
                        }
                        None => self.img_in.forward(&img.to_dtype(dtype)?)?,
                    };
                    // Keyed by segment: a multi-image layout (the edit path) would otherwise emit
                    // the SAME `img_in` key once per condition image, and every consumer that keys
                    // a trace by name — including `transformer_parity.rs`'s stage-count assertion —
                    // would silently stop holding instead of failing.
                    trace.push(format!("img_in_{image_cursor}"), &projected)?;
                    pieces.push(projected);
                    image_cursor += 1;
                }
            }
        }
        let x = Tensor::cat(&pieces, 1)?.contiguous()?;
        let s = x.dim(1)?;

        let (cos, sin) = match prepared.geometry.iter().find(|(key, _, _)| key == layout) {
            Some((_, cos, sin)) => {
                profile::cohort_reuse("qwen21_joint_geometry");
                (cos.clone(), sin.clone())
            }
            None => self.rope(layout)?,
        };

        let (modulation, out_rows) = self.modulation_rows(timestep, trace)?;
        // `_select_modulation_rows`: target tokens take row 0 (their sample's timestep), every
        // other token — the whole prefix, since the target is the trailing block — the `t = 0`
        // row (see `JointGeometry::select`).
        let t0_tokens = if self.cfg.causal_condition {
            layout.prefix_len()
        } else {
            0
        };
        Ok(JointPrelude {
            x,
            modulation,
            out_rows,
            geometry: JointGeometry {
                cos,
                sin,
                prefix_segments: layout.prefix_segments(),
                prefix_len: layout.prefix_len(),
                seq_len: s,
                target_tokens: layout.target_tokens(),
                t0_tokens,
                inner: self.cfg.inner_dim(),
            },
        })
    }

    /// The timestep embedding → `(modulation, norm_out)` rows, `[rows, 4·inner]` and
    /// `[rows, inner]`: row 0 is the sampled `t`; under `causal_condition` a trailing row is `t = 0`
    /// (the row every prefix token modulates from). Shared by the prefill and the cached decode,
    /// which keeps the two-row shape so the sampled row is computed identically on both.
    fn modulation_rows(&self, timestep: f32, trace: &mut Trace<'_>) -> Result<(Tensor, Tensor)> {
        let dtype = self.compute_dtype();
        // Timestep rows: the sampled `t` and, under `causal_condition`, an extra `t = 0` row.
        let ts: Vec<f32> = if self.cfg.causal_condition {
            vec![timestep * TIME_FACTOR, 0.0]
        } else {
            vec![timestep * TIME_FACTOR]
        };
        let proj = timestep_sincos(&ts, TIMESTEP_DIM, TIMESTEP_MAX_PERIOD, &self.device)?
            .to_dtype(dtype)?;
        let temb = self
            .time_out
            .forward(&silu(&self.time_in.forward(&proj)?)?)?;
        trace.push("temb", &temb)?;
        let silu_temb = silu(&temb)?;
        let modulation = self.modulation.forward(&silu_temb)?; // [rows, 4·inner]
        trace.push("modulation", &modulation)?;
        Ok((modulation, self.norm_out.forward(&silu_temb)?))
    }

    // ── prefix KV cache (sc-25904) ──────────────────────────────────────────────────────────────

    /// The first model evaluation of a cached denoise — upstream's `kv_cache_mode="extract"`:
    /// [`Self::forward_joint`] over the full joint sequence, which also keeps every block's prefix
    /// K/V. Returns the target's velocity and the branch's [`PrefixKvCache`].
    ///
    /// Each block's cache entry is copied out **as that block runs** into a storage of its own
    /// size, so the extract never holds more than the prefill forward plus the cache it is
    /// building: `prefill peak + 2 · blocks · prefix_tokens · inner_dim · itemsize` (and the
    /// target's RoPE rows, `2 · target_tokens · head_dim / 2` f32).
    ///
    /// Refused unless the model is `causal_condition`: the cache is only valid because the prefix
    /// tokens modulate from `t = 0`, which is what makes their activations step-independent.
    pub fn forward_joint_extract(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<(Tensor, PrefixKvCache)> {
        let (velocity, cache, _) =
            self.run_joint_extract(text, images, timestep, layout, Trace(None))?;
        Ok((velocity, cache))
    }

    /// Every later model evaluation of a cached denoise — upstream's `kv_cache_mode="cached"`: the
    /// blocks receive **only** the target tokens `target` `[1, target_tokens, in_channels]`, and
    /// each block's target attention reads `cache`'s prefix K/V in front of its own. Returns the
    /// target's velocity `[1, target_tokens, out_channels]` in f32.
    ///
    /// Valid at any timestep and in any order — the cache does not depend on the step — so a
    /// solver that evaluates the model more than once per step, or off the schedule, is served by
    /// the same cache.
    pub fn forward_joint_cached(
        &self,
        target: &Tensor,
        timestep: f32,
        cache: &PrefixKvCache,
    ) -> Result<Tensor> {
        self.run_joint_cached(target, timestep, cache, Trace(None))
            .map(|(velocity, _)| velocity)
    }

    /// [`Self::forward_joint_cached`] that also captures the named intermediates (`img_in_target`,
    /// `temb`, `modulation`, `block_{i}_attn` / `_mlp` / `_out`, `norm_out`, `proj_out`) in forward
    /// order. Every joint-sequence stage is `[1, target_tokens, C]`: the tensors the blocks
    /// actually ran on.
    pub fn forward_joint_cached_traced(
        &self,
        target: &Tensor,
        timestep: f32,
        cache: &PrefixKvCache,
    ) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        let mut trace = Vec::new();
        let (velocity, _) =
            self.run_joint_cached(target, timestep, cache, Trace(Some(&mut trace)))?;
        Ok((velocity, trace))
    }

    /// [`Self::forward_joint_extract`] plus the token count the block stack ran on (read off the
    /// stack's own output), for the denoise loop's report, parameterized by [`AttentionPlan`] and
    /// optional block-streaming window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_counted_planned(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> Result<(Tensor, PrefixKvCache, usize)> {
        self.run_joint_extract_planned(
            text,
            images,
            timestep,
            layout,
            attention_plan,
            transformer_window,
            cancel,
            Trace(None),
        )
    }

    /// [`Self::forward_joint_cached`] plus the token count the block stack ran on, parameterized
    /// by PAG perturbation, [`AttentionPlan`], and optional block-streaming window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cached_counted_pag_planned(
        &self,
        target: &Tensor,
        timestep: f32,
        cache: &PrefixKvCache,
        pag_perturb: Option<&[bool]>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
    ) -> Result<(Tensor, usize)> {
        self.run_joint_cached_pag_planned(
            target,
            timestep,
            cache,
            pag_perturb,
            attention_plan,
            transformer_window,
            cancel,
            Trace(None),
        )
    }

    /// The typed refusal upstream raises for `kv_cache` without `causal_condition`.
    fn require_causal_condition(&self) -> Result<()> {
        if self.cfg.causal_condition {
            return Ok(());
        }
        Err(Error::Unsupported(
            "qwen_image_2_1: the prefix KV cache requires `causal_condition = true` — it is only \
             valid because text and condition-image tokens modulate from t = 0, which makes their \
             activations independent of the denoising step"
                .into(),
        ))
    }

    fn run_joint_extract(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        trace: Trace<'_>,
    ) -> Result<(Tensor, PrefixKvCache, usize)> {
        self.run_joint_extract_planned(
            text,
            images,
            timestep,
            layout,
            default_attention_plan(),
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_joint_extract_planned(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<(Tensor, PrefixKvCache, usize)> {
        self.require_causal_condition()?;
        let prelude = self.prelude(text, images, timestep, layout, &mut trace)?;
        let geometry = &prelude.geometry;
        let m = geometry.modulation(&prelude.modulation)?;
        let out_scale = geometry.select(&prelude.out_rows, 0)?;
        let mut layers: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.blocks.len());
        let x = self.run_block_stack(
            prelude.x.clone(),
            None,
            geometry.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, _perturb| {
                // The slot is filled inside the block's attention with owned, prefix-sized copies;
                // the block's full `[1, heads, prefix + target, head_dim]` K/V never leave it.
                let mut captured: Option<(Tensor, Tensor)> = None;
                let next_x = block.forward_with(
                    index,
                    &x,
                    &m,
                    geometry,
                    BlockAttention::Prefill {
                        capture: Some(&mut captured),
                    },
                    Ops::Fused,
                    attention_plan,
                    &mut trace,
                )?;
                layers.push(captured.ok_or_else(|| {
                    Error::Msg(format!(
                        "qwen_image_2_1: block {index} captured no prefix K/V"
                    ))
                })?);
                Ok(next_x)
            },
        )?;
        let block_tokens = x.dim(1)?;
        let velocity = self.head(&x, &out_scale, geometry, &mut trace)?;

        // The target block's own RoPE rows, built at exactly their size rather than narrowed out
        // of (and so pinning) the joint table.
        let ids = layout.position_ids();
        let (target_cos, target_sin) = self.rope_for_ids(&ids[geometry.prefix_len..])?;
        let cache = PrefixKvCache {
            layers,
            target_cos,
            target_sin,
            prefix_len: geometry.prefix_len,
            target_tokens: geometry.target_tokens,
        };
        Ok((velocity, cache, block_tokens))
    }

    fn run_joint_cached(
        &self,
        target: &Tensor,
        timestep: f32,
        cache: &PrefixKvCache,
        trace: Trace<'_>,
    ) -> Result<(Tensor, usize)> {
        self.run_joint_cached_pag_planned(
            target,
            timestep,
            cache,
            None,
            default_attention_plan(),
            None,
            &CancelFlag::default(),
            trace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_joint_cached_pag_planned(
        &self,
        target: &Tensor,
        timestep: f32,
        cache: &PrefixKvCache,
        pag_perturb: Option<&[bool]>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: Option<usize>,
        cancel: &CancelFlag,
        mut trace: Trace<'_>,
    ) -> Result<(Tensor, usize)> {
        self.require_causal_condition()?;
        if let Some(mask) = pag_perturb {
            if mask.len() != self.blocks.len() {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    self.blocks.len()
                )));
            }
        }
        if cache.layers.len() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: a {}-block prefix KV cache was given to a {}-block DiT",
                cache.layers.len(),
                self.blocks.len()
            )));
        }
        if target.dim(1)? != cache.target_tokens {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: the prefix KV cache was extracted for a {}-token target, got {}",
                cache.target_tokens,
                target.dim(1)?
            )));
        }
        let dtype = self.compute_dtype();

        let x = self.img_in.forward(&target.to_dtype(dtype)?)?;
        trace.push("img_in_target", &x)?;
        let (modulation, out_rows) = self.modulation_rows(timestep, &mut trace)?;
        let geometry = cache.target_geometry(self.cfg.inner_dim());
        let m = geometry.modulation(&modulation)?;
        let out_scale = geometry.select(&out_rows, 0)?;
        let x = self.run_block_stack(
            x,
            pag_perturb,
            geometry.prefix_len,
            transformer_window,
            cancel,
            |block, index, x, perturb| {
                let (k, v) = &cache.layers[index];
                block.forward_with_pag(
                    index,
                    &x,
                    &m,
                    &geometry,
                    BlockAttention::Cached { k, v },
                    Ops::Fused,
                    attention_plan,
                    perturb,
                    &mut trace,
                )
            },
        )?;
        let block_tokens = x.dim(1)?;
        Ok((
            self.head(&x, &out_scale, &geometry, &mut trace)?,
            block_tokens,
        ))
    }

    /// After the last block: the `norm_out` modulation, `proj_out`, and the target block's slice
    /// as f32.
    fn head(
        &self,
        x: &Tensor,
        out_scale: &Tensor,
        geometry: &JointGeometry,
        trace: &mut Trace<'_>,
    ) -> Result<Tensor> {
        let x = ln_scale_residual(x, self.cfg.eps as f64, out_scale)?;
        trace.push("norm_out", &x)?;
        let out = self.proj_out.forward(&x)?;
        trace.push("proj_out", &out)?;
        let (s, target) = (geometry.seq_len, geometry.target_tokens);
        Ok(out.i((.., s - target..s, ..))?.to_dtype(DType::F32)?)
    }

    // ── training (sc-24160) ─────────────────────────────────────────────────────────────────────

    fn frozen_text_identity(&self, stage: u8) -> Option<Vec<TensorId>> {
        if self.txt_norm.track_op() {
            return None;
        }
        let mut ids = vec![self.txt_norm.id()];
        if stage >= 1 {
            ids.extend(frozen_projection_identity(&self.txt_in)?);
        }
        if stage >= 2 {
            ids.extend(frozen_projection_identity(&self.txt_out)?);
        }
        Some(ids)
    }

    fn project_text(&self, text: &Tensor) -> Result<Tensor> {
        let txt = zero_center_rms_norm(
            &text.to_dtype(self.dtype)?,
            &self.txt_norm,
            self.cfg.eps as f64,
        )?;
        Ok(self
            .txt_out
            .forward(&gelu_tanh(&self.txt_in.forward(&txt)?)?)?)
    }

    /// Prepare once after installing/resuming adapters. Every item/bucket is bounded by the
    /// caller's remaining train-stage admission. Captions/reference tensors, exact layouts,
    /// dtype/device and this model's frozen weight identities scope reuse. Explicit text or
    /// img_in targets refuse that projection cache; all live residuals and joint/prefix states
    /// stay on the ordinary autograd path. A new call replaces the complete run cache.
    pub fn prepare_training(
        &mut self,
        examples: &[(&Tensor, &[Tensor], &JointLayout)],
        available_bytes: u64,
    ) -> Result<()> {
        self.training_preparation = TrainingPreparation::default();
        // Cache-off retains original text/layout inputs; packing remains independently selectable.
        let examples = if candle_gen::train::comparison::cache_enabled() {
            examples
        } else {
            &[]
        };
        let text_stage = (0..=2)
            .rev()
            .find(|&stage| self.frozen_text_identity(stage).is_some());
        let text_identity = text_stage.and_then(|stage| self.frozen_text_identity(stage));
        let image_identity = frozen_projection_identity(&self.img_in);
        let mut texts = std::collections::HashSet::new();
        let mut references = std::collections::HashSet::new();
        let mut layouts = Vec::new();
        let mut bytes = 0u64;
        let width = self.dtype.size_in_bytes() as u64;
        let inner = self.cfg.inner_dim() as u64;
        for &(text, refs, layout) in examples {
            layout.validate()?;
            if text_identity.is_some() && !text.track_op() && texts.insert(text.id()) {
                bytes = bytes.saturating_add(
                    text.dim(1)? as u64
                        * if text_stage == Some(0) {
                            self.cfg.context_in_dim as u64
                        } else {
                            inner
                        }
                        * width,
                );
            }
            for input in refs {
                if image_identity.is_some() && !input.track_op() && references.insert(input.id()) {
                    bytes = bytes.saturating_add(input.dim(1)? as u64 * inner * width);
                }
            }
            if !layouts.contains(&layout) {
                bytes = bytes.saturating_add(
                    layout.total_len() as u64 * self.cfg.attention_head_dim as u64 * 4,
                );
                layouts.push(layout);
            }
        }
        // One block's concatenated QKV temporarily coexists with its old bases. After each
        // replacement those bases are storage-sharing views, so no duplicate retained weight.
        let packing_peak = match &self.blocks {
            TransformerBlocks::Resident(blocks) => blocks
                .iter()
                .filter(|block| block.attn.qkv_pack.is_none())
                .filter(|block| {
                    [&block.attn.to_q, &block.attn.to_k, &block.attn.to_v]
                        .iter()
                        .all(|layer| {
                            layer
                                .dense_base()
                                .is_some_and(|base| !base.weight().track_op())
                        })
                })
                .map(|_| 3 * inner * inner * width)
                .max()
                .unwrap_or(0),
            TransformerBlocks::Streamed { .. } => {
                return Err(Error::Msg(
                    "qwen_image_2_1: prepare_training requires resident transformer blocks".into(),
                ));
            }
        };
        if bytes.saturating_add(packing_peak) > available_bytes {
            return Err(Error::Msg(format!("qwen_image_2_1: training preparation requires {bytes} retained bytes plus {packing_peak} temporary packing bytes, available {available_bytes}")));
        }
        let mut prepared = TrainingPreparation {
            image_weights: image_identity.clone().unwrap_or_default(),
            ..Default::default()
        };
        for &(text, refs, layout) in examples {
            if text_identity.is_some()
                && !text.track_op()
                && !prepared.text.contains_key(&text.id())
            {
                let stage = text_stage.unwrap();
                let normalized = zero_center_rms_norm(
                    &text.to_dtype(self.dtype)?,
                    &self.txt_norm,
                    self.cfg.eps as f64,
                )?;
                let value = if stage >= 1 {
                    gelu_tanh(&self.txt_in.forward(&normalized)?)?
                } else {
                    normalized
                };
                let value = if stage >= 2 {
                    self.txt_out.forward(&value)?
                } else {
                    value
                };
                prepared.text.insert(
                    text.id(),
                    PreparedText {
                        value,
                        stage,
                        weights: text_identity.clone().unwrap(),
                    },
                );
            }
            for input in refs {
                if image_identity.is_some()
                    && !input.track_op()
                    && !prepared.references.contains_key(&input.id())
                {
                    prepared.references.insert(
                        input.id(),
                        self.img_in.forward(&input.to_dtype(self.dtype)?)?,
                    );
                }
            }
            if !prepared.geometry.iter().any(|(key, _, _)| key == layout) {
                let (cos, sin) = self.rope(layout)?;
                prepared.geometry.push((layout.clone(), cos, sin));
            }
        }
        if let TransformerBlocks::Resident(blocks) = &mut self.blocks {
            for block in blocks {
                if candle_gen::train::comparison::projection_enabled()
                    && block.attn.qkv_pack.is_none()
                {
                    block.attn.qkv_pack = FrozenProjectionPack::prepare_adapt(&mut [
                        &mut block.attn.to_q,
                        &mut block.attn.to_k,
                        &mut block.attn.to_v,
                    ])?;
                }
            }
        }
        self.training_preparation = prepared;
        Ok(())
    }

    /// Exact new retained activation/table bytes (packed bases replace original storage).
    pub fn training_preparation_bytes(&self) -> usize {
        let prep = &self.training_preparation;
        prep.text
            .values()
            .map(|entry| &entry.value)
            .chain(prep.references.values())
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum::<usize>()
            + prep
                .geometry
                .iter()
                .map(|(_, cos, sin)| (cos.elem_count() + sin.elem_count()) * 4)
                .sum::<usize>()
    }

    /// The **training** text-to-image forward: [`Self::forward`] with the attention core on its
    /// composable, differentiable ops ([`Ops::Composable`]), so `loss.backward()` reaches every
    /// trainable adapter factor. Same arguments, same `[1, h·w, out_channels]` f32 velocity.
    pub fn forward_train(
        &self,
        latents: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        height: usize,
        width: usize,
    ) -> Result<Tensor> {
        let layout = JointLayout::text_to_image(encoder_hidden_states.dim(1)?, height, width);
        self.forward_train_joint(encoder_hidden_states, &[latents], timestep, &layout)
    }

    /// The **training** joint forward (sc-24162): [`Self::forward_joint`] — the render path's
    /// general text/condition-image/target forward — on the composable, differentiable ops. Same
    /// arguments (`images` = condition latents in order, target last), same target-block-only
    /// `[1, target_tokens, out_channels]` f32 velocity, so a loss over it covers target tokens only.
    pub fn forward_train_joint(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<Tensor> {
        self.run_joint(text, images, timestep, layout, Ops::Composable, Trace(None))
    }

    /// The pre-block half of [`Self::forward_train`], for a gradient-checkpointed step: the joint
    /// sequence entering block 0 plus the modulation rows every block (and the head) reads. The
    /// global projections that produce it (`img_in`, `txt_in.*`, the timestep embedder,
    /// `modulation.1`, `norm_out.linear`) run here, retained, so an adapter on one of them trains
    /// through ordinary autograd.
    pub fn train_prelude(
        &self,
        latents: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        height: usize,
        width: usize,
    ) -> Result<JointPrelude> {
        let layout = JointLayout::text_to_image(encoder_hidden_states.dim(1)?, height, width);
        self.train_prelude_joint(encoder_hidden_states, &[latents], timestep, &layout)
    }

    /// The pre-block half of [`Self::forward_train_joint`] (sc-24162) — [`Self::train_prelude`]
    /// over a general joint layout (condition images first, target last).
    pub fn train_prelude_joint(
        &self,
        text: &Tensor,
        images: &[&Tensor],
        timestep: f32,
        layout: &JointLayout,
    ) -> Result<JointPrelude> {
        self.prelude(text, images, timestep, layout, &mut Trace(None))
    }

    /// Block `index` of [`Self::forward_train`] on its own — one checkpoint segment. `modulation`
    /// is [`JointPrelude::modulation`] (passed explicitly so a checkpointed backward can carry it
    /// across the segment boundary as a differentiable input).
    pub fn train_block(
        &self,
        index: usize,
        x: &Tensor,
        modulation: &Tensor,
        geometry: &JointGeometry,
    ) -> Result<Tensor> {
        let TransformerBlocks::Resident(blocks) = &self.blocks else {
            return Err(Error::Unsupported(
                "qwen_image_2_1: train_block requires a resident transformer".into(),
            ));
        };
        let block = blocks.get(index).ok_or_else(|| {
            Error::Msg(format!(
                "qwen_image_2_1: block {index} out of range ({} blocks)",
                blocks.len()
            ))
        })?;
        let m = geometry.modulation(modulation)?;
        block.forward(index, x, &m, geometry, Ops::Composable, &mut Trace(None))
    }

    /// The post-block head of [`Self::forward_train`]: `out_rows` is [`JointPrelude::out_rows`].
    /// Returns the target's `[1, h·w, out_channels]` velocity in f32.
    pub fn train_head(
        &self,
        x: &Tensor,
        out_rows: &Tensor,
        geometry: &JointGeometry,
    ) -> Result<Tensor> {
        let out_scale = geometry.select(out_rows, 0)?;
        self.head(x, &out_scale, geometry, &mut Trace(None))
    }

    pub(crate) fn train_blocks(&self) -> Result<&[Block]> {
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => Ok(blocks),
            TransformerBlocks::Streamed { .. } => Err(Error::Unsupported(
                "qwen_image_2_1: trainer block swap requires materialized/host-swappable blocks"
                    .into(),
            )),
        }
    }

    pub(crate) fn train_blocks_mut(&mut self) -> Result<&mut [Block]> {
        match &mut self.blocks {
            TransformerBlocks::Resident(blocks) => Ok(blocks),
            TransformerBlocks::Streamed { .. } => Err(Error::Unsupported(
                "qwen_image_2_1: trainer block swap requires materialized/host-swappable blocks"
                    .into(),
            )),
        }
    }

    /// Frozen trunk weight bytes that remain device-resident when blocks stream 1 at a time (`SW-7433`).
    pub fn trunk_weight_bytes(&self) -> u64 {
        self.img_in
            .base_weight_bytes()
            .saturating_add(self.proj_out.base_weight_bytes())
    }

    /// Run block `index` through a [`HostBlockWindow`] for 1-block-window streamed training (`SW-7433`).
    pub(crate) fn train_block_windowed(
        window: &HostBlockWindow<'_, Block>,
        index: usize,
        x: &Tensor,
        modulation: &Tensor,
        geometry: &JointGeometry,
    ) -> Result<Tensor> {
        let block = window.stage_block(index)?;
        let m = geometry.modulation(modulation)?;
        block.forward(index, x, &m, geometry, Ops::Composable, &mut Trace(None))
    }
}

/// The joint sequence's static geometry for one forward: the RoPE table, the block-causal segment
/// runs, and how many leading tokens read the `t = 0` modulation row. Constant across the blocks
/// (it carries no trainable dependency).
pub struct JointGeometry {
    cos: Tensor,
    sin: Tensor,
    prefix_segments: Vec<(usize, usize, bool)>,
    prefix_len: usize,
    seq_len: usize,
    target_tokens: usize,
    /// Leading tokens that modulate from the `t = 0` row: the whole prefix for a
    /// `causal_condition` prefill, `0` when every token reads the sampled row (a model without
    /// `causal_condition`, or a cached decode, whose sequence is the target alone).
    t0_tokens: usize,
    inner: usize,
}

impl JointGeometry {
    /// Tokens of the whole joint sequence.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// `_select_modulation_rows` for slot `slot` of `rows` (`[rows, k·inner]`) → `[1, S, inner]`:
    /// the first `t0_tokens` tokens take the trailing `t = 0` row, every
    /// later one row 0 (its sample's timestep).
    ///
    /// An **exact** select — upstream's `torch.where(mask, real, zero)`: each output row is a copy
    /// of one of the two input rows, in `rows`' own dtype. It is built as a concatenation of the
    /// two broadcast rows rather than a per-token `where`, which is the same thing because the
    /// target is always the trailing block of a joint layout (`JointLayout::validate`), so the
    /// `t = 0` tokens are exactly the leading `prefix_len`; a geometry whose prefix and target do
    /// not tile the sequence is refused rather than mis-selected. Differentiable in both rows.
    fn select(&self, rows: &Tensor, slot: usize) -> Result<Tensor> {
        let (s, width) = (self.seq_len, self.inner);
        let row = |index: usize| -> Result<Tensor> {
            Ok(rows
                .narrow(0, index, 1)?
                .narrow(1, slot * width, width)?
                .reshape((1, 1, width))?)
        };
        let real = row(0)?;
        if self.t0_tokens == 0 {
            return Ok(real.broadcast_as((1, s, width))?.contiguous()?);
        }
        if self.t0_tokens + self.target_tokens != s {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: the modulation select needs the target block to be the trailing \
                 {} of {s} tokens, but {} leading tokens read the t = 0 row",
                self.target_tokens, self.t0_tokens
            )));
        }
        let zero = row(1)?;
        Ok(Tensor::cat(
            &[
                zero.broadcast_as((1, self.t0_tokens, width))?,
                real.broadcast_as((1, self.target_tokens, width))?,
            ],
            1,
        )?)
    }

    /// The four per-token block modulations from the `[rows, 4·inner]` shared modulation.
    fn modulation(&self, rows: &Tensor) -> Result<Modulation> {
        Ok(Modulation {
            scale1: self.select(rows, 0)?,
            gate1: self.select(rows, 1)?,
            scale2: self.select(rows, 2)?,
            gate2: self.select(rows, 3)?,
        })
    }
}

/// [`QwenImage21Transformer::train_prelude`]'s output: the differentiable state entering block 0
/// and the static [`JointGeometry`].
pub struct JointPrelude {
    /// `[1, S, inner]` — the joint sequence entering block 0.
    pub x: Tensor,
    /// `[rows, 4·inner]` — the shared modulation rows (row 0 the sampled timestep, row 1 `t = 0`
    /// under `causal_condition`).
    pub modulation: Tensor,
    /// `[rows, inner]` — the `norm_out.linear` rows the head modulates with.
    pub out_rows: Tensor,
    /// The static geometry every block and the head read.
    pub geometry: JointGeometry,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ConfigFile;

    /// The joint sequence is long enough at the SHIPPED sizes that the F-003 i32-overflow guard is
    /// load-bearing, so every SDPA call here must carry the budget rather than the un-chunked
    /// `usize::MAX` sentinel.
    ///
    /// Two halves, because either alone rots. The arithmetic half states *why* — at the 1:1 2048²
    /// default the unmasked target call's scores exceed `i32::MAX`, which candle's CUDA kernels
    /// index with, so an unguarded pass silently corrupts the tail and returns a wrong image behind
    /// a green exit code. The source half is what actually catches a regression: no fixture in this
    /// crate is within three orders of the budget, so a revert to `usize::MAX` would leave every
    /// parity test green.
    #[test]
    fn the_joint_attention_is_budgeted_because_the_shipped_sizes_overflow_i32() {
        // 1:1 2048²: 2·(2048/32) = 128 latent tokens per side.
        let target_tokens = (2 * (2048 / 32)) * (2 * (2048 / 32));
        assert_eq!(target_tokens, 16_384);
        let cfg = TransformerConfig::production();
        // The target call attends over the whole joint sequence; the prompt only lengthens it.
        let scores = cfg.num_attention_heads * target_tokens * target_tokens;
        assert!(
            scores > i32::MAX as usize,
            "{scores} scores elements must exceed i32::MAX ({}) for the guard to matter",
            i32::MAX
        );
        assert!(
            scores > candle_gen::ATTN_SCORES_BUDGET,
            "{scores} must exceed the budget, so the planner really chunks at the default preset"
        );

        // Only the SHIPPED half of this file: the scan must not count its own assertions, and a
        // `#[cfg(test)]` helper could not affect a render anyway.
        let shipped = include_str!("transformer.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("the file has a shipped half");
        let training_calls = shipped.matches("training_sdpa_budgeted_bhsd(").count();
        let inference_calls = shipped.matches("sdpa_planned_bhsd(").count();
        assert_eq!(training_calls, 1, "one training dispatch");
        assert_eq!(inference_calls, 1, "one inference dispatch");
        // Both SDPA calls forward the caller's budget/plan, and `default_attention_plan()`
        // supplies the F-003 i32-overflow budget constant. This catches `block_causal_attention`
        // hardcoding a budget of its own and ignoring its argument.
        assert_eq!(
            shipped.matches("softmax, budget").count(),
            training_calls,
            "training SDPA call must forward the `budget` parameter"
        );
        assert_eq!(
            shipped.matches("softmax, attention_plan").count(),
            inference_calls,
            "inference SDPA call must forward the `attention_plan` parameter"
        );
        assert!(
            shipped.contains("candle_gen::ATTN_SCORES_BUDGET"),
            "default attention plan must supply the F-003 budget constant"
        );
        // Code only — the prose above names the sentinel to explain why it is wrong.
        assert!(
            !shipped
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .any(|line| line.contains("usize::MAX")),
            "no SDPA call may pass the un-chunked sentinel"
        );
    }

    /// The chunked branch of the guard and the un-chunked one agree **on this crate's call
    /// shapes**, at the real fixture geometry.
    ///
    /// This is the half the arithmetic above cannot assert. The guard splits the query axis and
    /// narrows each per-segment mask with it; a mask that does not narrow consistently (a dropped
    /// head axis, a `[1, 1, 1, Sk]` broadcast standing in for a per-row one) is *self*-consistent
    /// in a single pass and silently wrong once chunked — and on CUDA the target call chunks at
    /// every shipped preset while on the fixtures it never would. So the budget is forced small
    /// here rather than waited for.
    ///
    /// Tolerance 1e-5, not equality: the driver's own docs say a different query-block `M` changes
    /// the GEMM accumulation order, so the two agree to ~1 ULP rather than bitwise (SC-15943 is the
    /// defect a sibling crate hit by asserting `== 0.0` on exactly this difference).
    #[test]
    fn chunked_and_unchunked_attention_agree_at_fixture_scale() {
        use candle_gen::attention::attention_budget_from_usize;

        // The `wide` fixture's geometry: 5 text tokens then a 2x4 target block.
        let layout = JointLayout::text_to_image(5, 2, 4);
        let (s, heads, head_dim) = (layout.total_len(), 4usize, 8usize);
        let dev = Device::Cpu;
        // Deterministic, non-degenerate q/k/v — a constant tensor would make every chunk boundary
        // agree for the wrong reason.
        let fill = |seed: usize| -> Tensor {
            let n = heads * s * head_dim;
            let v: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + seed * 11) % 97) as f32 / 97.0) - 0.5)
                .collect();
            Tensor::from_vec(v, (1, heads, s, head_dim), &dev).unwrap()
        };
        let (q, k, v) = (fill(0), fill(1), fill(2));
        let scale = (head_dim as f64).powf(-0.5);
        let segments = layout.prefix_segments();
        let prefix = layout.prefix_len();

        // A budget of one score element per query row forces the planner to chunk; assert that it
        // really does, so the test cannot pass by never taking the branch it exists to exercise.
        let rows_per_query = heads * s;
        let forced = rows_per_query;
        assert!(
            (attention_budget_from_usize(forced).query_block_rows(rows_per_query as u64, s as u64)
                as usize)
                < s,
            "the forced budget must actually chunk the query axis"
        );
        assert_eq!(
            attention_budget_from_usize(usize::MAX)
                .query_block_rows(rows_per_query as u64, s as u64) as usize,
            s,
            "the sentinel must leave the query axis whole"
        );

        let chunked = block_causal_attention(
            &q,
            &k,
            &v,
            scale,
            &segments,
            prefix,
            &softmax_last_dim,
            forced,
            true,
        )
        .unwrap();
        let single = block_causal_attention(
            &q,
            &k,
            &v,
            scale,
            &segments,
            prefix,
            &softmax_last_dim,
            usize::MAX,
            true,
        )
        .unwrap();
        assert_eq!(chunked.dims(), single.dims());
        let diff = (&chunked - &single)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        eprintln!("chunked_vs_unchunked: max|Δ|={diff:.3e} bound=1.000e-5");
        assert!(
            diff <= 1e-5,
            "the chunked branch diverged from the single pass by {diff:.3e}"
        );
    }

    /// The cached decode's attention call — target queries over `[cached prefix, target]` keys,
    /// no segments — is the prefill's own target call: same rows out, and on the same budgeted
    /// path, where it chunks consistently although its key axis is longer than its query axis.
    ///
    /// At the shipped sizes this call **always** chunks (see the arithmetic test below), and no
    /// fixture would make it, so the budget is forced here. The cached keys are an owned copy of
    /// the prefix rows, as the cache holds them.
    #[test]
    fn the_cached_attention_call_is_the_prefill_target_call_chunked_or_not() {
        use candle_gen::attention::attention_budget_from_usize;

        // Two condition blocks around text, then a 4x6 target — the edit route's shape.
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 5 },
                Segment::Image {
                    height: 2,
                    width: 3,
                },
                Segment::Text { len: 2 },
                Segment::Image {
                    height: 4,
                    width: 6,
                },
            ],
        };
        let (s, heads, head_dim) = (layout.total_len(), 4usize, 8usize);
        let (prefix, target) = (layout.prefix_len(), layout.target_tokens());
        let dev = Device::Cpu;
        let fill = |seed: usize| -> Tensor {
            let n = heads * s * head_dim;
            let v: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + seed * 11) % 97) as f32 / 97.0) - 0.5)
                .collect();
            Tensor::from_vec(v, (1, heads, s, head_dim), &dev).unwrap()
        };
        let (q, k, v) = (fill(0), fill(1), fill(2));
        let scale = (head_dim as f64).powf(-0.5);
        let want = block_causal_attention(
            &q,
            &k,
            &v,
            scale,
            &layout.prefix_segments(),
            prefix,
            &softmax_last_dim,
            usize::MAX,
            true,
        )
        .unwrap()
        .narrow(2, prefix, target)
        .unwrap();

        let rows = |t: &Tensor| t.narrow(2, prefix, target).unwrap().contiguous().unwrap();
        let cached_k = owned_prefix_rows(&k, prefix).unwrap();
        let cached_v = owned_prefix_rows(&v, prefix).unwrap();
        let k_cat = Tensor::cat(&[&cached_k, &rows(&k)], 2).unwrap();
        let v_cat = Tensor::cat(&[&cached_v, &rows(&v)], 2).unwrap();
        let rows_per_query = heads * s;
        let forced = rows_per_query;
        assert!(
            (attention_budget_from_usize(forced)
                .query_block_rows(rows_per_query as u64, target as u64) as usize)
                < target,
            "the forced budget must actually chunk the cached call's query axis"
        );
        for (label, budget) in [("single pass", usize::MAX), ("chunked", forced)] {
            let got = block_causal_attention(
                &rows(&q),
                &k_cat,
                &v_cat,
                scale,
                &[],
                0,
                &softmax_last_dim,
                budget,
                true,
            )
            .unwrap();
            assert_eq!(got.dims(), want.dims(), "{label}");
            let diff = (&got - &want)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            eprintln!("cached call vs prefill target rows ({label}): max|Δ|={diff:.3e}");
            assert!(
                diff <= 1e-5,
                "{label}: the cached call diverged from the prefill's target rows by {diff:.3e}"
            );
        }
    }

    /// Every tensor the cached path adds stays inside candle's CUDA index widths at the worst
    /// shipped request — the largest-area preset with ten references — **because** its attention
    /// is on the budgeted path; unbudgeted, its scores alone are ~14× `i32::MAX`.
    ///
    /// candle's CUDA kernels index elements with `i32` (softmax, elementwise, matmul) and launch
    /// with a `u32` element count (`LaunchConfig::for_num_elems`, the strided copy behind `cat`
    /// and `force_contiguous`). The numbers below are the element counts of each op the cached
    /// step and the extract's capture add; the source half of
    /// `the_joint_attention_is_budgeted_because_the_shipped_sizes_overflow_i32` is what pins the
    /// cached call to the budget.
    #[test]
    fn the_cached_path_stays_inside_cuda_index_widths_at_the_ten_reference_boundary() {
        use candle_gen::attention::attention_budget_from_usize;

        let cfg = TransformerConfig::production();
        let geometry = crate::memory_strategy::admission_geometry();
        let target = geometry.max_target_image_tokens as usize;
        let joint = geometry.max_joint_tokens as usize;
        let prefix = joint - target;
        assert_eq!((target, prefix, joint), (16_800, 41_216, 58_016));
        let (heads, head_dim) = (cfg.num_attention_heads, cfg.attention_head_dim);
        let i32_max = i32::MAX as usize;

        // The cached step's one attention call: target queries over prefix + target keys.
        let scores = heads * target * joint;
        assert!(
            scores > 14 * i32_max && scores > u32::MAX as usize,
            "{scores} unbudgeted score elements must overflow both index widths"
        );
        let rows_per_query = heads * joint;
        let block = attention_budget_from_usize(candle_gen::ATTN_SCORES_BUDGET)
            .query_block_rows(rows_per_query as u64, target as u64) as usize;
        assert!(
            (1..target).contains(&block),
            "the cached call must chunk at this size (block {block} of {target} rows)"
        );
        // One chunk's scores / probs (`matmul`, `· scale`, `softmax_last_dim`).
        assert!(block * rows_per_query <= candle_gen::ATTN_SCORES_BUDGET);
        assert!(candle_gen::ATTN_SCORES_BUDGET < i32_max);

        // `cat([cached, target], 2)` and the `kᵀ` / `v` the SDPA makes contiguous: one full-length
        // K or V. The capture's `narrow → force_contiguous` reads from a tensor of the same size
        // and writes the prefix rows. The cached step's modulation rows are `[1, target, inner]`.
        for (what, elements) in [
            ("a full-length K or V", heads * joint * head_dim),
            ("one cached prefix K or V", heads * prefix * head_dim),
            ("the per-token modulation", target * cfg.inner_dim()),
        ] {
            assert!(
                elements < i32_max,
                "{what} has {elements} elements, past i32::MAX"
            );
        }
    }

    /// The committed miniature DiT (the MLX twin's tiny snapshot), f32 on CPU.
    fn tiny_dit() -> QwenImage21Transformer {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let cfg = TransformerConfig::from_json_file(&root.join("transformer/config.json")).unwrap();
        let vb = candle_gen::loader::component_vb(
            &root,
            "transformer",
            DType::F32,
            &Device::Cpu,
            "select",
        )
        .unwrap();
        QwenImage21Transformer::new(&cfg, vb).unwrap()
    }

    /// Text, two reference blocks and a non-square target — and the prelude the prefill forward
    /// (`run_joint`, `run_joint_extract`) and the trainer's checkpointed pieces all start from.
    fn edit_prelude(dit: &QwenImage21Transformer) -> (JointLayout, JointPrelude) {
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 3 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Text { len: 1 },
                Segment::Image {
                    height: 2,
                    width: 4,
                },
                Segment::Text { len: 4 },
                Segment::Image {
                    height: 2,
                    width: 6,
                },
            ],
        };
        let c = dit.config();
        let fill = |tokens: usize, width: usize, seed: usize| -> Tensor {
            let v: Vec<f32> = (0..tokens * width)
                .map(|i| (((i * 31 + seed * 17) % 89) as f32 / 89.0) - 0.5)
                .collect();
            Tensor::from_vec(v, (1, tokens, width), &Device::Cpu).unwrap()
        };
        let text = fill(8, c.context_in_dim, 1);
        let images = [
            fill(4, c.in_channels, 2),
            fill(8, c.in_channels, 3),
            fill(12, c.in_channels, 4),
        ];
        let refs: Vec<&Tensor> = images.iter().collect();
        let prelude = dit.train_prelude_joint(&text, &refs, 0.6, &layout).unwrap();
        (layout, prelude)
    }

    fn f32_bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Two modulation rows (`[2, slots·inner]`) on which `zero + (real − zero)` visibly rounds in
    /// f32 — a large `t = 0` entry absorbs a small sampled one.
    fn rounding_rows(slots: usize, inner: usize) -> Tensor {
        let real: Vec<f32> = (0..slots * inner).map(|i| 0.1 + i as f32 * 0.013).collect();
        let zero: Vec<f32> = (0..slots * inner)
            .map(|i| if i % 2 == 0 { 1.0e9 } else { -3.7e4 })
            .collect();
        Tensor::from_vec([real, zero].concat(), (2, slots * inner), &Device::Cpu).unwrap()
    }

    /// The prefill's per-token modulation is an **exact** select — upstream's `torch.where`: every
    /// prefix token receives the `t = 0` row and every target token the sampled-timestep row, bit
    /// for bit, in all four block modulation slots and in the `norm_out` select. Asked of the
    /// tensors the blocks and the head are handed (`JointGeometry::modulation` / `select` on the
    /// prelude's own geometry), on the model's own rows and on rows where a blend
    /// `zero + (real − zero)·mask` rounds, in f32 and in **bf16** — the dtype production runs on
    /// CUDA/Metal, where that blend was off by percents and which no forward on this lane reaches
    /// (the select needs no matmul, so it does run in bf16 on CPU).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_prefill_selects_each_modulation_row_exactly() {
        let dit = tiny_dit();
        let (layout, prelude) = edit_prelude(&dit);
        let inner = dit.config().inner_dim();
        let geometry = &prelude.geometry;
        let (prefix, total) = (layout.prefix_len(), layout.total_len());
        assert_eq!((prefix, total, geometry.seq_len()), (20, 32, 32));
        // The mask upstream selects with: exactly the trailing target block.
        assert_eq!(
            layout.target_mask(),
            (0..total).map(|i| i >= prefix).collect::<Vec<_>>()
        );

        // `rows` → per-token `[1, S, inner]` must be row 1 on the prefix and row 0 on the target.
        let check = |what: &str, selected: &Tensor, rows: &Tensor, slot: usize| {
            assert_eq!(selected.dims(), &[1, total, inner], "{what}");
            assert_eq!(
                selected.dtype(),
                rows.dtype(),
                "{what}: the rows' own dtype"
            );
            let row = |index: usize| {
                f32_bits(
                    &rows
                        .narrow(0, index, 1)
                        .unwrap()
                        .narrow(1, slot * inner, inner)
                        .unwrap(),
                )
            };
            let (sampled, t0) = (row(0), row(1));
            assert_ne!(sampled, t0, "{what}: the two rows must differ");
            let got = f32_bits(selected);
            for token in 0..total {
                let want = if token < prefix { &t0 } else { &sampled };
                assert_eq!(
                    &got[token * inner..(token + 1) * inner],
                    &want[..],
                    "{what}: token {token} ({})",
                    if token < prefix { "prefix" } else { "target" }
                );
            }
        };
        for dtype in [DType::F32, DType::BF16] {
            for (name, modulation, out_rows) in [
                (
                    "model rows",
                    prelude.modulation.to_dtype(dtype).unwrap(),
                    prelude.out_rows.to_dtype(dtype).unwrap(),
                ),
                (
                    "rounding rows",
                    rounding_rows(4, inner).to_dtype(dtype).unwrap(),
                    rounding_rows(1, inner).to_dtype(dtype).unwrap(),
                ),
            ] {
                let m = geometry.modulation(&modulation).unwrap();
                for (slot, selected) in [&m.scale1, &m.gate1, &m.scale2, &m.gate2]
                    .into_iter()
                    .enumerate()
                {
                    check(
                        &format!("{dtype:?} {name} slot {slot}"),
                        selected,
                        &modulation,
                        slot,
                    );
                }
                check(
                    &format!("{dtype:?} {name} norm_out"),
                    &geometry.select(&out_rows, 0).unwrap(),
                    &out_rows,
                    0,
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::the_prefill_selects_each_modulation_row_exactly");
    }

    /// The select is correct only because the `t = 0` tokens are the leading prefix and the target
    /// the trailing block. A geometry in which the two do not tile the sequence is refused, not
    /// mis-selected.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_geometry_whose_target_is_not_the_trailing_block_is_refused() {
        let dit = tiny_dit();
        let (_, prelude) = edit_prelude(&dit);
        let mut geometry = prelude.geometry;
        geometry.t0_tokens -= 1;
        let err = geometry
            .select(&prelude.out_rows, 0)
            .expect_err("19 t = 0 tokens + 12 target tokens do not tile 32");
        assert_eq!(
            err.to_string(),
            "qwen_image_2_1: the modulation select needs the target block to be the trailing 12 \
             of 32 tokens, but 19 leading tokens read the t = 0 row"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::a_geometry_whose_target_is_not_the_trailing_block_is_refused");
    }

    /// The select stays differentiable in **both** rows: a loss over the selected rows sends each
    /// row exactly the gradient its tokens carry — the sampled row the target tokens', the `t = 0`
    /// row the prefix tokens' — and nothing to the other slots. Analytic, so the comparison is to
    /// f32 summation error.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_select_passes_each_rows_gradient_to_its_own_tokens() {
        let dit = tiny_dit();
        let (layout, prelude) = edit_prelude(&dit);
        let inner = dit.config().inner_dim();
        let (prefix, total) = (layout.prefix_len(), layout.total_len());
        let rows = candle_core::Var::from_tensor(&prelude.modulation).unwrap();
        let weights: Vec<f32> = (0..total * inner)
            .map(|i| (((i * 13) % 41) as f32 / 41.0) - 0.4)
            .collect();
        let w = Tensor::from_vec(weights.clone(), (1, total, inner), &Device::Cpu).unwrap();
        let slot = 2usize;
        let loss = (prelude.geometry.select(rows.as_tensor(), slot).unwrap() * &w)
            .unwrap()
            .sum_all()
            .unwrap();
        let grads = loss.backward().unwrap();
        let grad = grads
            .get(rows.as_tensor())
            .expect("the select must reach its rows")
            .to_vec2::<f32>()
            .unwrap();
        let column_sum = |tokens: std::ops::Range<usize>, channel: usize| -> f32 {
            tokens.map(|t| weights[t * inner + channel]).sum()
        };
        let mut reached = [false; 2];
        for (row, tokens) in [(0usize, prefix..total), (1, 0..prefix)] {
            for (column, got) in grad[row].iter().enumerate() {
                let want = if column / inner == slot {
                    column_sum(tokens.clone(), column % inner)
                } else {
                    0.0
                };
                reached[row] |= want.abs() > 0.1;
                assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "row {row} column {column}: gradient {got} vs {want}"
                );
            }
        }
        assert_eq!(reached, [true; 2], "both rows carry a real gradient");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::the_select_passes_each_rows_gradient_to_its_own_tokens");
    }

    /// End to end through the trainer's checkpoint pieces: a loss on the velocity reaches the
    /// shared modulation rows through `train_block`'s modulation input — the sampled row **and**
    /// the `t = 0` row — and the `norm_out` rows through `train_head`, and those gradients are the
    /// function's: each matches a central finite difference along a fixed direction. The
    /// modulation rows are checked **one at a time** (the direction zeroed on the other row), so a
    /// backward error confined to the `t = 0` row cannot hide behind the sampled row's larger
    /// derivative.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_trainer_pieces_backpropagate_through_the_selected_rows() {
        use candle_core::Var;

        let dit = tiny_dit();
        let (_, prelude) = edit_prelude(&dit);
        let velocity = |modulation: &Tensor, out_rows: &Tensor| -> Tensor {
            let mut x = prelude.x.clone();
            for index in 0..dit.num_blocks() {
                x = dit
                    .train_block(index, &x, modulation, &prelude.geometry)
                    .unwrap();
            }
            dit.train_head(&x, out_rows, &prelude.geometry).unwrap()
        };
        let probe = |v: &Tensor| -> Tensor {
            let n = v.elem_count();
            let w: Vec<f32> = (0..n)
                .map(|i| (((i * 7) % 23) as f32 / 23.0) - 0.45)
                .collect();
            (v * Tensor::from_vec(w, v.dims(), &Device::Cpu).unwrap())
                .unwrap()
                .sum_all()
                .unwrap()
        };
        let direction = |like: &Tensor, seed: usize| -> Tensor {
            let n = like.elem_count();
            let d: Vec<f32> = (0..n)
                .map(|i| (((i * 29 + seed) % 53) as f32 / 53.0) - 0.5)
                .collect();
            Tensor::from_vec(d, like.dims(), &Device::Cpu).unwrap()
        };
        let modulation = Var::from_tensor(&prelude.modulation).unwrap();
        let out_rows = Var::from_tensor(&prelude.out_rows).unwrap();
        let loss = probe(&velocity(modulation.as_tensor(), out_rows.as_tensor()));
        let grads = loss.backward().unwrap();
        let scalar = |t: &Tensor| t.to_scalar::<f32>().unwrap();
        let abs_sum = |t: &Tensor| scalar(&t.abs().unwrap().sum_all().unwrap());

        let g_mod = grads
            .get(modulation.as_tensor())
            .expect("the modulation rows must receive a gradient");
        for (row, name) in [(0usize, "sampled"), (1, "t = 0")] {
            let mass = abs_sum(&g_mod.narrow(0, row, 1).unwrap());
            assert!(
                mass > 1e-3,
                "the {name} modulation row received no gradient ({mass:e})"
            );
        }
        let g_out = grads
            .get(out_rows.as_tensor())
            .expect("the norm_out rows must receive a gradient");
        assert!(abs_sum(&g_out.narrow(0, 0, 1).unwrap()) > 1e-3);

        let eps = 1e-2f64;
        // A direction confined to one row of a two-row tensor.
        let only_row = |like: &Tensor, seed: usize, row: usize| -> Tensor {
            let keep: Vec<f32> = (0..2).map(|r| if r == row { 1.0 } else { 0.0 }).collect();
            direction(like, seed)
                .broadcast_mul(&Tensor::from_vec(keep, (2, 1), &Device::Cpu).unwrap())
                .unwrap()
        };
        for (name, grad, base, d) in [
            (
                "modulation sampled row",
                g_mod,
                &prelude.modulation,
                only_row(&prelude.modulation, 3, 0),
            ),
            (
                "modulation t = 0 row",
                g_mod,
                &prelude.modulation,
                only_row(&prelude.modulation, 3, 1),
            ),
            (
                "norm_out",
                g_out,
                &prelude.out_rows,
                direction(&prelude.out_rows, 5),
            ),
        ] {
            let analytic = scalar(&(grad * &d).unwrap().sum_all().unwrap());
            let at = |sign: f64| -> f32 {
                let moved = (base + (&d * (sign * eps)).unwrap()).unwrap();
                let v = if name == "norm_out" {
                    velocity(&prelude.modulation, &moved)
                } else {
                    velocity(&moved, &prelude.out_rows)
                };
                scalar(&probe(&v))
            };
            let numeric = (at(1.0) - at(-1.0)) / (2.0 * eps as f32);
            let rel = (analytic - numeric).abs() / numeric.abs().max(1e-6);
            eprintln!(
                "{name}: analytic {analytic:.6e} finite-difference {numeric:.6e} rel {rel:.2e}"
            );
            assert!(
                numeric.abs() > 1e-3,
                "{name}: the direction must move the loss"
            );
            // f32 forward: across steps 3e-3 … 2e-2 the finite difference itself wanders by
            // 1e-4 … 7e-4 relative (round-off against truncation), so the gate sits ~7× above
            // that. A row whose gradient is missing or mis-scaled is off by 1e-1 … 1.
            assert!(
                rel <= 5e-3,
                "{name}: gradient {analytic:e} vs finite difference {numeric:e} ({rel:.2e})"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::the_trainer_pieces_backpropagate_through_the_selected_rows");
    }

    /// The modulation a cached step's target tokens receive is the sampled-timestep row **bit for
    /// bit** — upstream's `torch.where`, the MLX twin's `broadcast_to`. The rows here are chosen so
    /// that the blend the prefill used until sc-25904 (see UPSTREAM.md, History),
    /// `zero + (real − zero)·1`, visibly rounds in f32 (a large `t = 0` entry absorbs a small
    /// sampled one) — the error an all-ones mask through that blend would have put on every
    /// target token, percent-level in the released checkpoint's bf16.
    #[test]
    fn a_cached_step_reads_the_sampled_modulation_row_exactly() {
        let dev = Device::Cpu;
        let (inner, tokens, slots) = (4usize, 3usize, 4usize);
        // Row 0 = sampled timestep, row 1 = `t = 0`.
        let real: Vec<f32> = (0..slots * inner).map(|i| 0.1 + i as f32 * 0.013).collect();
        let zero: Vec<f32> = (0..slots * inner)
            .map(|i| if i % 2 == 0 { 1.0e9 } else { -3.7e4 })
            .collect();
        let rows =
            Tensor::from_vec([real.clone(), zero].concat(), (2, slots * inner), &dev).unwrap();
        let table = Tensor::zeros((tokens, 2), DType::F32, &dev).unwrap();
        let cache = PrefixKvCache {
            layers: Vec::new(),
            target_cos: table.clone(),
            target_sin: table,
            prefix_len: 5,
            target_tokens: tokens,
        };
        let geometry = cache.target_geometry(inner);
        assert_eq!(geometry.seq_len(), tokens);
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        for slot in 0..slots {
            let got = geometry.select(&rows, slot).unwrap();
            assert_eq!(got.dims(), &[1, tokens, inner]);
            let want: Vec<u32> = (0..tokens)
                .flat_map(|_| real[slot * inner..(slot + 1) * inner].iter())
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                bits(&got),
                want,
                "slot {slot}: every target token must read the sampled row unchanged"
            );
        }
        let m = geometry.modulation(&rows).unwrap();
        assert_eq!(
            bits(&m.gate2.narrow(1, 0, 1).unwrap()),
            real[3 * inner..]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    /// The cache holds its entries in the tensor's own dtype — the compute dtype, bf16 on a GPU
    /// backend — not an f32 upcast, and prepending one to a bf16 target K/V stays bf16. (candle's
    /// CPU backend has no bf16 matmul, so no forward here can run in bf16; the copy and the `cat`
    /// can.)
    #[test]
    fn a_cache_entry_keeps_the_compute_dtype() {
        let dev = Device::Cpu;
        let fill = |tokens: usize| -> Tensor {
            let v: Vec<f32> = (0..2 * tokens * 8).map(|i| i as f32 * 0.25 - 3.0).collect();
            Tensor::from_vec(v, (1, 2, tokens, 8), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let full = fill(6);
        let owned = owned_prefix_rows(&full, 2).unwrap();
        assert_eq!(owned.dtype(), DType::BF16);
        assert_eq!(owned.dims(), &[1, 2, 2, 8]);
        assert_eq!(
            owned
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            full.narrow(2, 0, 2)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
        let joined = Tensor::cat(&[&owned, &fill(4)], 2).unwrap();
        assert_eq!(joined.dtype(), DType::BF16);
        assert_eq!(joined.dims(), &[1, 2, 6, 8]);
    }

    /// A multi-image layout emits one DISTINCT trace key per image block.
    ///
    /// The edit path appends condition-image segments; keying them all `img_in` would give a
    /// duplicate-keyed trace, and every consumer that counts or looks up stages by name — starting
    /// with `transformer_parity.rs`'s stage-count assertion — would quietly stop meaning anything
    /// rather than fail.
    #[test]
    fn every_image_segment_gets_its_own_trace_key() {
        let shipped = include_str!("transformer.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("the file has a shipped half");
        assert!(
            shipped.contains("trace.push(format!(\"img_in_{image_cursor}\"), &projected)?;"),
            "the image projection must be traced under a per-segment key"
        );
        assert!(
            !shipped.contains("trace.push(\"img_in\""),
            "no image segment may push the un-indexed `img_in` key"
        );
    }

    #[test]
    fn t2i_layout_positions_follow_upstream_rope() {
        // text 3, target 2x4: text positions 0,1,2 on every axis; image frame 3, height in
        // range(-1, 1), width in range(-2, 2), row-major.
        let layout = JointLayout::text_to_image(3, 2, 4);
        let ids = layout.position_ids();
        assert_eq!(ids.len(), 11);
        assert_eq!(&ids[..3], &[[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(ids[3], [3, -1, -2]);
        assert_eq!(ids[6], [3, -1, 1]);
        assert_eq!(ids[7], [3, 0, -2]);
        assert_eq!(ids[10], [3, 0, 1]);
        assert_eq!(layout.prefix_len(), 3);
        assert_eq!(layout.target_tokens(), 8);
        assert_eq!(layout.prefix_segments(), vec![(0, 3, true)]);
        let mask = layout.target_mask();
        assert!(!mask[2] && mask[3] && mask[10]);
    }

    #[test]
    fn condition_image_blocks_keep_their_own_segments() {
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 2 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Text { len: 1 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
            ],
        };
        assert_eq!(
            layout.prefix_segments(),
            vec![(0, 2, true), (2, 6, false), (6, 7, true)]
        );
        let ids = layout.position_ids();
        // After the first block the shared position advanced by max(2, 2) = 2 → the trailing text
        // token sits at 4 and the target block freezes its frame axis at 5.
        assert_eq!(ids[6], [4, 4, 4]);
        assert_eq!(ids[7], [5, -1, -1]);
    }

    #[test]
    fn block_causal_attention_pag_preserves_prefix_and_uses_v_for_target() {
        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 3 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Image {
                    height: 2,
                    width: 3,
                },
            ],
        };
        let (s, heads, hd) = (layout.total_len(), 2usize, 4usize);
        let (prefix, target) = (layout.prefix_len(), layout.target_tokens());
        let dev = Device::Cpu;
        let mk = |seed: usize| {
            let n = heads * s * hd;
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 29 + seed * 13) % 83) as f32 / 83.0) - 0.5)
                .collect();
            Tensor::from_vec(vals, (1, heads, s, hd), &dev).unwrap()
        };
        let (q, k, v) = (mk(0), mk(1), mk(2));
        let scale = (hd as f64).powf(-0.5);
        let unperturbed = block_causal_attention_pag(
            &q,
            &k,
            &v,
            scale,
            &layout.prefix_segments(),
            prefix,
            &candle_nn::ops::softmax_last_dim,
            AttentionPlan::UNBOUNDED,
            false,
            false,
        )
        .unwrap();
        let perturbed = block_causal_attention_pag(
            &q,
            &k,
            &v,
            scale,
            &layout.prefix_segments(),
            prefix,
            &candle_nn::ops::softmax_last_dim,
            AttentionPlan::UNBOUNDED,
            false,
            true,
        )
        .unwrap();
        assert_eq!(perturbed.dims(), unperturbed.dims());

        // Prefix [0..prefix] (Text + RefImage) must stay identical.
        let p_diff = (&perturbed.narrow(2, 0, prefix).unwrap()
            - &unperturbed.narrow(2, 0, prefix).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(p_diff, 0.0, "prefix rows must be preserved under PAG");

        // Target [prefix..] must equal raw V_target.
        let t_diff = (&perturbed.narrow(2, prefix, target).unwrap()
            - &v.narrow(2, prefix, target).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(t_diff, 0.0, "target rows must equal V_target under PAG");
    }

    #[allow(clippy::too_many_arguments)]
    fn block_causal_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f64,
        prefix_segments: &[(usize, usize, bool)],
        prefix_len: usize,
        softmax: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>,
        budget: usize,
        training: bool,
    ) -> Result<Tensor> {
        let plan =
            AttentionPlan::budgeted(candle_gen::attention::attention_budget_from_usize(budget));
        block_causal_attention_pag(
            q,
            k,
            v,
            scale,
            prefix_segments,
            prefix_len,
            softmax,
            plan,
            training,
            false,
        )
    }

    /// Tiny synthetic numerical parity test (SW-7438 / OPT-11): verifies that combining
    /// block-causal chunked attention (forcing multiple query chunks across causal text segments,
    /// bidirectional reference image segments, target rows, and cached decode) with 1-block and
    /// 2-block streaming through `CandleBlockStack` matches the resident unbounded transformer
    /// within tight f32 tolerance across T2I, multi-segment edit, and prefix-KV-cached decode.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_block_stream_and_chunked_attention_parity() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let cfg = TransformerConfig::from_json_file(&root.join("transformer/config.json")).unwrap();
        let resident = tiny_dit();
        let vb = candle_gen::loader::component_vb(
            &root,
            "transformer",
            DType::F32,
            &Device::Cpu,
            "opt11_stream",
        )
        .unwrap();
        let streamed = QwenImage21Transformer::new_block_streamed(&cfg, vb).unwrap();
        assert!(!resident.is_block_streamed());
        assert!(streamed.is_block_streamed());
        assert_eq!(resident.num_blocks(), streamed.num_blocks());

        let layout = JointLayout {
            segments: vec![
                Segment::Text { len: 5 },
                Segment::Image {
                    height: 2,
                    width: 2,
                },
                Segment::Text { len: 3 },
                Segment::Image {
                    height: 2,
                    width: 3,
                },
            ],
        };
        let mk = |dims: &[usize], seed: usize| -> Tensor {
            let n: usize = dims.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 / 101.0) - 0.5)
                .collect();
            Tensor::from_vec(vals, dims, &Device::Cpu).unwrap()
        };
        let text = mk(&[1, 8, cfg.context_in_dim], 1);
        let ref_img = mk(&[1, 4, cfg.in_channels], 2);
        let target = mk(&[1, 6, cfg.in_channels], 3);
        let images = [&ref_img, &target];
        let cancel = CancelFlag::default();

        // Tight score budget forces multiple query-row chunks across text, ref, target, and cached.
        let tight_plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(32, false))
            .with_cancel(&cancel);

        let want_prefill = resident
            .forward_joint(&text, &images, 0.625, &layout)
            .unwrap();

        for window in [1usize, 2] {
            candle_gen::attention::chunk_probe::reset();
            let got_prefill = streamed
                .run_joint_pag_planned(
                    &text,
                    &images,
                    0.625,
                    &layout,
                    Ops::Fused,
                    None,
                    tight_plan,
                    Some(window),
                    &cancel,
                    Trace(None),
                )
                .unwrap();
            assert!(
                candle_gen::attention::chunk_probe::max_chunk_count() > 1,
                "tight attention budget must exercise multi-chunk block-causal SDPA (window={window})"
            );
            let max_diff = (&want_prefill - &got_prefill)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                max_diff < 1e-5,
                "prefill resident vs optimized (window={window}) max_diff={max_diff}"
            );
        }

        // Prefix KV cache extract + cached decode parity under streamed window=1 + chunked attn.
        let (want_ext, want_cache) = resident
            .forward_joint_extract(&text, &images, 0.75, &layout)
            .unwrap();
        let target_step2 = mk(&[1, 6, cfg.in_channels], 9);
        let want_cached = resident
            .forward_joint_cached(&target_step2, 0.25, &want_cache)
            .unwrap();

        candle_gen::attention::chunk_probe::reset();
        let (got_ext, got_cache, _) = streamed
            .extract_counted_planned(&text, &images, 0.75, &layout, tight_plan, Some(1), &cancel)
            .unwrap();
        let ext_diff = (&want_ext - &got_ext)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(ext_diff < 1e-5, "extract max_diff={ext_diff}");

        candle_gen::attention::chunk_probe::reset();
        let (got_cached, _) = streamed
            .cached_counted_pag_planned(
                &target_step2,
                0.25,
                &got_cache,
                None,
                tight_plan,
                Some(1),
                &cancel,
            )
            .unwrap();
        assert!(
            candle_gen::attention::chunk_probe::max_chunk_count() > 1,
            "tight attention budget must exercise multi-chunk cached decode SDPA"
        );
        let cached_diff = (&want_cached - &got_cached)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(cached_diff < 1e-5, "cached decode max_diff={cached_diff}");

        // Cancellation mid-streamed-forward surfaces typed Error::Canceled.
        let canceled = CancelFlag::default();
        canceled.cancel();
        let err = streamed
            .run_joint_pag_planned(
                &text,
                &images,
                0.5,
                &layout,
                Ops::Fused,
                None,
                AttentionPlan::budgeted(AttentionBudget::from_score_elements(32, false))
                    .with_cancel(&canceled),
                Some(1),
                &canceled,
                Trace(None),
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::Canceled),
            "expected Error::Canceled, got {err:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_block_stream_and_chunked_attention_parity");
    }
}

/// SW-6129: the block and `norm_out` scale-only sites are the shared fused AdaLN.
#[cfg(test)]
mod adaln_route_tests {
    use super::*;

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let mut s = seed | 1;
        let v: Vec<f32> = (0..dims.iter().product::<usize>())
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

    /// Qwen-Image-2.1 width (3072): `x [1, 48, D]` and a per-token `[1, 48, D]` scale.
    fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor) {
        let d = 3072;
        let x = values(&[1, 48, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let scale = values(&[1, 48, d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        (x, scale)
    }

    /// `ln_scale_residual` equals `scale_residual(layer_norm(x))`, with the modulation in `x`'s
    /// dtype (fused route) and in f32 (kept chain).
    #[test]
    fn fused_scale_only_site_matches_the_former_chain() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, scale) = operands(dtype, &Device::Cpu);
            for scale in [scale.clone(), scale.to_dtype(DType::F32).unwrap()] {
                let got = ln_scale_residual(&x, 1e-6, &scale).unwrap();
                let want = scale_residual(&layer_norm(&x, 1e-6).unwrap(), &scale).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{dtype:?} scale {:?}",
                    scale.dtype()
                );
            }
        }
    }

    /// CUDA bf16: the site takes the fused AdaLN and is bit-identical to the same call with the
    /// kernel switch off.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 1;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x, scale) = operands(DType::BF16, &dev);
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let on = ln_scale_residual(&x, 1e-6, &scale).unwrap();
        let c_on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((c_on.fused, c_on.reference_total()), (CALLS, 0), "{c_on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let off = ln_scale_residual(&x, 1e-6, &scale).unwrap();
        let c_off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(c_off.reference_for("disabled"), CALLS, "{c_off}");
        ADALN_PATH.set_enabled(Some(true));
        let (a, b) = (bits(&on), bits(&off));
        let mismatches = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!("qwen-image-2-1 adaln (bf16, D=3072): {mismatches} of {} differ; on {c_on}, off {c_off}", a.len());
        assert_eq!(mismatches, 0);
    }
}
