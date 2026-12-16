//! The Qwen-Image **dual-stream MMDiT** (60 blocks). Port of `mlx-gen-qwen-image`'s `transformer/`,
//! run in candle bf16 (the native checkpoint dtype; ~41 GB).
//!
//! Shape anchors: `inner_dim = 3072` (24 heads × 128), `in_channels = 64`, `out_channels = 16`,
//! `joint_attention_dim = 3584`. Conditioning is **timestep-only** (no text pooling). Each block runs
//! both an image and a text stream with per-stream AdaLN modulation (`img_mod`/`txt_mod` → 2 sets of
//! shift/scale/gate), a JOINT attention over the **`[txt, img]`** sequence (text first) with
//! interleaved 3-axis RoPE (see [`crate::rope`]), and a GELU-tanh FFN per stream.
//!
//! Parity-load-bearing: all LayerNorms are affine-free, eps 1e-6; q/k RMSNorm is per-head (128-dim),
//! eps 1e-6; the top-level `txt_norm` is a standard RMSNorm applied before `txt_in`; `norm_out.linear`
//! is loaded **bias-less** (the checkpoint bias is ignored); the timestep proj scales by ×1000 inside
//! the sinusoid; all the other Linears are **biased**.

use candle_gen::attention::{attend_nag, AttnInputs, AttnPolicy};
use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationPolicy, BlockStackConfig, BlockStackLayout,
    BranchKind, BranchSet, CandleBlockStack, NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Result, Tensor, D};
use candle_gen::candle_layers::attention::AttentionOp;
use candle_gen::candle_nn::{ops::softmax_last_dim, rms_norm, Module, RmsNorm, VarBuilder};
use candle_gen::conditioning::{
    BoundaryRebuildSupport, ConditioningModuleSpec, ControlNetResidualInjector,
    ControlResidualSchedule, ReferenceConcatMode,
};
use candle_gen::gen_core::attention::{AttnPerturbation, PagSpan};
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::quant::PackedWeightSidecars;
use std::sync::Arc;

use crate::config::TransformerConfig;
use crate::quant::QLinear;
use crate::rope::{apply_rope, QwenRope, RopeCache};
use candle_gen::modulate::{adaln_chain, AdaLnChain};

const EPS: f64 = 1e-6;

fn plan_from_budget(budget: usize) -> AttentionPlan<'static> {
    AttentionPlan::budgeted(AttentionBudget::from_score_elements(
        if budget == usize::MAX {
            u64::MAX
        } else {
            budget as u64
        },
        false,
    ))
}

fn into_candle_core<T>(result: candle_gen::Result<T>) -> Result<T> {
    result.map_err(|error| match error {
        candle_gen::CandleError::Candle(error) => error,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    })
}

fn streamed_linear_detect(
    in_dim: usize,
    out_dim: usize,
    vb: &VarBuilder,
    base: &str,
    bias: bool,
    gs: usize,
    sidecars: Option<(&PackedWeightSidecars, &str)>,
) -> Result<QLinear> {
    let Some((sidecars, prefix)) = sidecars else {
        return QLinear::linear_detect_gs(in_dim, out_dim, vb, base, bias, gs);
    };
    if !vb.contains_tensor(&format!("{base}.scales")) {
        return QLinear::linear_detect_gs(in_dim, out_dim, vb, base, bias, gs);
    }
    let sidecar_base = format!("{prefix}.{base}");
    if !sidecars.contains(&sidecar_base) {
        candle_gen::candle_core::bail!(
            "qwen-image streamed packed projection `{sidecar_base}` has no prepared device-format sidecar"
        );
    }
    let dense_bias = if bias {
        Some(vb.get(out_dim, &format!("{base}.bias"))?)
    } else {
        None
    };
    let qtensor = sidecars.load(&sidecar_base, vb.device())?;
    let packed = candle_gen::quant::QLinear::from_qtensor_dequant(Arc::new(qtensor), dense_bias);
    Ok(QLinear::from_packed(packed, in_dim, out_dim))
}

/// The affine-free LayerNorm over the last axis (computed in f32, cast back) followed by
/// `(1 + scale)·LN(x) + shift` — the shared fused AdaLN over that composable chain (SW-6129,
/// [`AdaLnChain::layer`]): one launch on CUDA, bit-identical to the `mean_keepdim` / `sqr` /
/// `sqrt` / `broadcast_div` chain + modulate the blocks and `NormOut` ran, that chain elsewhere.
fn layer_norm_modulate(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    adaln_chain(x, &AdaLnChain::layer(EPS), scale, shift)
}

/// Split a `[B, 3·inner]` modulation chunk into `(shift, scale, gate)`, each `[B, 1, inner]`.
fn chunk3(m: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let inner = m.dim(D::Minus1)? / 3;
    let shift = m.narrow(D::Minus1, 0, inner)?.unsqueeze(1)?;
    let scale = m.narrow(D::Minus1, inner, inner)?.unsqueeze(1)?;
    let gate = m.narrow(D::Minus1, 2 * inner, inner)?.unsqueeze(1)?;
    Ok((shift, scale, gate))
}

/// AdaLN-zero over the block LayerNorm: returns `(LN(x)·(1+scale) + shift, gate)`.
fn modulate(x: &Tensor, m: &Tensor) -> Result<(Tensor, Tensor)> {
    let (shift, scale, gate) = chunk3(m)?;
    Ok((layer_norm_modulate(x, &scale, &shift)?, gate))
}

/// One `[1, seq, inner]` modulation slot of a doubled `[real_t ; zero_t]` chunk `m` (`[2, 3·inner]`):
/// per token the real-`t` row where `blend == 0` and the `t 0` row where `blend == 1`, blended as
/// `real + (zero − real)·blend` (bit-equivalent for a 0/1 index) — the diffusers `_modulate(index)`
/// row selection.
fn zero_cond_slot(m: &Tensor, slot: usize, inner: usize, blend: &Tensor) -> Result<Tensor> {
    let real = m
        .narrow(0, 0, 1)?
        .narrow(D::Minus1, slot * inner, inner)?
        .unsqueeze(1)?; // [1,1,inner]
    let zero = m
        .narrow(0, 1, 1)?
        .narrow(D::Minus1, slot * inner, inner)?
        .unsqueeze(1)?; // [1,1,inner]
    real.broadcast_add(&zero.broadcast_sub(&real)?.broadcast_mul(blend)?) // [1, seq, inner]
}

/// `modulate` (over the block LayerNorm of `x`) with optional per-token timestep selection (`zero_cond_t`, Qwen-Image-Edit-2511). With
/// `index = None` this is exactly [`modulate`]. With `index = Some` the `m` chunk carries a doubled
/// batch `[real_t ; zero_t]` (`[2, 3·inner]`); each image token picks the real-`t` half where
/// `index == 0` (noise) and the `t 0` half where `index == 1` (conditioning) — the diffusers
/// `_modulate(index)`. Blended via `real + (zero − real)·index` (bit-equivalent for a 0/1 index).
fn modulate_sel(x: &Tensor, m: &Tensor, index: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
    let Some(index) = index else {
        return modulate(x, m);
    };
    let inner = m.dim(D::Minus1)? / 3;
    let blend = index.unsqueeze(2)?.to_dtype(m.dtype())?; // [1, seq, 1]
    let shift = zero_cond_slot(m, 0, inner, &blend)?;
    let scale = zero_cond_slot(m, 1, inner, &blend)?;
    let gate = zero_cond_slot(m, 2, inner, &blend)?;
    // Per-token `[1, seq, inner]` modulation rows: still the one fused launch.
    Ok((layer_norm_modulate(x, &scale, &shift)?, gate))
}

/// `x + gate·y`.
fn gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    candle_gen::adaln::gated(x, gate, y)
}

/// Sinusoidal timestep embedding `[1, dim]` from the raw sigma — the ×1000 scale is applied inside
/// the argument (diffusers `timestep · 1000`); `[cos | sin]`, base 10000.
fn timestep_embedding(t: f32, dim: usize, device: &Device) -> Result<Tensor> {
    candle_gen::timestep::sinusoidal_timestep_embedding(t, dim, 1000.0, device)
}

/// SDPA over `[B,H,S,D]` q/k/v → `[B, S, H·D]`. scale = `head_dim^-0.5`. Delegates to the shared
/// i32-overflow-safe [`candle_gen::sdpa_budgeted_bhsd`] (sc-9570), which chunks over the query rows once
/// the `[B,H,Sq,Sk]` scores tensor would exceed [`candle_gen::ATTN_SCORES_BUDGET`] (the candle CUDA
/// i32-index limit). The Qwen MMDiT runs ONE joint attention over the `[txt, noise(, ref)]` sequence
/// (24 heads); the dual-latent edit path grows fastest and at ≳1280² trips the guard. The
/// `softmax_last_dim` closure keeps the exact fused softmax; each query row's softmax is independent, so
/// the chunked result is *mathematically* equal to the single pass — not bitwise equal, since narrowing
/// the query axis changes the GEMM `M` and so may change the f32 accumulation order (SC-15943). This
/// crate does the head-merge here.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    plan: AttentionPlan<'_>,
) -> candle_gen::Result<Tensor> {
    let scale = (head_dim as f64).powf(-0.5);
    let o = candle_gen::sdpa_planned_bhsd(q, k, v, scale, None, softmax_last_dim, plan)?; // [B,H,S,D]
    Ok(candle_gen::qkv::merge_heads(&o)?)
}

/// Reshape `[B,S,inner]` → `[B,H,S,head_dim]`, applying per-head RMSNorm (over head_dim) for q/k.
fn to_heads(x: &Tensor, heads: usize, head_dim: usize, norm: Option<&RmsNorm>) -> Result<Tensor> {
    let x = candle_gen::qkv::split_heads(x, heads, head_dim)?;
    let x = match norm {
        Some(n) => n.forward(&x)?,
        None => x,
    };
    candle_gen::qkv::transpose_heads(&x)?.contiguous()
}

/// How one block's joint attention runs.
#[derive(Clone, Copy)]
enum JointGuidance<'a> {
    Ordinary,
    /// Perturbed-attention guidance: the first `target_tokens` image rows (the noise latent) bypass
    /// to their values through the shared op; text and reference rows attend normally.
    Pag {
        target_tokens: usize,
    },
    /// Normalized attention guidance: the text stream carries `[positive; negative]` rows, the
    /// first `positive_rows` of them positive.
    Nag {
        nag: AttnNag<'a>,
        positive_rows: usize,
    },
}

/// The negative caption that normalized attention guidance steers away from, for one forward.
#[derive(Clone, Copy)]
pub struct NagText<'a> {
    /// Negative caption embeds `[B, N, joint_attention_dim]`, encoded like the positive caption.
    pub negative: &'a Tensor,
    /// Active, resolved NAG settings.
    pub config: &'a candle_gen::gen_core::NagConfig,
}

/// Embedded caption rows with the RoPE tables of one forward.
struct PreparedText {
    encoder: Tensor,
    img_cos: Tensor,
    img_sin: Tensor,
    txt_cos: Tensor,
    txt_sin: Tensor,
    positive_rows: usize,
    negative_rows: usize,
}

/// Rotated `[B, H, S, D]` heads of the text and image streams.
struct JointHeads<'a> {
    tq: &'a Tensor,
    tk: &'a Tensor,
    tv: &'a Tensor,
    ik: &'a Tensor,
    iv: &'a Tensor,
}

/// PAG joint attention over `[txt, noise, refs]` in one shared call: text and reference rows
/// (`ref_q`, edit only) attend over every key, while the noise rows take their values. The noise
/// queries are never projected, so `q` is `[txt, refs]` and the span omits its queries
/// ([`PagSpan::without_span_queries`]). Returns `(txt_o, img_o)` as `[B, S, H·D]`.
fn joint_pag_attention(
    heads: &JointHeads<'_>,
    ref_q: Option<&Tensor>,
    target_tokens: usize,
    plan: AttentionPlan<'_>,
) -> candle_gen::Result<(Tensor, Tensor)> {
    let txt_seq = heads.tq.dim(2)?;
    let k_all = Tensor::cat(&[heads.tk, heads.ik], 2)?;
    let v_all = Tensor::cat(&[heads.tv, heads.iv], 2)?;
    let q = match ref_q {
        Some(rq) => Tensor::cat(&[heads.tq, rq], 2)?,
        None => heads.tq.clone(),
    };
    candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
    let o = AttentionOp::attend(
        AttnInputs::new(&q, &k_all, &v_all),
        AttnPolicy::dense()
            .with_plan(plan)
            .with_perturbation(AttnPerturbation::PagSpan(
                PagSpan::new(txt_seq, target_tokens, txt_seq).without_span_queries(),
            )),
    )?;
    let o = candle_gen::qkv::merge_heads(&o)?; // [B, txt + noise + refs, h·hd]
    let txt_o = o.narrow(1, 0, txt_seq)?.contiguous()?;
    let img_o = o.narrow(1, txt_seq, o.dim(1)? - txt_seq)?.contiguous()?;
    Ok((txt_o, img_o))
}

/// Roles of the packed joint rows `[positive text, noise, refs, negative text]`.
fn nag_joint_layout(
    positive: usize,
    target: usize,
    shared: usize,
    negative: usize,
) -> candle_gen::Result<NagLayout> {
    Ok(NagLayout::joint([
        NagSpan::positive(positive),
        NagSpan::target(target),
        NagSpan::shared(shared),
        NagSpan::negative(negative),
    ])?)
}

/// NAG joint attention: packs `[positive text, image, negative text]`, attends through the shared
/// op and splits back. The text stream's rows are `[positive; negative]`. Returns
/// `(txt_o, img_o)` as `[B, S, H·D]`.
fn joint_nag_attention(
    heads: &JointHeads<'_>,
    iq: &Tensor,
    positive_rows: usize,
    nag: AttnNag<'_>,
    plan: AttentionPlan<'_>,
) -> candle_gen::Result<(Tensor, Tensor)> {
    let txt_seq = heads.tq.dim(2)?;
    let img_seq = iq.dim(2)?;
    let negative_rows = txt_seq.checked_sub(positive_rows).ok_or_else(|| {
        candle_gen::CandleError::Msg(format!(
            "qwen-image NAG: {positive_rows} positive rows exceed {txt_seq} text rows"
        ))
    })?;
    let pack = |text: &Tensor, image: &Tensor| -> candle_gen::Result<Tensor> {
        Ok(Tensor::cat(
            &[
                &text.narrow(2, 0, positive_rows)?,
                image,
                &text.narrow(2, positive_rows, negative_rows)?,
            ],
            2,
        )?)
    };
    let q = pack(heads.tq, iq)?;
    let k = pack(heads.tk, heads.ik)?;
    let v = pack(heads.tv, heads.iv)?;
    let o = attend_nag(
        "qwen-image",
        AttnInputs::new(&q, &k, &v).with_nag(nag),
        AttnPolicy::dense().with_plan(plan),
    )?;
    let o = candle_gen::qkv::merge_heads(&o)?;
    let txt_o = Tensor::cat(
        &[
            &o.narrow(1, 0, positive_rows)?,
            &o.narrow(1, positive_rows + img_seq, negative_rows)?,
        ],
        1,
    )?;
    let img_o = o.narrow(1, positive_rows, img_seq)?.contiguous()?;
    Ok((txt_o, img_o))
}

struct TimeEmbed {
    linear_1: QLinear,
    linear_2: QLinear,
    channels: usize,
}

impl TimeEmbed {
    fn new(cfg: &TransformerConfig, vb: VarBuilder, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        let te = vb.pp("timestep_embedder");
        Ok(Self {
            linear_1: QLinear::linear_detect_gs(
                cfg.timestep_channels,
                inner,
                &te,
                "linear_1",
                true,
                gs,
            )?,
            linear_2: QLinear::linear_detect_gs(inner, inner, &te, "linear_2", true, gs)?,
            channels: cfg.timestep_channels,
        })
    }

    fn forward(&self, sigma: f32, device: &Device, dtype: DType) -> Result<Tensor> {
        let emb = timestep_embedding(sigma, self.channels, device)?.to_dtype(dtype)?;
        let h = self.linear_1.forward(&emb)?.silu()?;
        self.linear_2.forward(&h)
    }

    /// Visit the two timestep-embedder projections (`{prefix}.timestep_embedder.linear_{1,2}`) — not
    /// adapted by the Lightning distill, but part of the general adaptable surface (sc-11091).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(
            &format!("{prefix}.timestep_embedder.linear_1"),
            &mut self.linear_1,
        )?;
        f(
            &format!("{prefix}.timestep_embedder.linear_2"),
            &mut self.linear_2,
        )?;
        Ok(())
    }
}

/// GELU-tanh feed-forward (`net.0.proj → gelu → net.2`).
struct FeedForward {
    proj_in: QLinear,
    proj_out: QLinear,
}

impl FeedForward {
    fn new_with_sidecars(
        inner: usize,
        hidden: usize,
        vb: VarBuilder,
        gs: usize,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        Ok(Self {
            // `net.0.proj` and `net.2` nest under the ff base — pass the full dotted base so the
            // `.scales`/`.biases` siblings survive the key remap (never `.pp()` past a scales sibling).
            proj_in: streamed_linear_detect(inner, hidden, &vb, "net.0.proj", true, gs, sidecars)?,
            proj_out: streamed_linear_detect(hidden, inner, &vb, "net.2", true, gs, sidecars)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.proj_out.forward(&self.proj_in.forward(x)?.gelu()?)
    }

    /// Visit the two feed-forward projections (`{prefix}.net.0.proj`, `{prefix}.net.2`) — the diffusers
    /// keys the Lightning distill's stream-MLP LoRA targets (sc-11091).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.net.0.proj"), &mut self.proj_in)?;
        f(&format!("{prefix}.net.2"), &mut self.proj_out)?;
        Ok(())
    }
}

struct JointAttention {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    add_q: QLinear,
    add_k: QLinear,
    add_v: QLinear,
    to_add_out: QLinear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    norm_added_q: RmsNorm,
    norm_added_k: RmsNorm,
    heads: usize,
    head_dim: usize,
}

impl JointAttention {
    fn new_with_sidecars(
        cfg: &TransformerConfig,
        vb: VarBuilder,
        gs: usize,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        let hd = cfg.head_dim;
        let lin = |base: &str| streamed_linear_detect(inner, inner, &vb, base, true, gs, sidecars);
        Ok(Self {
            to_q: lin("to_q")?,
            to_k: lin("to_k")?,
            to_v: lin("to_v")?,
            // `to_out` nests at `to_out.0` — the full base keeps the `.scales`/`.biases` siblings.
            to_out: lin("to_out.0")?,
            add_q: lin("add_q_proj")?,
            add_k: lin("add_k_proj")?,
            add_v: lin("add_v_proj")?,
            to_add_out: lin("to_add_out")?,
            norm_q: rms_norm(hd, EPS, vb.pp("norm_q"))?,
            norm_k: rms_norm(hd, EPS, vb.pp("norm_k"))?,
            norm_added_q: rms_norm(hd, EPS, vb.pp("norm_added_q"))?,
            norm_added_k: rms_norm(hd, EPS, vb.pp("norm_added_k"))?,
            heads: cfg.num_heads,
            head_dim: hd,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_guided(
        &self,
        img: &Tensor,
        txt: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
        plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        let (h, hd) = (self.heads, self.head_dim);
        let img_seq = img.dim(1)?;
        let txt_seq = txt.dim(1)?;

        let ik = apply_rope(
            &to_heads(&self.to_k.forward(img)?, h, hd, Some(&self.norm_k))?,
            img_cos,
            img_sin,
        )?;
        let iv = to_heads(&self.to_v.forward(img)?, h, hd, None)?;
        let tq = apply_rope(
            &to_heads(&self.add_q.forward(txt)?, h, hd, Some(&self.norm_added_q))?,
            txt_cos,
            txt_sin,
        )?;
        let tk = apply_rope(
            &to_heads(&self.add_k.forward(txt)?, h, hd, Some(&self.norm_added_k))?,
            txt_cos,
            txt_sin,
        )?;
        let tv = to_heads(&self.add_v.forward(txt)?, h, hd, None)?;

        if let JointGuidance::Pag { target_tokens } = guidance {
            if target_tokens == 0 || target_tokens > img_seq {
                return Err(candle_gen::CandleError::Msg(format!(
                    "qwen-image PAG: target_tokens ({target_tokens}) must lie in 1..={img_seq}"
                )));
            }
            // Reference rows (edit) are not perturbed: they attend normally in a second call.
            let ref_q = if target_tokens < img_seq {
                let ref_len = img_seq - target_tokens;
                let ref_img = img.narrow(1, target_tokens, ref_len)?.contiguous()?;
                let ref_cos = img_cos.narrow(0, target_tokens, ref_len)?;
                let ref_sin = img_sin.narrow(0, target_tokens, ref_len)?;
                Some(apply_rope(
                    &to_heads(&self.to_q.forward(&ref_img)?, h, hd, Some(&self.norm_q))?,
                    &ref_cos,
                    &ref_sin,
                )?)
            } else {
                None
            };
            let (txt_o, img_o) = joint_pag_attention(
                &JointHeads {
                    tq: &tq,
                    tk: &tk,
                    tv: &tv,
                    ik: &ik,
                    iv: &iv,
                },
                ref_q.as_ref(),
                target_tokens,
                plan,
            )?;
            return Ok((
                self.to_out.forward(&img_o)?,
                self.to_add_out.forward(&txt_o)?,
            ));
        }

        let iq = apply_rope(
            &to_heads(&self.to_q.forward(img)?, h, hd, Some(&self.norm_q))?,
            img_cos,
            img_sin,
        )?;

        if let JointGuidance::Nag { nag, positive_rows } = guidance {
            let (txt_o, img_o) = joint_nag_attention(
                &JointHeads {
                    tq: &tq,
                    tk: &tk,
                    tv: &tv,
                    ik: &ik,
                    iv: &iv,
                },
                &iq,
                positive_rows,
                nag,
                plan,
            )?;
            return Ok((
                self.to_out.forward(&img_o)?,
                self.to_add_out.forward(&txt_o)?,
            ));
        }

        // Joint over the sequence, text first.
        let img_heads = candle_gen::qkv::QkvHeads {
            q: iq,
            k: ik,
            v: iv,
        };
        let txt_heads = candle_gen::qkv::QkvHeads {
            q: tq,
            k: tk,
            v: tv,
        };
        let joint = candle_gen::qkv::StreamOrder::TextFirst.join(&img_heads, &txt_heads)?;
        // Chunk the joint attention over query rows when the [B,H,Sq,Sk] scores tensor would exceed the
        // candle CUDA i32-index limit (long edit/joint sequences >~1024²); numerically identical to a
        // single pass, and a no-op single pass for the txt2img / control sizes (sc-6217).
        let o = attention(&joint.q, &joint.k, &joint.v, hd, plan)?; // [B, seq, h·hd]
        let seq = o.dim(1)?;
        let txt_o = o.narrow(1, 0, txt_seq)?.contiguous()?;
        let img_o = o.narrow(1, txt_seq, seq - txt_seq)?.contiguous()?;
        Ok((
            self.to_out.forward(&img_o)?,
            self.to_add_out.forward(&txt_o)?,
        ))
    }

    /// Visit every adaptable joint-attention projection (`{prefix}.{to_q,to_k,to_v,to_out.0,
    /// add_q_proj,add_k_proj,add_v_proj,to_add_out}`) — the diffusers key each maps to, so a resolved
    /// LoRA factor routes 1:1 (sc-11091). The RMSNorms are not `Linear` and are never adapted.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.to_q"), &mut self.to_q)?;
        f(&format!("{prefix}.to_k"), &mut self.to_k)?;
        f(&format!("{prefix}.to_v"), &mut self.to_v)?;
        f(&format!("{prefix}.to_out.0"), &mut self.to_out)?;
        f(&format!("{prefix}.add_q_proj"), &mut self.add_q)?;
        f(&format!("{prefix}.add_k_proj"), &mut self.add_k)?;
        f(&format!("{prefix}.add_v_proj"), &mut self.add_v)?;
        f(&format!("{prefix}.to_add_out"), &mut self.to_add_out)?;
        Ok(())
    }
}

struct Block {
    img_mod: QLinear,
    txt_mod: QLinear,
    attn: JointAttention,
    img_ff: FeedForward,
    txt_ff: FeedForward,
}

impl Block {
    fn new(cfg: &TransformerConfig, vb: VarBuilder, gs: usize) -> Result<Self> {
        Self::new_with_sidecars(cfg, vb, gs, None)
    }

    fn new_streamed(
        cfg: &TransformerConfig,
        vb: VarBuilder,
        gs: usize,
        sidecars: &PackedWeightSidecars,
        block_index: usize,
    ) -> Result<Self> {
        let prefix = format!("transformer_blocks.{block_index}");
        Self::new_with_sidecars(cfg, vb, gs, Some((sidecars, &prefix)))
    }

    fn new_with_sidecars(
        cfg: &TransformerConfig,
        vb: VarBuilder,
        gs: usize,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        let ff_hidden = inner * 4;
        Ok(Self {
            // `img_mod`/`txt_mod` nest the projection at `.1` — pass the full dotted base.
            img_mod: streamed_linear_detect(
                inner,
                6 * inner,
                &vb,
                "img_mod.1",
                true,
                gs,
                sidecars,
            )?,
            txt_mod: streamed_linear_detect(
                inner,
                6 * inner,
                &vb,
                "txt_mod.1",
                true,
                gs,
                sidecars,
            )?,
            attn: JointAttention::new_with_sidecars(
                cfg,
                vb.pp("attn"),
                gs,
                sidecars
                    .map(|(cache, prefix)| (cache, format!("{prefix}.attn")))
                    .as_ref()
                    .map(|(cache, prefix)| (*cache, prefix.as_str())),
            )?,
            img_ff: FeedForward::new_with_sidecars(
                inner,
                ff_hidden,
                vb.pp("img_mlp"),
                gs,
                sidecars
                    .map(|(cache, prefix)| (cache, format!("{prefix}.img_mlp")))
                    .as_ref()
                    .map(|(cache, prefix)| (*cache, prefix.as_str())),
            )?,
            txt_ff: FeedForward::new_with_sidecars(
                inner,
                ff_hidden,
                vb.pp("txt_mlp"),
                gs,
                sidecars
                    .map(|(cache, prefix)| (cache, format!("{prefix}.txt_mlp")))
                    .as_ref()
                    .map(|(cache, prefix)| (*cache, prefix.as_str())),
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        temb: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
        // `Some` only on the Qwen-Image-Edit-2511 `zero_cond_t` path: then `temb` is the doubled
        // `[real_t ; zero_t]` and the image stream selects modulation per token (0 = noise, 1 = cond).
        modulate_index: Option<&Tensor>,
        plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        self.forward_guided(
            hidden,
            encoder,
            temb,
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            modulate_index,
            plan,
            JointGuidance::Ordinary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_guided(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        temb: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
        modulate_index: Option<&Tensor>,
        plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        let act = temb.silu()?; // [1, inner] (or [2, inner] under zero_cond_t)
        let img_mod = self.img_mod.forward(&act)?; // [1 or 2, 6·inner]
                                                   // The text stream always uses the real-timestep modulation (row 0 under zero_cond_t).
        let txt_act = match modulate_index {
            Some(_) => act.narrow(0, 0, 1)?,
            None => act.clone(),
        };
        let txt_mod = self.txt_mod.forward(&txt_act)?; // [1, 6·inner]
        let half = img_mod.dim(D::Minus1)? / 2;
        let (im0, im1) = (
            img_mod.narrow(D::Minus1, 0, half)?,
            img_mod.narrow(D::Minus1, half, half)?,
        );
        let (tm0, tm1) = (
            txt_mod.narrow(D::Minus1, 0, half)?,
            txt_mod.narrow(D::Minus1, half, half)?,
        );

        // attention path
        let (img_n, img_g1) = modulate_sel(hidden, &im0, modulate_index)?;
        let (txt_n, txt_g1) = modulate(encoder, &tm0)?;
        let (img_attn, txt_attn) = self.attn.forward_guided(
            &img_n, &txt_n, img_cos, img_sin, txt_cos, txt_sin, plan, guidance,
        )?;
        let hidden = gated(hidden, &img_g1, &img_attn)?;
        let encoder = gated(encoder, &txt_g1, &txt_attn)?;

        // feed-forward path
        let (img_n2, img_g2) = modulate_sel(&hidden, &im1, modulate_index)?;
        let hidden = gated(&hidden, &img_g2, &self.img_ff.forward(&img_n2)?)?;
        let (txt_n2, txt_g2) = modulate(&encoder, &tm1)?;
        let encoder = gated(&encoder, &txt_g2, &self.txt_ff.forward(&txt_n2)?)?;

        Ok((encoder, hidden))
    }

    fn adaptable_shapes(cfg: &TransformerConfig) -> [(&'static str, (usize, usize)); 14] {
        let inner = cfg.inner_dim();
        let ff_hidden = inner * 4;
        [
            ("img_mod.1", (6 * inner, inner)),
            ("txt_mod.1", (6 * inner, inner)),
            ("attn.to_q", (inner, inner)),
            ("attn.to_k", (inner, inner)),
            ("attn.to_v", (inner, inner)),
            ("attn.to_out.0", (inner, inner)),
            ("attn.add_q_proj", (inner, inner)),
            ("attn.add_k_proj", (inner, inner)),
            ("attn.add_v_proj", (inner, inner)),
            ("attn.to_add_out", (inner, inner)),
            ("img_mlp.net.0.proj", (ff_hidden, inner)),
            ("img_mlp.net.2", (inner, ff_hidden)),
            ("txt_mlp.net.0.proj", (ff_hidden, inner)),
            ("txt_mlp.net.2", (inner, ff_hidden)),
        ]
    }

    /// Visit every adaptable projection in this block under `{prefix}` (`transformer_blocks.{i}`): the
    /// two AdaLN modulation projections (`img_mod.1` / `txt_mod.1`), the joint attention, and the two
    /// stream MLPs — the full per-block adaptable surface (sc-11091). The Lightning distill adapts the
    /// attention + MLP set (12/block); user LoRAs may also target the mod projections.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.img_mod.1"), &mut self.img_mod)?;
        f(&format!("{prefix}.txt_mod.1"), &mut self.txt_mod)?;
        self.attn
            .visit_adaptable_mut(&format!("{prefix}.attn"), f)?;
        self.img_ff
            .visit_adaptable_mut(&format!("{prefix}.img_mlp"), f)?;
        self.txt_ff
            .visit_adaptable_mut(&format!("{prefix}.txt_mlp"), f)?;
        Ok(())
    }
}

/// AdaLayerNorm-Continuous output head: `silu(temb) → linear (bias-less) → (scale, shift)`, then
/// `(1+scale)·LN(x) + shift`.
struct NormOut {
    linear: QLinear,
}

impl NormOut {
    fn new(cfg: &TransformerConfig, vb: VarBuilder, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        // The checkpoint ships a bias, but the fork loads this bias-less (packed-detect bias-less too).
        Ok(Self {
            linear: QLinear::linear_detect_gs(inner, 2 * inner, &vb, "linear", false, gs)?,
        })
    }

    fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let p = self.linear.forward(&temb.silu()?)?;
        let inner = p.dim(D::Minus1)? / 2;
        let scale = p.narrow(D::Minus1, 0, inner)?.unsqueeze(1)?;
        let shift = p.narrow(D::Minus1, inner, inner)?.unsqueeze(1)?;
        layer_norm_modulate(x, &scale, &shift)
    }

    /// Visit the output-head projection (`{prefix}.linear`) (sc-11091).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.linear"), &mut self.linear)
    }
}

/// The Qwen-Image MMDiT.
pub struct QwenTransformer {
    img_in: QLinear,
    txt_norm: RmsNorm,
    txt_in: QLinear,
    time_embed: TimeEmbed,
    blocks: TransformerBlocks,
    norm_out: NormOut,
    proj_out: QLinear,
    rope: QwenRope,
    rope_cache: RopeCache,
    device: Device,
    dtype: DType,
}

/// Deferred per-block additive adapter residual attached when a streamed block materializes
/// (`SW-7439` / OPT-12, unlocking `qwen_image_edit_2511_lightning` and runtime LoRAs on R4).
pub(crate) enum StreamedBlockResidual {
    Lora { a: Tensor, b: Tensor, scale: f64 },
    Lokr(candle_gen::quant::LokrFactors),
}

/// Pre-validated per-block adapter residuals indexed by `(block_index, canonical_path)`.
#[derive(Default)]
pub(crate) struct StreamedBlockAdapters {
    by_block: std::collections::BTreeMap<
        usize,
        std::collections::BTreeMap<String, Vec<StreamedBlockResidual>>,
    >,
}

impl StreamedBlockAdapters {
    pub(crate) fn push(
        &mut self,
        block_index: usize,
        path: String,
        residual: StreamedBlockResidual,
    ) {
        self.by_block
            .entry(block_index)
            .or_default()
            .entry(path)
            .or_default()
            .push(residual);
    }

    fn attach_block(
        &self,
        block_index: usize,
        block: &mut Block,
        device: &Device,
    ) -> candle_gen::Result<()> {
        let Some(entries) = self.by_block.get(&block_index) else {
            return Ok(());
        };
        let prefix = format!("transformer_blocks.{block_index}");
        block.visit_adaptable_mut(&prefix, &mut |path, lin| {
            if let Some(residuals) = entries.get(path) {
                for residual in residuals {
                    match residual {
                        StreamedBlockResidual::Lora { a, b, scale } => {
                            lin.push_lora(a.to_device(device)?, b.to_device(device)?, *scale)
                                .map_err(|error| {
                                    candle_gen::candle_core::Error::Msg(error.to_string())
                                })?;
                        }
                        StreamedBlockResidual::Lokr(factors) => {
                            lin.push_lokr_structured(factors.to_device(device)?)
                                .map_err(|error| {
                                    candle_gen::candle_core::Error::Msg(error.to_string())
                                })?;
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

enum TransformerBlocks {
    Resident(Vec<Block>),
    Streamed {
        weights: VarBuilder<'static>,
        group_size: usize,
        sidecars: Option<Arc<PackedWeightSidecars>>,
        config: TransformerConfig,
        count: usize,
        adapters: Option<Arc<StreamedBlockAdapters>>,
    },
}

impl QwenTransformer {
    /// Build the MMDiT from a `transformer/` VarBuilder at the default MLX group size 64. A **dense**
    /// diffusers snapshot (no `.scales`) loads unchanged; a pre-quantized MLX tier at group 64 loads
    /// packed. Callers that read the packed `group_size` from `transformer/config.json` (a non-64 tier)
    /// use [`Self::new_gs`].
    pub fn new(cfg: &TransformerConfig, vb: VarBuilder<'static>) -> Result<Self> {
        Self::new_gs(cfg, vb, candle_gen::quant::MLX_GROUP_SIZE)
    }

    /// Build the MMDiT at an explicit MLX `group_size` (sc-9415), read from the packed
    /// `transformer/config.json`'s `quantization.group_size` (`SceneWorks/qwen-image-mlx` +
    /// `qwen-image-edit-2511-mlx` ship group 64). Every DiT `Linear` packed-**detects** its `.scales`
    /// sibling and loads straight from the packed parts when present, else the dense path unchanged —
    /// so a dense diffusers snapshot and a q4/q8 packed snapshot both load through this one call. The
    /// only quantized weights in the tier are the DiT projections; the RMSNorm weights stay dense.
    pub fn new_gs(cfg: &TransformerConfig, vb: VarBuilder<'static>, gs: usize) -> Result<Self> {
        Self::new_with_blocks(cfg, vb, gs, false, None)
    }

    pub fn new_block_streamed_gs(
        cfg: &TransformerConfig,
        vb: VarBuilder<'static>,
        gs: usize,
    ) -> Result<Self> {
        Self::new_with_blocks(cfg, vb, gs, true, None)
    }

    pub fn new_block_streamed_with_sidecars_gs(
        cfg: &TransformerConfig,
        vb: VarBuilder<'static>,
        gs: usize,
        sidecars: Arc<PackedWeightSidecars>,
    ) -> Result<Self> {
        Self::new_with_blocks(cfg, vb, gs, true, Some(sidecars))
    }

    fn new_with_blocks(
        cfg: &TransformerConfig,
        vb: VarBuilder<'static>,
        gs: usize,
        stream_blocks: bool,
        sidecars: Option<Arc<PackedWeightSidecars>>,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        let blocks = if stream_blocks {
            TransformerBlocks::Streamed {
                weights: vb.clone(),
                group_size: gs,
                sidecars,
                config: *cfg,
                count: cfg.num_layers,
                adapters: None,
            }
        } else {
            let mut blocks = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                blocks.push(Block::new(cfg, vb.pp("transformer_blocks").pp(i), gs)?);
            }
            TransformerBlocks::Resident(blocks)
        };
        Ok(Self {
            img_in: QLinear::linear_detect_gs(cfg.in_channels, inner, &vb, "img_in", true, gs)?,
            txt_norm: rms_norm(cfg.joint_attention_dim, cfg.eps, vb.pp("txt_norm"))?,
            txt_in: QLinear::linear_detect_gs(
                cfg.joint_attention_dim,
                inner,
                &vb,
                "txt_in",
                true,
                gs,
            )?,
            time_embed: TimeEmbed::new(cfg, vb.pp("time_text_embed"), gs)?,
            blocks,
            norm_out: NormOut::new(cfg, vb.pp("norm_out"), gs)?,
            // proj_out maps to the packed velocity (patch²·out_channels = 64 = in_channels).
            proj_out: QLinear::linear_detect_gs(inner, cfg.in_channels, &vb, "proj_out", true, gs)?,
            rope: QwenRope::new(cfg),
            rope_cache: RopeCache::new(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// Whether the DiT loaded from an MLX-packed tier (probed on `proj_out`, which packs together with
    /// every other DiT projection in a q4/q8 tier). Gates the edit lane's additive-vs-fold adapter route
    /// (sc-11091): a packed base attaches LoRA residuals unmerged; a dense base folds `W += δ`.
    pub fn is_packed(&self) -> bool {
        self.proj_out.is_packed()
    }

    /// The device the DiT weights live on — the forward-time residual factors are read on the CPU and
    /// moved here at install (else the residual matmul is a device mismatch).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Return `(config, block_count)` for streamed block adapter validation.
    pub(crate) fn streamed_block_specs(&self) -> Option<(TransformerConfig, usize)> {
        match &self.blocks {
            TransformerBlocks::Streamed { config, count, .. } => Some((*config, *count)),
            TransformerBlocks::Resident(_) => None,
        }
    }

    /// Return the canonical per-block `(subpath, (out_features, in_features))` surface.
    pub(crate) fn block_adaptable_shapes(
        cfg: &TransformerConfig,
    ) -> [(&'static str, (usize, usize)); 14] {
        Block::adaptable_shapes(cfg)
    }

    /// Visit adaptable non-block projections (`img_in`, `txt_in`, `time_text_embed`, `norm_out`,
    /// `proj_out`) on a streamed transformer.
    pub(crate) fn visit_non_block_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f("img_in", &mut self.img_in)?;
        f("txt_in", &mut self.txt_in)?;
        self.time_embed.visit_adaptable_mut("time_text_embed", f)?;
        self.norm_out.visit_adaptable_mut("norm_out", f)?;
        f("proj_out", &mut self.proj_out)?;
        Ok(())
    }

    /// Attach pre-validated per-block residuals to a streamed transformer so each materialized
    /// block applies them during [`Self::run_blocks`].
    pub(crate) fn set_streamed_block_adapters(
        &mut self,
        block_adapters: Arc<StreamedBlockAdapters>,
    ) -> candle_gen::Result<()> {
        let TransformerBlocks::Streamed { adapters, .. } = &mut self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "qwen-image: set_streamed_block_adapters called on resident transformer".to_owned(),
            ));
        };
        *adapters = Some(block_adapters);
        Ok(())
    }

    /// Walk every adaptable projection, invoking `f(path, &mut QLinear)` once each with the projection's
    /// canonical diffusers dotted path (`img_in`, `txt_in`, `time_text_embed.timestep_embedder.linear_*`,
    /// per-block `transformer_blocks.{i}.*`, `norm_out.linear`, `proj_out`). The additive installer
    /// ([`crate::adapters::install_additive`]) pushes a resolved LoRA/LoKr residual onto each matched
    /// projection (sc-11091).
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f("img_in", &mut self.img_in)?;
        f("txt_in", &mut self.txt_in)?;
        self.time_embed.visit_adaptable_mut("time_text_embed", f)?;
        let TransformerBlocks::Resident(blocks) = &mut self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "qwen-image adapters must be installed before selecting streamed transformer blocks"
                    .to_owned(),
            ));
        };
        for (i, blk) in blocks.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("transformer_blocks.{i}"), f)?;
        }
        self.norm_out.visit_adaptable_mut("norm_out", f)?;
        f("proj_out", &mut self.proj_out)?;
        Ok(())
    }

    fn resident_blocks(&self) -> Result<&[Block]> {
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => Ok(blocks),
            TransformerBlocks::Streamed { .. } => {
                candle_gen::candle_core::bail!(
                    "qwen-image control requires a resident base transformer"
                )
            }
        }
    }

    /// Declarative [`BlockStackLayout`] for Qwen-Image given block count and streamability.
    pub fn block_stack_layout_for(num_blocks: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "qwen_image",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::DoubleStream,
                num_blocks,
            )
            .with_streamable(streamable)
            .with_perturbation(true),
        )
    }

    /// Declarative [`BlockStackLayout`] describing Qwen-Image's dual-stream MMDiT stack
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(
            self.block_count(),
            matches!(self.blocks, TransformerBlocks::Streamed { .. }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks(
        &self,
        hidden: Tensor,
        encoder: Tensor,
        temb: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
        modulate_index: Option<&Tensor>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_perturb: Option<(&[bool], usize)>,
        nag: Option<(AttnNag<'_>, usize)>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        if nag.is_some() && pag_perturb.is_some() {
            return Err(candle_gen::CandleError::Unsupported(
                "qwen-image: NAG cannot be combined with PAG".into(),
            ));
        }
        let block_guidance = |perturbed: bool| match nag {
            Some((nag, positive_rows)) => JointGuidance::Nag { nag, positive_rows },
            None if perturbed => JointGuidance::Pag {
                target_tokens: pag_perturb.map_or(0, |(_, t)| t),
            },
            None => JointGuidance::Ordinary,
        };
        let block_count = self.block_count();
        if let Some((mask, _)) = pag_perturb {
            if mask.len() != block_count {
                return Err(candle_gen::CandleError::Msg(format!(
                    "qwen-image PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    block_count
                )));
            }
        }
        if block_count == 0 {
            return Ok((encoder, hidden));
        }
        let target_tokens = pag_perturb.map_or(0, |(_, t)| t);
        let pag_layers: Vec<u32> = pag_perturb
            .map(|(mask, _)| {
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
                BlockPerturbationPolicy::pag_layers(&pag_layers, target_tokens, BranchSet::PAG),
            );
        }
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => {
                let (out, _) = stack.run_resident(
                    0,
                    blocks,
                    &stack_config,
                    cancel,
                    (encoder, hidden),
                    &mut NoopBlockHooks,
                    |block, (encoder, hidden), _kv, ctx| {
                        block.forward_guided(
                            &hidden,
                            &encoder,
                            temb,
                            img_cos,
                            img_sin,
                            txt_cos,
                            txt_sin,
                            modulate_index,
                            attention_plan,
                            block_guidance(ctx.perturbation.is_active()),
                        )
                    },
                )?;
                Ok(out)
            }
            TransformerBlocks::Streamed {
                weights,
                group_size,
                sidecars,
                config,
                adapters,
                ..
            } => {
                let streamed_cfg = stack_config
                    .with_window(Some(transformer_window))
                    .with_cancel_per_block(true);
                let device = self.device.clone();
                let (out, _) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &streamed_cfg,
                    cancel,
                    (encoder, hidden),
                    &mut NoopBlockHooks,
                    || Ok(weights.clone()),
                    |view, index| {
                        let mut block = match sidecars.as_deref() {
                            Some(sidecars) => Block::new_streamed(
                                config,
                                view.pp("transformer_blocks").pp(index),
                                *group_size,
                                sidecars,
                                index,
                            ),
                            None => Block::new(
                                config,
                                view.pp("transformer_blocks").pp(index),
                                *group_size,
                            ),
                        }
                        .map_err(candle_gen::CandleError::from)?;
                        if let Some(adapters) = adapters.as_deref() {
                            adapters.attach_block(index, &mut block, &device)?;
                        }
                        Ok(block)
                    },
                    |block, (encoder, hidden), _kv, ctx| {
                        block.forward_guided(
                            &hidden,
                            &encoder,
                            temb,
                            img_cos,
                            img_sin,
                            txt_cos,
                            txt_sin,
                            modulate_index,
                            attention_plan,
                            block_guidance(ctx.perturbation.is_active()),
                        )
                    },
                )?;
                Ok(out)
            }
        }
    }

    /// Predict velocity. `hidden_states` `[1, img_seq, 64]`, `encoder_hidden_states`
    /// `[1, txt_seq, 3584]`, `timestep` = raw sigma, `(lat_h, lat_w)` = the packed token grid.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<Tensor> {
        // The plain path is `forward_control` with no residuals — byte-identical (the match below is
        // inert when `residuals = None`), so the txt2img parity path has a single source of truth.
        into_candle_core(self.forward_with_memory(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
            self.block_count().max(1),
            &candle_gen::gen_core::CancelFlag::default(),
        ))
    }

    pub(crate) fn block_count(&self) -> usize {
        match &self.blocks {
            TransformerBlocks::Resident(blocks) => blocks.len(),
            TransformerBlocks::Streamed { count, .. } => *count,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_with_memory_pag(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            attention_plan,
            transformer_window,
            cancel,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_perturb: Option<&[bool]>,
    ) -> candle_gen::Result<Tensor> {
        self.forward_t2i_guided(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            attention_plan,
            transformer_window,
            cancel,
            pag_perturb,
            None,
        )
    }

    /// [`forward_with_memory`](Self::forward_with_memory) under normalized attention guidance
    /// against `nag.negative`, in one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_nag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        nag: NagText<'_>,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_t2i_guided(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            attention_plan,
            transformer_window,
            cancel,
            None,
            Some(nag),
        )
    }

    /// `txt_norm → txt_in` over the caption rows and the RoPE tables of `grids`. With NAG the rows
    /// are `[positive; negative]`; Qwen's text positions start at one origin past the image grids
    /// whatever the caption length, so each caption takes the leading rows of one text table.
    fn prepare_text(
        &self,
        positive: &Tensor,
        negative: Option<&Tensor>,
        grids: &[(usize, usize)],
    ) -> candle_gen::Result<PreparedText> {
        let positive_rows = positive.dim(1)?;
        let negative_rows = negative.map(|n| n.dim(1)).transpose()?.unwrap_or(0);
        let packed;
        let rows = match negative {
            Some(negative) => {
                if negative.dims()[0] != positive.dims()[0] || negative.dtype() != positive.dtype()
                {
                    return Err(candle_gen::CandleError::Msg(format!(
                        "qwen-image NAG: negative caption {:?}/{:?} does not match positive {:?}/{:?}",
                        negative.dims(),
                        negative.dtype(),
                        positive.dims(),
                        positive.dtype()
                    )));
                }
                packed = Tensor::cat(&[positive, negative], 1)?;
                &packed
            }
            None => positive,
        };
        let encoder = __model_proof_output!(self.txt_norm.forward(rows))?;
        let encoder = self.txt_in.forward(&encoder)?;
        let (img_cos, img_sin, txt_cos, txt_sin) = self.rope_cache.tables(
            &self.rope,
            grids,
            positive_rows.max(negative_rows),
            &self.device,
        )?;
        let (txt_cos, txt_sin) = if negative.is_some() {
            let caption_rows = |table: &Tensor| -> candle_gen::Result<Tensor> {
                Ok(Tensor::cat(
                    &[
                        &table.narrow(0, 0, positive_rows)?,
                        &table.narrow(0, 0, negative_rows)?,
                    ],
                    0,
                )?)
            };
            (caption_rows(&txt_cos)?, caption_rows(&txt_sin)?)
        } else {
            (txt_cos, txt_sin)
        };
        Ok(PreparedText {
            encoder,
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            positive_rows,
            negative_rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_t2i_guided(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_perturb: Option<&[bool]>,
        nag: Option<NagText<'_>>,
    ) -> candle_gen::Result<Tensor> {
        crate::observe_component_precision("dit", &self.device, self.dtype);
        let temb = self
            .time_embed
            .forward(timestep, &self.device, self.dtype)?;
        let img_seq = hidden_states.dim(1)?;
        let hidden = self.img_in.forward(hidden_states)?;
        let text = self.prepare_text(
            encoder_hidden_states,
            nag.map(|n| n.negative),
            &[(lat_h, lat_w)],
        )?;
        let layout = nag
            .map(|_| {
                nag_joint_layout(
                    text.positive_rows,
                    lat_h * lat_w,
                    img_seq - lat_h * lat_w,
                    text.negative_rows,
                )
            })
            .transpose()?;
        let nag_arg = nag.zip(layout.as_ref()).map(|(n, layout)| {
            (
                AttnNag {
                    layout,
                    config: n.config,
                },
                text.positive_rows,
            )
        });
        let pag_arg = pag_perturb.map(|mask| (mask, lat_h * lat_w));
        let (_encoder, hidden) = self.run_blocks(
            hidden,
            text.encoder,
            &temb,
            &text.img_cos,
            &text.img_sin,
            &text.txt_cos,
            &text.txt_sin,
            None,
            attention_plan,
            transformer_window,
            cancel,
            pag_arg,
            nag_arg,
        )?;
        let hidden = self.norm_out.forward(&hidden, &temb)?;
        Ok(self.proj_out.forward(&hidden)?)
    }

    /// `forward` with optional ControlNet residual injection (sc-5489): after base block `i` the
    /// residual `residuals[i / interval]` (pre-scaled by `control_scale`) is added to the image stream,
    /// where `interval = ceil(num_blocks / num_residuals)` (60 base blocks, 5 control residuals →
    /// interval 12) — the diffusers `QwenImageTransformer2DModel` `index_block // interval_control`
    /// pattern. `residuals = None` (or empty) is byte-identical to the plain forward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_control(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        residuals: Option<&[Tensor]>,
        control_scale: f32,
    ) -> Result<Tensor> {
        crate::observe_component_precision("dit", &self.device, self.dtype);
        let temb = self
            .time_embed
            .forward(timestep, &self.device, self.dtype)?;
        let hidden = self.img_in.forward(hidden_states)?;
        let encoder = __model_proof_output!(self.txt_norm.forward(encoder_hidden_states))?;
        let encoder = self.txt_in.forward(&encoder)?;

        let txt_seq = encoder.dim(1)?;
        // Step-invariant (fixed grid), so cache the RoPE tables per render (sc-8992).
        let (img_cos, img_sin, txt_cos, txt_sin) =
            self.rope_cache
                .tables(&self.rope, &[(lat_h, lat_w)], txt_seq, &self.device)?;

        // Treat an empty slice as "no control" so the group index can't underflow. Pre-scale the
        // control residuals once and inject via shared CandleBlockStack + ControlNetResidualInjector
        // (`SW-7007` / `SW-7008` / `COMP-5`).
        let blocks = self.resident_blocks()?;
        let mut ctrl_injector = match residuals.filter(|r| !r.is_empty()) {
            Some(res) => ControlNetResidualInjector::pre_scale(
                res,
                ControlResidualSchedule::Interval {
                    num_blocks: blocks.len(),
                    num_residuals: res.len(),
                },
                control_scale,
            )
            .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?,
            None => ControlNetResidualInjector::empty(),
        };

        let (_, hidden) = if blocks.is_empty() {
            (encoder, hidden)
        } else {
            let stack = CandleBlockStack::new(self.block_stack_layout())
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let cancel = candle_gen::gen_core::CancelFlag::default();
            let (out, _) = stack
                .run_resident(
                    0,
                    blocks,
                    &BlockStackConfig::resident_default(),
                    &cancel,
                    (encoder, hidden),
                    &mut ctrl_injector,
                    |block, (encoder, hidden), _kv, _ctx| {
                        block.forward(
                            &hidden,
                            &encoder,
                            &temb,
                            &img_cos,
                            &img_sin,
                            &txt_cos,
                            &txt_sin,
                            None,
                            plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                        )
                    },
                )
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            out
        };

        let hidden = self.norm_out.forward(&hidden, &temb)?;
        self.proj_out.forward(&hidden)
    }

    /// Shared conditioning module specification for Qwen-Image ControlNet-Union (`COMP-5` / `SW-7008`).
    /// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the Candle control denoise loop
    /// executes two-phase `low_res_start`.
    pub fn controlnet_module_spec() -> ConditioningModuleSpec {
        ConditioningModuleSpec::controlnet(
            "qwen_image_controlnet_union",
            BoundaryRebuildSupport::Supported,
        )
    }

    /// Shared conditioning module specification for Qwen-Image-Edit own-geometry reference-token
    /// concatenation (`COMP-5` / `SW-7008`).
    /// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the Candle edit denoise loop
    /// executes two-phase `low_res_start`.
    pub fn edit_ref_concat_module_spec() -> ConditioningModuleSpec {
        ConditioningModuleSpec::reference_concat(
            "qwen_image_edit_ref_concat",
            ReferenceConcatMode::OwnGeometry,
            BoundaryRebuildSupport::Supported,
            vec![
                candle_gen::gen_core::ConditioningKind::Reference,
                candle_gen::gen_core::ConditioningKind::MultiReference,
            ],
        )
    }

    /// Qwen-Image-**Edit** dual-latent forward (sc-5487). `hidden_states` `[1, noise_seq + ref_seq, 64]`
    /// is the noise latents concatenated with the packed reference latents (the caller concatenates and
    /// slices back the noise prefix from the returned velocity); `cond_grids` lists each reference's
    /// `(latent_h, latent_w)` so the 3-axis RoPE spans `[noise] + references` (the grid index drives the
    /// frame axis). `zero_cond_t` (Edit-2511): double the timestep to `[t, 0]` and modulate the
    /// conditioning tokens as clean (t = 0) via the per-token `modulate_index`; `false` (the original
    /// Edit / 2509) runs a single timestep over the whole sequence. Returns the velocity over the
    /// **full** sequence `[1, noise_seq + ref_seq, 64]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_edit(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        cond_grids: &[(usize, usize)],
        zero_cond_t: bool,
    ) -> Result<Tensor> {
        into_candle_core(self.forward_edit_with_memory(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            cond_grids,
            zero_cond_t,
            plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
            self.block_count().max(1),
            &candle_gen::gen_core::CancelFlag::default(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_edit_with_memory(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        cond_grids: &[(usize, usize)],
        zero_cond_t: bool,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_edit_with_memory_pag(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            cond_grids,
            zero_cond_t,
            attention_plan,
            transformer_window,
            cancel,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_edit_with_memory_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        cond_grids: &[(usize, usize)],
        zero_cond_t: bool,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_perturb: Option<&[bool]>,
    ) -> candle_gen::Result<Tensor> {
        self.forward_edit_guided(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            cond_grids,
            zero_cond_t,
            attention_plan,
            transformer_window,
            cancel,
            pag_perturb,
            None,
        )
    }

    /// [`forward_edit_with_memory`](Self::forward_edit_with_memory) under normalized attention
    /// guidance against `nag.negative`, in one pass. Reference rows are context of both branches.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_edit_with_memory_nag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        nag: NagText<'_>,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        cond_grids: &[(usize, usize)],
        zero_cond_t: bool,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_edit_guided(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            cond_grids,
            zero_cond_t,
            attention_plan,
            transformer_window,
            cancel,
            None,
            Some(nag),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_edit_guided(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        cond_grids: &[(usize, usize)],
        zero_cond_t: bool,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_perturb: Option<&[bool]>,
        nag: Option<NagText<'_>>,
    ) -> candle_gen::Result<Tensor> {
        crate::observe_component_precision("dit", &self.device, self.dtype);
        let img_seq = hidden_states.dim(1)?;
        let hidden = self.img_in.forward(hidden_states)?;

        // 3-axis RoPE over the noise grid then each reference grid.
        let mut grids = Vec::with_capacity(1 + cond_grids.len());
        grids.push((lat_h, lat_w));
        grids.extend_from_slice(cond_grids);
        // Step-invariant (fixed noise + reference grids), so cache the RoPE tables per render (sc-8992).
        let PreparedText {
            encoder,
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            positive_rows,
            negative_rows,
        } = self.prepare_text(encoder_hidden_states, nag.map(|n| n.negative), &grids)?;
        let target_rows = lat_h * lat_w;
        let layout = nag
            .map(|_| {
                let shared = img_seq.checked_sub(target_rows).ok_or_else(|| {
                    candle_gen::CandleError::Msg(format!(
                        "qwen-image NAG: {target_rows} noise rows exceed {img_seq} image rows"
                    ))
                })?;
                nag_joint_layout(positive_rows, target_rows, shared, negative_rows)
            })
            .transpose()?;
        let nag_arg = nag.zip(layout.as_ref()).map(|(n, layout)| {
            (
                AttnNag {
                    layout,
                    config: n.config,
                },
                positive_rows,
            )
        });

        // zero_cond_t: double the temb to [real_t ; zero_t] and build the per-token select index.
        let zc = zero_cond_t && !cond_grids.is_empty();
        let temb_real = self
            .time_embed
            .forward(timestep, &self.device, self.dtype)?;
        let (temb, modulate_index) = if zc {
            let temb_zero = self.time_embed.forward(0.0, &self.device, self.dtype)?;
            let temb2 = Tensor::cat(&[&temb_real, &temb_zero], 0)?;
            let idx = build_modulate_index(lat_h * lat_w, cond_grids, img_seq, &self.device)?;
            (temb2, Some(idx))
        } else {
            (temb_real.clone(), None)
        };

        let pag_arg = pag_perturb.map(|mask| (mask, lat_h * lat_w));
        let (_encoder, hidden) = self.run_blocks(
            hidden,
            encoder,
            &temb,
            &img_cos,
            &img_sin,
            &txt_cos,
            &txt_sin,
            modulate_index.as_ref(),
            attention_plan,
            transformer_window,
            cancel,
            pag_arg,
            nag_arg,
        )?;

        // norm_out uses only the real-timestep embedding (the fork's temb[:B]).
        let hidden = self.norm_out.forward(&hidden, &temb_real)?;
        Ok(self.proj_out.forward(&hidden)?)
    }
}

/// The per-token timestep selector for `zero_cond_t` (Qwen-Image-Edit-2511): `0` for the noise latent
/// tokens (`latent_h·latent_w`), `1` for every conditioning-image token (`Σ h·w` over the reference
/// grids). Shape `[1, img_seq]` f32 — diffusers `[[0]*prod(shapes[0]) + [1]*Σ prod(shapes[1:])]`.
fn build_modulate_index(
    noise_len: usize,
    cond_grids: &[(usize, usize)],
    img_seq: usize,
    device: &Device,
) -> Result<Tensor> {
    let cond_len: usize = cond_grids.iter().map(|(h, w)| h * w).sum();
    debug_assert_eq!(
        noise_len + cond_len,
        img_seq,
        "modulate index spans the full image sequence"
    );
    let mut row = vec![0f32; noise_len];
    row.extend(std::iter::repeat_n(1f32, cond_len));
    Tensor::from_vec(row, (1, img_seq), device)
}

/// The Qwen-Image **2512-Fun-Controlnet-Union** VACE control branch (sc-8350) — the candle port of the
/// alibaba-pai `Qwen-Image-2512-Fun-Controlnet-Union` `QwenImageControlTransformer2DModel` (the
/// `VideoX-Fun` VACE family, the same shape as the FLUX.2 / Z-Image Fun-Controlnet-Union branches).
/// This is the sole Qwen control branch; it **replaced** the retired InstantX `QwenImageControlNetModel`
/// shape on the Qwen control path (that dead lane was removed in sc-9868 — MLX twin retired in sc-8267,
/// worker repointed InstantX→2512-Fun in sc-8350).
///
/// Unlike that retired InstantX ControlNet (an independent mini-transformer with a zero-init
/// `controlnet_x_embedder` ADDed onto `img_in(x)`, emitting per-block residuals the base ADDs at a
/// fixed interval), the 2512-Fun branch is **VACE-style**: a `control_img_in` patch embedder
/// (`132 → inner`) feeds a control state `c` threaded through `N` control blocks that reuse the base
/// `Block` math (and the base modulation / RoPE / timestep), seeded at block 0 by
/// `c = before_proj(c) + img_embed`. Each control block emits a hint via a zero-init `after_proj`; the
/// base transformer adds `hints[n]·control_scale` into its image stream **after** the base block at
/// `control_layers[n]` (`[0, 12, 24, 36, 48]` — 5 hints across the 60-layer MMDiT). `control_scale = 0`
/// is byte-identical to the base forward (`+0`).
///
/// The control blocks are the *same* `Block` as the base (identical on-disk keys), so the loader
/// reuses `Block::new`.
pub struct QwenFunControlBranch {
    /// `control_img_in`: 132 → inner. Biased patch embedder for the packed 132-ch control context.
    control_img_in: QLinear,
    /// The `N` control blocks (same math as the base dual-stream block; reuse the base RoPE / temb).
    blocks: Vec<Block>,
    /// Zero-init per-block hint projection (`inner → inner`), one per control block (`after_proj`).
    after_proj: Vec<QLinear>,
    /// Zero-init `before_proj` on control block 0 (`inner → inner`): `c = before_proj(c) + img_embed`.
    before_proj: QLinear,
    /// Base block indices each control hint injects into (`control_layers`); `places[n]` is the base
    /// index for hint `n`.
    places: Vec<usize>,
}

impl QwenFunControlBranch {
    /// Load from the 2512-Fun checkpoint. `control_layers` must contain `0` (`before_proj` lives on
    /// control block 0). Keys: `control_img_in.{weight,bias}`, `control_blocks.{i}.*` (a base block +
    /// `after_proj` for every `i`, plus `before_proj` on `i == 0`).
    pub fn new(
        cfg: &TransformerConfig,
        control_layers: &[usize],
        control_in_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        // Every projection here loads through `QLinear::linear_detect_gs`, which packed-detects
        // per-key: the caller-provided `controlnet` path may be the dense alibaba-pai
        // `Qwen-Image-2512-Fun-Controlnet-Union` checkpoint **or** the shared packed control tier
        // `SceneWorks/qwen-image-2512-fun-controlnet-union` (bf16/q8/q4 — each q4/q8 subdir a single
        // `model.safetensors` of packed `{base}.weight` u32 + `.scales` + `.biases` triples). A dense
        // checkpoint takes the dense path (group size inert); a packed tier packed-detects with **no
        // code change** (sc-9869). The Qwen-Image tiers pack at the MLX default group size 64.
        let gs = candle_gen::quant::MLX_GROUP_SIZE;
        let n = control_layers.len();
        let mut blocks = Vec::with_capacity(n);
        let mut after_proj = Vec::with_capacity(n);
        for i in 0..n {
            let blk = vb.pp("control_blocks").pp(i);
            blocks.push(Block::new(cfg, blk.clone(), gs)?);
            after_proj.push(QLinear::linear_detect_gs(
                inner,
                inner,
                &blk,
                "after_proj",
                true,
                gs,
            )?);
        }
        Ok(Self {
            control_img_in: QLinear::linear_detect_gs(
                control_in_dim,
                inner,
                &vb,
                "control_img_in",
                true,
                gs,
            )?,
            before_proj: QLinear::linear_detect_gs(
                inner,
                inner,
                &vb.pp("control_blocks").pp(0),
                "before_proj",
                true,
                gs,
            )?,
            blocks,
            after_proj,
            places: control_layers.to_vec(),
        })
    }

    /// Number of control hints (= control layers); drives the base injection sites.
    pub fn num_hints(&self) -> usize {
        self.blocks.len()
    }

    /// The hint index injected at base block `idx`, or `None`. Mirrors the fork's
    /// `control_layers_mapping`.
    pub fn hint_index(&self, idx: usize) -> Option<usize> {
        self.places.iter().position(|&p| p == idx)
    }

    /// Run the VACE control stack → the per-block hints (pre-scale), one per control layer. The fork's
    /// `forward_control`: `c = control_img_in(control_context)`; block 0 seeds
    /// `c = before_proj(c) + img_embed`; each control block runs the *base* block math (reusing the base
    /// modulation / RoPE / timestep) and threads its own text stream to the next; `hint[i] =
    /// after_proj(c_after_block_i)`. The threaded text is local to the control stack — only the
    /// image-stream hints leave.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img_embed: &Tensor,
        encoder_embed: &Tensor,
        control_context: &Tensor,
        temb: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
    ) -> Result<Vec<Tensor>> {
        // c = control_img_in(control_context); seed block 0 with `before_proj(c) + img_embed`.
        let c0 = self.control_img_in.forward(control_context)?;
        let mut c = (self.before_proj.forward(&c0)? + img_embed)?;
        let mut encoder = encoder_embed.clone();
        let mut hints = Vec::with_capacity(self.blocks.len());
        for (block, ap) in self.blocks.iter().zip(&self.after_proj) {
            let (e, new_c) = into_candle_core(block.forward(
                &c,
                &encoder,
                temb,
                img_cos,
                img_sin,
                txt_cos,
                txt_sin,
                None,
                plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
            ))?;
            encoder = e;
            // hint[i] = after_proj(c_after_block_i) (zero-init projection; the fork's `c_skip`).
            hints.push(ap.forward(&new_c)?);
            c = new_c;
        }
        Ok(hints)
    }
}

impl QwenTransformer {
    /// [`forward`](Self::forward) with the **2512-Fun-Controlnet-Union** VACE control branch (sc-8350).
    /// Identical to the T2I forward, plus: the control branch's per-block hints are computed once from
    /// the post-embedder image + text streams (reusing the base modulation / RoPE / timestep), and after
    /// base block `control_layers[n]` the hint `hints[n]·control_scale` is added to the image stream —
    /// the fork's `QwenImageControlTransformer2DModel.forward`. `control = None` is **byte-identical** to
    /// the plain forward, as is `control_scale = 0` (the zero-init `after_proj` + `+0` injection).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fun_control(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        control: Option<(&QwenFunControlBranch, &Tensor)>,
        control_scale: f32,
    ) -> Result<Tensor> {
        self.forward_fun_control_pag(
            hidden_states,
            encoder_hidden_states,
            timestep,
            lat_h,
            lat_w,
            control,
            control_scale,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_fun_control_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f32,
        lat_h: usize,
        lat_w: usize,
        control: Option<(&QwenFunControlBranch, &Tensor)>,
        control_scale: f32,
        pag_perturb: Option<&[bool]>,
    ) -> Result<Tensor> {
        crate::observe_component_precision("dit", &self.device, self.dtype);
        let temb = self
            .time_embed
            .forward(timestep, &self.device, self.dtype)?;
        let hidden = self.img_in.forward(hidden_states)?;
        let encoder = __model_proof_output!(self.txt_norm.forward(encoder_hidden_states))?;
        let encoder = self.txt_in.forward(&encoder)?;

        let txt_seq = encoder.dim(1)?;
        // Step-invariant (fixed grid), so cache the RoPE tables per render (sc-8992).
        let (img_cos, img_sin, txt_cos, txt_sin) =
            self.rope_cache
                .tables(&self.rope, &[(lat_h, lat_w)], txt_seq, &self.device)?;

        // VACE control hints (sc-8350): computed once from the post-embedder image + text streams,
        // before the base block loop, then injected via shared `ControlNetResidualInjector` (`SW-7008`).
        let mut ctrl_injector = match control {
            Some((branch, cc)) => {
                let hints = branch.forward(
                    &hidden, &encoder, cc, &temb, &img_cos, &img_sin, &txt_cos, &txt_sin,
                )?;
                if let Some(hint) = hints.first() {
                    crate::observe_component_precision("controlnet", hint.device(), hint.dtype());
                }
                ControlNetResidualInjector::pre_scale(
                    &hints,
                    ControlResidualSchedule::MappedLayers(branch.places.clone()),
                    control_scale,
                )
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?
            }
            None => ControlNetResidualInjector::empty(),
        };

        let blocks = self.resident_blocks()?;
        if let Some(mask) = pag_perturb {
            if mask.len() != blocks.len() {
                candle_gen::candle_core::bail!(
                    "qwen-image PAG: perturb mask length {} does not match {} blocks",
                    mask.len(),
                    blocks.len()
                );
            }
        }
        let target_tokens = lat_h * lat_w;
        let mut stack_config = BlockStackConfig::resident_default();
        if let Some(mask) = pag_perturb {
            let pag_layers: Vec<u32> = mask
                .iter()
                .enumerate()
                .filter_map(|(idx, &active)| active.then_some(idx as u32))
                .collect();
            if !pag_layers.is_empty() {
                stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                    BlockPerturbationPolicy::pag_layers(&pag_layers, target_tokens, BranchSet::PAG),
                );
            }
        }
        let (_, hidden) = if blocks.is_empty() {
            (encoder, hidden)
        } else {
            let stack = CandleBlockStack::new(self.block_stack_layout())
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let cancel = candle_gen::gen_core::CancelFlag::default();
            let (out, _) = stack
                .run_resident(
                    0,
                    blocks,
                    &stack_config,
                    &cancel,
                    (encoder, hidden),
                    &mut ctrl_injector,
                    |block, (encoder, hidden), _kv, ctx| {
                        block.forward_guided(
                            &hidden,
                            &encoder,
                            &temb,
                            &img_cos,
                            &img_sin,
                            &txt_cos,
                            &txt_sin,
                            None,
                            plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                            if ctx.perturbation.is_active() {
                                JointGuidance::Pag { target_tokens }
                            } else {
                                JointGuidance::Ordinary
                            },
                        )
                    },
                )
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            out
        };

        let hidden = self.norm_out.forward(&hidden, &temb)?;
        self.proj_out.forward(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_attention_matches_single_pass() {
        // Per-query-row softmax is independent, so chunking over query rows (forced via a tiny budget)
        // must match the single pass bit-for-bit — the guard for the i32-overflow fix (sc-6217).
        // Retargeted onto the shared `candle_gen::sdpa_budgeted_bhsd` (sc-9570) with this crate's exact
        // `softmax_last_dim` closure and no mask.
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 7usize, 4usize);
        let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let scale = (d as f64).powf(-0.5);
        let sm = |x: &Tensor| softmax_last_dim(x);
        // Huge budget → single pass; tiny budget (1) → single-row chunks; a MID-SIZE budget forces
        // multi-row chunks + a remainder (block=3 over s=7 → 3,3,1) — the sc-9116 hardening ask.
        let single =
            candle_gen::sdpa_budgeted_bhsd_materialized(&q, &k, &v, scale, None, sm, usize::MAX)
                .unwrap();
        let a = single.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // budget = b·h·s·block = 1·2·7·3 = 42 → block = 42/(1·2·7) = 3.
        for budget in [1usize, 42] {
            let chunked =
                candle_gen::sdpa_budgeted_bhsd_materialized(&q, &k, &v, scale, None, sm, budget)
                    .unwrap();
            assert_eq!(single.dims(), chunked.dims());
            let c = chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (x, y) in a.iter().zip(&c) {
                assert!(
                    (x - y).abs() < 1e-6,
                    "chunked attention diverged at budget {budget}: {x} vs {y}"
                );
            }
        }
    }

    use candle_gen::candle_nn::var_builder::SimpleBackend;
    use std::sync::Mutex;

    /// A deterministic random [`SimpleBackend`] for the no-weights control tests: returns a small
    /// reproducible normal tensor of the requested shape for any key (a fresh seeded RNG per
    /// `VarBuilder`, advanced per `get` so distinct keys get distinct — but reproducible — tensors).
    /// `Mutex` (not `RefCell`) because `SimpleBackend: Send + Sync`.
    struct RandomBackend {
        rng: Mutex<rand::rngs::StdRng>,
    }

    impl RandomBackend {
        fn new(seed: u64) -> Self {
            use rand::SeedableRng;
            Self {
                rng: Mutex::new(rand::rngs::StdRng::seed_from_u64(seed)),
            }
        }
    }

    impl SimpleBackend for RandomBackend {
        fn get(
            &self,
            s: candle_gen::candle_core::Shape,
            _name: &str,
            _h: candle_gen::candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> candle_gen::candle_core::Result<Tensor> {
            let n: usize = s.elem_count();
            let mut rng = candle_gen::lock_recover(&self.rng);
            // Small magnitude keeps the tiny DiT numerically sane (and norm-out + RMSNorm stable).
            let data: Vec<f32> = candle_gen::seeded_normal_vec(&mut rng, n)
                .into_iter()
                .map(|v| 0.05f32 * v)
                .collect();
            Tensor::from_vec(data, s, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(
            &self,
            _name: &str,
            _dtype: DType,
            _dev: &Device,
        ) -> candle_gen::candle_core::Result<Tensor> {
            candle_gen::candle_core::bail!("RandomBackend requires a shape; use get")
        }

        fn contains_tensor(&self, name: &str) -> bool {
            // A **dense** random backend: it synthesizes a `{base}.weight`/`.bias` for any key via
            // `get`, but has **no** MLX-packed `.scales`/`.biases` sibling. So report `false` for the
            // packed-detect markers — otherwise `QLinear::linear_detect_gs` would take the packed path
            // and call `get_unchecked_dtype` (unsupported here). This keeps the no-weights control
            // wiring tests on the dense path (the InstantX / 2512-Fun control checkpoints are dense).
            !(name.ends_with(".scales") || name.ends_with(".biases"))
        }
    }

    /// A tiny Qwen config (4 base blocks, 2 heads × 8) for the no-weights control wiring tests.
    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            in_channels: 8,
            out_channels: 2,
            num_layers: 4,
            num_heads: 2,
            head_dim: 8,
            joint_attention_dim: 12,
            timestep_channels: 16,
            axes_dim: [2, 3, 3],
            rope_theta: 10_000.0,
            eps: 1e-6,
        }
    }

    fn random_vb(seed: u64) -> VarBuilder<'static> {
        VarBuilder::from_backend(Box::new(RandomBackend::new(seed)), DType::F32, Device::Cpu)
    }

    /// Name-seeded dense backend: resident and streamed constructors request tensors in different
    /// orders, so key-local determinism is required for a meaningful parity test.
    struct NamedBackend {
        seed: u64,
    }

    impl SimpleBackend for NamedBackend {
        fn get(
            &self,
            shape: candle_gen::candle_core::Shape,
            name: &str,
            _init: candle_gen::candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> candle_gen::candle_core::Result<Tensor> {
            use rand::SeedableRng;
            use std::hash::{Hash, Hasher};
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            self.seed.hash(&mut hash);
            name.hash(&mut hash);
            shape.dims().hash(&mut hash);
            let mut rng = rand::rngs::StdRng::seed_from_u64(hash.finish());
            let data: Vec<f32> = candle_gen::seeded_normal_vec(&mut rng, shape.elem_count())
                .into_iter()
                .map(|value| value * 0.05)
                .collect();
            Tensor::from_vec(data, shape, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(
            &self,
            _name: &str,
            _dtype: DType,
            _dev: &Device,
        ) -> candle_gen::candle_core::Result<Tensor> {
            candle_gen::candle_core::bail!("NamedBackend requires a shape; use get")
        }

        fn contains_tensor(&self, name: &str) -> bool {
            !(name.ends_with(".scales") || name.ends_with(".biases"))
        }
    }

    fn named_vb(seed: u64) -> VarBuilder<'static> {
        VarBuilder::from_backend(Box::new(NamedBackend { seed }), DType::F32, Device::Cpu)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_transformer_matches_resident_with_ragged_window_and_cancels() {
        use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
        use candle_gen::gen_core::CancelFlag;

        let mut cfg = tiny_cfg();
        cfg.num_layers = 5;
        let resident = QwenTransformer::new(&cfg, named_vb(41)).unwrap();
        let streamed = QwenTransformer::new_block_streamed_gs(&cfg, named_vb(41), 64).unwrap();
        let dev = Device::Cpu;
        let (lat_h, lat_w) = (2usize, 3usize);
        let hidden = Tensor::randn(0f32, 1f32, (1, lat_h * lat_w, cfg.in_channels), &dev).unwrap();
        let encoder = Tensor::randn(0f32, 1f32, (1, 5, cfg.joint_attention_dim), &dev).unwrap();
        let cancel = CancelFlag::default();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(42, false))
            .with_cancel(&cancel);

        let expected = resident
            .forward_with_memory(&hidden, &encoder, 0.7, lat_h, lat_w, plan, 2, &cancel)
            .unwrap();
        let actual = streamed
            .forward_with_memory(&hidden, &encoder, 0.7, lat_h, lat_w, plan, 2, &cancel)
            .unwrap();
        let expected = expected.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let actual = actual.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(expected.len(), actual.len());
        for (expected, actual) in expected.iter().zip(&actual) {
            assert!(
                (expected - actual).abs() < 1e-6,
                "streamed ragged-window output diverged: {expected} vs {actual}"
            );
        }

        let canceled = CancelFlag::default();
        canceled.cancel();
        let error = streamed
            .forward_with_memory(
                &hidden,
                &encoder,
                0.7,
                lat_h,
                lat_w,
                AttentionPlan::budgeted(AttentionBudget::CONSTRAINED).with_cancel(&canceled),
                2,
                &canceled,
            )
            .unwrap_err();
        assert!(matches!(error, candle_gen::CandleError::Canceled));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::streamed_transformer_matches_resident_with_ragged_window_and_cancels");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_edit_streamed_transformer_parity() {
        use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
        use candle_gen::gen_core::CancelFlag;

        let mut cfg = tiny_cfg();
        cfg.num_layers = 4;
        let resident = QwenTransformer::new(&cfg, named_vb(73)).unwrap();
        let streamed = QwenTransformer::new_block_streamed_gs(&cfg, named_vb(73), 64).unwrap();
        let dev = Device::Cpu;
        let target_hw = (2usize, 2usize);
        let ref_hw = (2usize, 3usize);
        let hidden = Tensor::randn(
            0f32,
            0.5f32,
            (
                1,
                target_hw.0 * target_hw.1 + ref_hw.0 * ref_hw.1,
                cfg.in_channels,
            ),
            &dev,
        )
        .unwrap();
        let encoder = Tensor::randn(0f32, 0.5f32, (1, 5, cfg.joint_attention_dim), &dev).unwrap();
        let cancel = CancelFlag::default();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(32, false))
            .with_cancel(&cancel);

        let want = resident
            .forward_edit_with_memory(
                &hidden,
                &encoder,
                0.5,
                target_hw.0,
                target_hw.1,
                &[ref_hw],
                false,
                AttentionPlan::UNBOUNDED,
                1,
                &cancel,
            )
            .unwrap();
        let got = streamed
            .forward_edit_with_memory(
                &hidden,
                &encoder,
                0.5,
                target_hw.0,
                target_hw.1,
                &[ref_hw],
                false,
                plan,
                1,
                &cancel,
            )
            .unwrap();
        let max_diff = (&want - &got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "qwen_image edit resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_edit_streamed_transformer_parity");
    }

    /// scale=0 (and `control = None`) reproduce the plain base forward **byte-exact** — the zero-init
    /// `after_proj` plus the `+0` injection means the control branch contributes nothing. This is the
    /// load-bearing parity guarantee (the base T2I/Edit path is untouched by the new lane).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn fun_control_scale_zero_is_byte_exact_base() {
        let cfg = tiny_cfg();
        let dev = Device::Cpu;
        // Base transformer + a 2512-Fun control branch (2 control layers for the tiny model) from
        // independent random backends.
        let transformer = QwenTransformer::new(&cfg, random_vb(1)).unwrap();
        let control_layers = [0usize, 2];
        let control_in_dim = 132; // the real packed control-context width (independent of the tiny DiT)
        let branch =
            QwenFunControlBranch::new(&cfg, &control_layers, control_in_dim, random_vb(2)).unwrap();

        let (lat_h, lat_w) = (2usize, 3usize);
        let seq = lat_h * lat_w;
        let txt_seq = 5usize;
        let hidden = Tensor::randn(0f32, 1f32, (1, seq, cfg.in_channels), &dev).unwrap();
        let encoder =
            Tensor::randn(0f32, 1f32, (1, txt_seq, cfg.joint_attention_dim), &dev).unwrap();
        let control_cond = Tensor::randn(0f32, 1f32, (1, seq, control_in_dim), &dev).unwrap();
        let sigma = 0.7f32;

        let base = transformer
            .forward(&hidden, &encoder, sigma, lat_h, lat_w)
            .unwrap();

        // control = None ≡ base.
        let none = transformer
            .forward_fun_control(&hidden, &encoder, sigma, lat_h, lat_w, None, 0.0)
            .unwrap();
        // control = Some(branch) with scale 0 ≡ base (the injection is `+ hint·0`).
        let scaled0 = transformer
            .forward_fun_control(
                &hidden,
                &encoder,
                sigma,
                lat_h,
                lat_w,
                Some((&branch, &control_cond)),
                0.0,
            )
            .unwrap();

        let b = base.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let n = none.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let z = scaled0.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(b, n, "control=None must be byte-exact base");
        assert_eq!(b, z, "control_scale=0 must be byte-exact base");

        // And a non-zero scale actually changes the output (the lane is wired, not inert).
        let scaled1 = transformer
            .forward_fun_control(
                &hidden,
                &encoder,
                sigma,
                lat_h,
                lat_w,
                Some((&branch, &control_cond)),
                1.0,
            )
            .unwrap();
        let s1 = scaled1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            b.iter().zip(&s1).any(|(x, y)| (x - y).abs() > 1e-6),
            "control_scale=1 must change the output (branch must be wired)"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::fun_control_scale_zero_is_byte_exact_base");
    }

    /// **Forward-time additive install wiring (sc-11091).** A LoRA over two real Lightning projections
    /// (`transformer_blocks.0.attn.to_q` + `…img_mlp.net.0.proj`) installs as forward-time residuals via
    /// [`crate::adapters::install_additive`], applies (`report.applied == 2`), and **shifts** the DiT
    /// forward vs the un-adapted base (identical weights); a scale-0 install is a byte-exact no-op, and
    /// an adapter surface that matches nothing errors (never renders unadapted). The base here is the
    /// tiny **dense** DiT — install_additive is base-agnostic (it pushes residuals, never folds), so the
    /// packed-footprint / stays-packed property is proven at the `AdaptLinear` unit level
    /// (`candle-gen/src/quant/adapt.rs`); the real q4/q8 GPU render is the offload re-measure follow-up.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn install_additive_applies_shifts_and_zero_is_noop() {
        use candle_gen::candle_core::safetensors::save;
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use std::collections::HashMap as Map;

        let cfg = tiny_cfg();
        let dev = Device::Cpu;
        let inner = cfg.inner_dim(); // 16
        let ff_hidden = inner * 4; // 64
        let rank = 4usize;

        // A LoRA over two real projections; small factors so the residual is a clean, finite shift.
        let mk =
            |r: usize, c: usize| (Tensor::randn(0f32, 1f32, (r, c), &dev).unwrap() * 0.1).unwrap();
        let mut lora: Map<String, Tensor> = Map::new();
        for (path, out) in [
            ("transformer_blocks.0.attn.to_q", inner),
            ("transformer_blocks.0.img_mlp.net.0.proj", ff_hidden),
        ] {
            lora.insert(format!("{path}.lora_down.weight"), mk(rank, inner)); // A [rank, in]
            lora.insert(format!("{path}.lora_up.weight"), mk(out, rank)); // B [out, rank]
        }
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard
            .path()
            .join(format!("sc11091_lora_{}.safetensors", cfg.num_layers));
        save(&lora, &tmp).unwrap();

        // Base (un-adapted) and adapted DiTs share identical weights (same random seed).
        let base_dit = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        let mut adapted = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        let spec = AdapterSpec::new(tmp.clone(), 1.0, AdapterKind::Lora);
        let report =
            crate::adapters::install_additive(&mut adapted, std::slice::from_ref(&spec)).unwrap();
        assert_eq!(
            report.applied, 2,
            "both projections must receive a residual"
        );
        assert!(
            report.skipped_targets.is_empty(),
            "no target should be unrouted"
        );

        // Same inputs through both: the adapter must SHIFT the forward, and stay finite.
        let (lat_h, lat_w) = (2usize, 3usize);
        let seq = lat_h * lat_w;
        let hidden = Tensor::randn(0f32, 1f32, (1, seq, cfg.in_channels), &dev).unwrap();
        let encoder = Tensor::randn(0f32, 1f32, (1, 5, cfg.joint_attention_dim), &dev).unwrap();
        let b = base_dit
            .forward(&hidden, &encoder, 0.7, lat_h, lat_w)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let a = adapted
            .forward(&hidden, &encoder, 0.7, lat_h, lat_w)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(
            a.iter().all(|v| v.is_finite()),
            "additive DiT forward must stay finite"
        );
        assert!(
            b.iter().zip(&a).any(|(x, y)| (x - y).abs() > 1e-5),
            "the additive LoRA must shift the DiT forward"
        );

        // scale 0 ⇒ byte-exact base (the mutation anchor: break the scale bake and this breaks).
        let mut zero = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        let spec0 = AdapterSpec::new(tmp.clone(), 0.0, AdapterKind::Lora);
        crate::adapters::install_additive(&mut zero, &[spec0]).unwrap();
        let z = zero
            .forward(&hidden, &encoder, 0.7, lat_h, lat_w)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(b, z, "scale-0 additive install must be a byte-exact no-op");

        // An adapter surface that matches NO DiT module errors (never renders unadapted silently).
        let mut miss_map: Map<String, Tensor> = Map::new();
        miss_map.insert(
            "transformer_blocks.0.attn.no_such_proj.lora_down.weight".into(),
            mk(rank, inner),
        );
        miss_map.insert(
            "transformer_blocks.0.attn.no_such_proj.lora_up.weight".into(),
            mk(inner, rank),
        );
        let miss_tmp = tempfile::tempdir().unwrap();
        let miss = miss_tmp
            .path()
            .join(format!("sc11091_miss_{}.safetensors", cfg.num_heads));
        save(&miss_map, &miss).unwrap();
        let mut dit2 = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        let miss_spec = AdapterSpec::new(miss.clone(), 1.0, AdapterKind::Lora);
        assert!(
            crate::adapters::install_additive(&mut dit2, &[miss_spec]).is_err(),
            "an all-miss adapter surface must error, not render unadapted"
        );

        let mut stacked = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        let error = crate::adapters::install_additive(
            &mut stacked,
            &[
                spec.clone(),
                AdapterSpec::new(miss.clone(), 1.0, AdapterKind::Lora),
            ],
        )
        .expect_err("a valid first adapter must not hide a later zero-match selection");
        assert!(error.to_string().contains(&miss.display().to_string()));

        let lokr = miss_tmp.path().join("declared-lokr.safetensors");
        let lokr_tensors = Map::from([
            (
                "transformer_blocks.0.attn.to_q.lokr_w1".to_string(),
                Tensor::ones((inner, inner), DType::F32, &dev).unwrap(),
            ),
            (
                "transformer_blocks.0.attn.to_q.lokr_w2".to_string(),
                Tensor::ones((1, 1), DType::F32, &dev).unwrap(),
            ),
        ]);
        safetensors::serialize_to_file(
            lokr_tensors.into_iter().collect::<Vec<_>>(),
            Some(Map::from([
                ("networkType".to_string(), "lokr".to_string()),
                ("rank".to_string(), "1".to_string()),
                ("alpha".to_string(), "1".to_string()),
            ])),
            &lokr,
        )
        .unwrap();
        let mut mismatch = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        assert!(crate::adapters::install_additive(
            &mut mismatch,
            &[AdapterSpec::new(lokr, 1.0, AdapterKind::Lora)]
        )
        .unwrap_err()
        .to_string()
        .contains("declared LoRA"));
        let mut mismatch = QwenTransformer::new(&cfg, random_vb(7)).unwrap();
        assert!(crate::adapters::install_additive(
            &mut mismatch,
            &[AdapterSpec::new(tmp.clone(), 1.0, AdapterKind::Lokr)]
        )
        .unwrap_err()
        .to_string()
        .contains("declared LoKr"));
        std::fs::remove_file(&miss).ok();

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::install_additive_applies_shifts_and_zero_is_noop");
    }

    /// The branch wiring: 2 control layers → 2 hints, injected at base blocks `[0, 2]` (and only there).
    #[test]
    fn fun_control_branch_hint_wiring() {
        let cfg = tiny_cfg();
        let control_layers = [0usize, 2];
        let branch = QwenFunControlBranch::new(&cfg, &control_layers, 132, random_vb(3)).unwrap();
        assert_eq!(branch.num_hints(), 2);
        assert_eq!(branch.hint_index(0), Some(0));
        assert_eq!(branch.hint_index(2), Some(1));
        assert_eq!(branch.hint_index(1), None);
        assert_eq!(branch.hint_index(3), None);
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

    /// The pre-SW-7518 private PAG split, kept verbatim as the oracle of the shared-op path.
    fn legacy_pag_split(
        heads: &JointHeads<'_>,
        ref_q: Option<&Tensor>,
        target_tokens: usize,
        plan: AttentionPlan<'_>,
    ) -> (Tensor, Tensor) {
        let (b, h, _, hd) = heads.iv.dims4().unwrap();
        let k_all = Tensor::cat(&[heads.tk, heads.ik], 2).unwrap();
        let v_all = Tensor::cat(&[heads.tv, heads.iv], 2).unwrap();
        let txt_o = attention(heads.tq, &k_all, &v_all, hd, plan).unwrap();
        let noise_o = heads
            .iv
            .narrow(2, 0, target_tokens)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape((b, target_tokens, h * hd))
            .unwrap();
        let img_o = match ref_q {
            Some(rq) => {
                let ref_o = attention(rq, &k_all, &v_all, hd, plan).unwrap();
                Tensor::cat(&[&noise_o, &ref_o], 1).unwrap()
            }
            None => noise_o,
        };
        (txt_o, img_o)
    }

    #[test]
    fn pag_through_the_shared_op_is_bit_identical_to_the_private_split() {
        // Qwen's 128-wide heads: the shared op's `1/sqrt(d)` and the old `d^-0.5` agree in f32.
        assert_eq!(
            (128f64).powf(-0.5) as f32,
            candle_gen::candle_layers::attention::effective_scale_f64(
                128,
                candle_gen::gen_core::attention::AttnScale::Default
            ) as f32
        );
        let dev = Device::Cpu;
        let (b, h, hd, txt, noise, refs) = (1usize, 2usize, 128usize, 5usize, 6usize, 4usize);
        let rand = |s: usize, seed: f32| {
            (Tensor::randn(0f32, 1f32, (b, h, s, hd), &dev).unwrap() * f64::from(seed)).unwrap()
        };
        // CPU matmul has no bf16 kernel; f16 stands in for the half-precision rounding.
        for (img, ref_rows, dtype) in [
            (noise, 0, DType::F32),
            (noise + refs, refs, DType::F32),
            (noise + refs, refs, DType::F16),
        ] {
            let cast = |t: Tensor| t.to_dtype(dtype).unwrap();
            let (tq, tk, tv) = (
                cast(rand(txt, 1.0)),
                cast(rand(txt, 0.7)),
                cast(rand(txt, 1.3)),
            );
            let (ik, iv) = (cast(rand(img, 0.9)), cast(rand(img, 1.1)));
            let rq = (ref_rows > 0).then(|| cast(rand(ref_rows, 1.2)));
            let heads = JointHeads {
                tq: &tq,
                tk: &tk,
                tv: &tv,
                ik: &ik,
                iv: &iv,
            };
            for plan in [
                plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                plan_from_budget(16),
            ] {
                let (old_txt, old_img) = legacy_pag_split(&heads, rq.as_ref(), noise, plan);
                let (new_txt, new_img) =
                    joint_pag_attention(&heads, rq.as_ref(), noise, plan).unwrap();
                assert_eq!(bits(&old_txt), bits(&new_txt), "text rows, {dtype:?}");
                assert_eq!(bits(&old_img), bits(&new_img), "image rows, {dtype:?}");
                assert_eq!(new_img.dims(), &[b, img, h * hd]);
            }
        }
    }

    /// The SW-7518 Qwen-Image PAG composition this crate carried until SW-F405 (the text and noise
    /// rows through the shared [`AttnPerturbation::PagPrefix`] over the text queries, the reference
    /// rows through a second family SDPA call, concatenated), kept verbatim as the oracle of the
    /// single shared call over a span without its queries.
    fn retired_pag_prefix_composition(
        heads: &JointHeads<'_>,
        ref_q: Option<&Tensor>,
        target_tokens: usize,
        plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        let txt_seq = heads.tq.dim(2)?;
        let k_all = Tensor::cat(&[heads.tk, heads.ik], 2)?;
        let v_all = Tensor::cat(&[heads.tv, heads.iv], 2)?;
        candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
        let o = AttentionOp::attend(
            AttnInputs::new(heads.tq, &k_all, &v_all),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_perturbation(AttnPerturbation::PagPrefix {
                    prefix_len: txt_seq,
                }),
        )?;
        let o = candle_gen::qkv::merge_heads(&o)?; // [B, txt + img, h·hd]
        let txt_o = o.narrow(1, 0, txt_seq)?.contiguous()?;
        let noise_o = o.narrow(1, txt_seq, target_tokens)?.contiguous()?;
        let img_o = match ref_q {
            Some(rq) => {
                let ref_o = attention(rq, &k_all, &v_all, heads.tq.dim(3)?, plan)?;
                Tensor::cat(&[&noise_o, &ref_o], 1)?
            }
            None => noise_o,
        };
        Ok((txt_o, img_o))
    }

    /// One shared [`PagSpan::without_span_queries`] call is bit-identical to the retired two-call
    /// composition: text-to-image and edit, in F32 and F16 (CPU matmul has no BF16 kernel),
    /// unbounded and query-chunked.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        let dev = Device::Cpu;
        let (b, h, hd, txt, noise, refs) = (1usize, 2usize, 128usize, 5usize, 6usize, 4usize);
        let rand = |s: usize, seed: f32| {
            (Tensor::randn(0f32, 1f32, (b, h, s, hd), &dev).unwrap() * f64::from(seed)).unwrap()
        };
        for (img, ref_rows, dtype) in [
            (noise, 0, DType::F32),
            (noise + refs, refs, DType::F32),
            (noise, 0, DType::F16),
            (noise + refs, refs, DType::F16),
        ] {
            let cast = |t: Tensor| t.to_dtype(dtype).unwrap();
            let (tq, tk, tv) = (
                cast(rand(txt, 1.0)),
                cast(rand(txt, 0.7)),
                cast(rand(txt, 1.3)),
            );
            let (ik, iv) = (cast(rand(img, 0.9)), cast(rand(img, 1.1)));
            let rq = (ref_rows > 0).then(|| cast(rand(ref_rows, 1.2)));
            let heads = JointHeads {
                tq: &tq,
                tk: &tk,
                tv: &tv,
                ik: &ik,
                iv: &iv,
            };
            for plan in [
                plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                plan_from_budget(16),
            ] {
                let case = format!("refs {ref_rows} {dtype:?} {:?}", plan.budget);
                let (old_txt, old_img) =
                    retired_pag_prefix_composition(&heads, rq.as_ref(), noise, plan).unwrap();
                let (new_txt, new_img) = __model_proof_output!(
                    joint_pag_attention(&heads, rq.as_ref(), noise, plan),
                    pair
                )
                .unwrap();
                assert_eq!(old_txt.dims(), new_txt.dims(), "{case}");
                assert_eq!(old_img.dims(), new_img.dims(), "{case}");
                assert_eq!(old_img.dtype(), new_img.dtype(), "{case}");
                assert_eq!(bits(&old_txt), bits(&new_txt), "text rows, {case}");
                assert_eq!(bits(&old_img), bits(&new_img), "image rows, {case}");
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition"
        );
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// NAG through the tiny MMDiT, text-to-image and edit. A negative caption equal to the positive
    /// one reproduces the ordinary forward, which needs the reference rows and the text positions to
    /// reach the negative branch exactly as the positive one; a different negative moves only the
    /// noise rows (one block: reference rows are positive-branch results); inactive settings never
    /// reach attention.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_noise_rows_and_shares_references_with_both_branches() {
        use candle_gen::gen_core::{CancelFlag, NagConfig};
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.num_layers = 2;
        let (lat_h, lat_w, cond) = (2usize, 3usize, [(2usize, 2usize)]);
        let (noise, refs) = (lat_h * lat_w, 4usize);
        let edit_hidden =
            Tensor::randn(0f32, 1f32, (1, noise + refs, cfg.in_channels), &dev).unwrap();
        let t2i_hidden = edit_hidden.narrow(1, 0, noise).unwrap();
        let pos = Tensor::randn(0f32, 1f32, (1, 5, cfg.joint_attention_dim), &dev).unwrap();
        let neg = Tensor::randn(0f32, 1f32, (1, 3, cfg.joint_attention_dim), &dev).unwrap();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        };
        let plan = plan_from_budget(candle_gen::ATTN_SCORES_BUDGET);
        let cancel = CancelFlag::default();
        let sigma = 0.6;

        for layers in [2usize, 1] {
            cfg.num_layers = layers;
            let model = QwenTransformer::new(&cfg, named_vb(17)).unwrap();
            let t2i = |caption: Option<&Tensor>| match caption {
                None => model.forward_with_memory(
                    &t2i_hidden,
                    &pos,
                    sigma,
                    lat_h,
                    lat_w,
                    plan,
                    layers,
                    &cancel,
                ),
                Some(negative) => model.forward_with_memory_nag(
                    &t2i_hidden,
                    &pos,
                    NagText {
                        negative,
                        config: &config,
                    },
                    sigma,
                    lat_h,
                    lat_w,
                    plan,
                    layers,
                    &cancel,
                ),
            };
            let edit = |caption: Option<&Tensor>| match caption {
                None => model.forward_edit_with_memory(
                    &edit_hidden,
                    &pos,
                    sigma,
                    lat_h,
                    lat_w,
                    &cond,
                    true,
                    plan,
                    layers,
                    &cancel,
                ),
                Some(negative) => model.forward_edit_with_memory_nag(
                    &edit_hidden,
                    &pos,
                    NagText {
                        negative,
                        config: &config,
                    },
                    sigma,
                    lat_h,
                    lat_w,
                    &cond,
                    true,
                    plan,
                    layers,
                    &cancel,
                ),
            };
            for (mode, forward) in [
                (
                    "t2i",
                    &t2i as &dyn Fn(Option<&Tensor>) -> candle_gen::Result<Tensor>,
                ),
                ("edit", &edit),
            ] {
                let ordinary = forward(None).unwrap();
                let mirrored = forward(Some(&pos)).unwrap();
                assert_eq!(mirrored.dims(), ordinary.dims());
                let d = max_abs_diff(&mirrored, &ordinary);
                assert!(
                    d < 1e-4,
                    "{mode}/{layers}: mirrored negative moved output by {d}"
                );

                let guided = forward(Some(&neg)).unwrap();
                let noise_d = max_abs_diff(
                    &guided.narrow(1, 0, noise).unwrap(),
                    &ordinary.narrow(1, 0, noise).unwrap(),
                );
                eprintln!("{mode}/{layers}: mirrored {d:e}, guided noise {noise_d:e}");
                assert!(
                    noise_d > 1e3 * d.max(f32::EPSILON),
                    "{mode}/{layers}: NAG moved noise rows by only {noise_d}"
                );
                if mode == "edit" && layers == 1 {
                    let ref_d = max_abs_diff(
                        &guided.narrow(1, noise, refs).unwrap(),
                        &ordinary.narrow(1, noise, refs).unwrap(),
                    );
                    eprintln!("edit/1: reference rows {ref_d:e}");
                    assert!(
                        ref_d * 1e3 < noise_d,
                        "reference rows were guided ({ref_d} vs noise {noise_d})"
                    );
                }
            }

            let off = NagConfig {
                phi: 0.0,
                ..config.clone()
            };
            let refused = model.forward_with_memory_nag(
                &t2i_hidden,
                &pos,
                NagText {
                    negative: &neg,
                    config: &off,
                },
                sigma,
                lat_h,
                lat_w,
                plan,
                layers,
                &cancel,
            );
            assert!(refused.is_err(), "inactive NAG reached attention");
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_guides_noise_rows_and_shares_references_with_both_branches"
        );
    }

    #[test]
    fn nag_layout_guides_only_noise_rows_and_shares_references() {
        use candle_gen::gen_core::nag::{NagBranch, NagOutput};
        let (pos, noise, refs, neg) = (7, 16, 9, 4);
        let layout = nag_joint_layout(pos, noise, refs, neg).unwrap();
        assert_eq!(layout.query_rows(), pos + noise + refs + neg);
        assert_eq!(layout.key_rows(), layout.query_rows());
        assert_eq!(layout.target_rows(), noise);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..pos),
                (NagOutput::Guided, pos..pos + noise),
                (NagOutput::Positive, pos + noise..pos + noise + refs),
                (
                    NagOutput::Negative,
                    pos + noise + refs..pos + noise + refs + neg
                ),
            ]
        );
        // References are context of both branches; each caption of one branch only.
        assert_eq!(
            layout.key_ranges(NagBranch::Positive),
            vec![0..pos + noise + refs]
        );
        assert_eq!(
            layout.key_ranges(NagBranch::Negative),
            vec![pos..pos + noise + refs + neg]
        );
        // T2I: no reference rows.
        let t2i = nag_joint_layout(pos, noise, 0, neg).unwrap();
        assert_eq!(t2i.query_rows(), pos + noise + neg);
        assert!(nag_joint_layout(pos, noise, refs, 0).is_err());
        assert!(nag_joint_layout(pos, 0, refs, neg).is_err());
    }
}

/// SW-6129: the MMDiT's AdaLN sites (block `modulate` / `modulate_sel`, `NormOut`) are the shared
/// fused AdaLN, bit-identical to the LayerNorm + modulate chain they replaced.
#[cfg(test)]
mod adaln_route_tests {
    use super::*;

    /// The former affine-free LayerNorm, verbatim (the oracle).
    fn former_layer_norm(x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_keepdim(D::Minus1)?;
        let xc = xf.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        xc.broadcast_div(&(var + EPS)?.sqrt()?)?.to_dtype(dt)
    }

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

    /// Qwen-Image width (inner 3072): `x [2, 24, D]`, a doubled `[2, 3·D]` modulation chunk (the
    /// zero-cond layout) and a 0/1 per-token index.
    fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let d = 3072;
        let x = values(&[2, 24, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let m = values(&[2, 3 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        let idx: Vec<u32> = (0..24).map(|i| u32::from(i >= 16)).collect();
        let index = Tensor::from_vec(idx, (1, 24), dev).unwrap();
        (x, m, index)
    }

    /// The former chain: LayerNorm then the composable modulate over the same (selected) rows.
    fn former(x: &Tensor, m: &Tensor, index: Option<&Tensor>) -> (Tensor, Tensor) {
        let n = former_layer_norm(x).unwrap();
        let (shift, scale, gate) = match index {
            None => chunk3(m).unwrap(),
            Some(index) => {
                let inner = m.dim(D::Minus1).unwrap() / 3;
                let blend = index.unsqueeze(2).unwrap().to_dtype(m.dtype()).unwrap();
                (
                    zero_cond_slot(m, 0, inner, &blend).unwrap(),
                    zero_cond_slot(m, 1, inner, &blend).unwrap(),
                    zero_cond_slot(m, 2, inner, &blend).unwrap(),
                )
            }
        };
        (
            candle_gen::modulate::modulate(&n, &scale, &shift).unwrap(),
            gate,
        )
    }

    #[test]
    fn fused_adaln_sites_match_the_former_chains() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, m, index) = operands(dtype, &Device::Cpu);
            let (got, gate) = modulate(&x, &m).unwrap();
            let (want, want_gate) = former(&x, &m, None);
            assert_eq!(bits(&got), bits(&want), "modulate {dtype:?}");
            assert_eq!(bits(&gate), bits(&want_gate));
            let x1 = x.narrow(0, 0, 1).unwrap();
            let (got, _) = modulate_sel(&x1, &m, Some(&index)).unwrap();
            let (want, _) = former(&x1, &m, Some(&index));
            assert_eq!(bits(&got), bits(&want), "modulate_sel {dtype:?}");
        }
    }

    /// CUDA bf16: the per-sample and the per-token (zero-cond) block modulations take the fused
    /// AdaLN and are bit-identical to the same calls with the kernel switch off.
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
        let (x, m, index) = operands(DType::BF16, &dev);
        let run = || {
            let (a, _) = modulate(&x, &m).unwrap();
            let (b, _) = modulate_sel(&x.narrow(0, 0, 1).unwrap(), &m, Some(&index)).unwrap();
            Tensor::cat(&[a.flatten_all().unwrap(), b.flatten_all().unwrap()], 0).unwrap()
        };
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let on = run();
        let c_on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((c_on.fused, c_on.reference_total()), (CALLS, 0), "{c_on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let off = run();
        let c_off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(c_off.reference_for("disabled"), CALLS, "{c_off}");
        ADALN_PATH.set_enabled(Some(true));
        let (a, b) = (bits(&on), bits(&off));
        let mismatches = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!(
            "qwen-image adaln (bf16, D=3072): {mismatches} of {} differ; on {c_on}, off {c_off}",
            a.len()
        );
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn block_stack_layout_declares_qwen_double_stream_group() {
        let layout = super::QwenTransformer::block_stack_layout_for(60, true);
        layout.validate().expect("valid Qwen-Image layout");
        assert_eq!(layout.architecture_id, "qwen_image");
        assert_eq!(layout.total_blocks(), 60);
        assert_eq!(layout.groups[0].kind, super::BlockGroupKind::DoubleStream);
        assert!(layout.is_streamable());
        assert!(layout.groups[0].supports_perturbation);
    }
}
