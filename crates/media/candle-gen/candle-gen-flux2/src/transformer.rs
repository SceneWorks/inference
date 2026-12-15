//! The FLUX.2 **MMDiT** transformer. Port of `mlx-gen-flux2`'s `transformer.rs`, run in candle f32.
//!
//! Shape anchors (klein-9b): `inner_dim = 4096`, `in/out_channels = 128`, `joint_attention_dim =
//! 12288`, `num_heads = 32`, `head_dim = 128`, 8 double (joint) blocks + 24 single (fused parallel)
//! blocks. The joint sequence order is **`[txt, img]`** in every concat / RoPE / attention. The
//! double block returns `(txt, img)`.
//!
//! Parity-load-bearing details (verified against the fork): LayerNorms are affine-free with
//! `eps = 1e-6`; the per-head q/k RMSNorm uses `eps = 1e-5`; `modulate = (1+scale)·norm + shift`
//! (strong f32 1); modulation is **global** (produced once from `temb`, shared across all blocks of
//! a stream); the RoPE is interleaved (see [`crate::pos_embed`]); the timestep fed in is the **scaled
//! sigma `σ·1000`** and the velocity is applied with a negative `dt` (no negation, in the pipeline).

use candle_gen::attention::{attend_nag, AttnInputs, AttnPolicy};
use candle_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationPolicy, BlockStackConfig, BlockStackLayout,
    BranchKind, BranchSet, CandleBlockStack, NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Result, Tensor, D};
use candle_gen::candle_layers::attention::{AttentionOp, AttnPerturbation, PagSpan};
use candle_gen::candle_nn::{ops::softmax_last_dim, rms_norm, Module, RmsNorm, VarBuilder};
use candle_gen::conditioning::{
    BoundaryRebuildSupport, ConditioningModuleSpec, ControlNetResidualInjector,
    ControlResidualSchedule, ReferenceConcatMode,
};
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::{NagConfig, Quant};
use candle_gen::quant::ComponentFold;
use candle_gen::rope::GeometryCache;
use candle_gen::Result as GenResult;

use crate::config::Flux2Config;
use crate::pos_embed::Flux2PosEmbed;
use crate::quant::{rms_norm_to, QLinear};

const LN_EPS: f64 = 1e-6;
const RMS_EPS: f64 = 1e-5;

/// Affine-free LayerNorm over the last axis (eps 1e-6), in f32 — the chain [`ln_modulate`] fuses
/// (kept as its parity oracle).
#[cfg(test)]
fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + LN_EPS)?.sqrt()?)
}

// `(1 + scale)·norm + shift`, broadcasting modulation `[B,1,D]` over `[B,S,D]`: the shared
// composable modulate (SW-6129), the exact body of the private copy it replaced.
#[cfg(test)]
use candle_gen::modulate::modulate;

/// The FLUX.2 AdaLN `LayerNorm(x) · (1 + scale) + shift` — affine-free f32 LayerNorm (eps 1e-6:
/// `to_dtype(f32)`, `mean_keepdim`, sub, `sqr`, `mean_keepdim`, `+ eps`, `sqrt`, div, no cast back)
/// modulated in f32 — through the shared fused AdaLN (SW-6129): `AdaLnChain::layer` with the
/// modulation in f32 is that chain op for op, one launch on CUDA, the chain itself elsewhere.
fn ln_modulate(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(LN_EPS).modulate_in(DType::F32);
    candle_gen::modulate::adaln_chain(x, &spec, scale, shift)
}

/// `x + gate·y`, broadcasting gate `[B,1,D]`.
fn gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    candle_gen::adaln::gated(x, gate, y)
}

/// SwiGLU: split the last axis in half, `silu(a)·b`.
fn swiglu(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let a = x.narrow(D::Minus1, 0, half)?;
    let b = x.narrow(D::Minus1, half, half)?;
    candle_gen::mlp::swiglu(&a, &b)
}

/// Sinusoidal timestep embedding `[1, dim]`: `[cos(args) | sin(args)]`, `args = t · 10000^{-i/half}`
/// (diffusers `flip_sin_to_cos = True`, cos first).
fn timestep_embedding(t: f32, dim: usize, device: &Device) -> Result<Tensor> {
    candle_gen::timestep::sinusoidal_timestep_embedding(t, dim, 1.0, device)
}

/// SDPA over `[B,H,S,D]` q/k/v → `[B, S, H·D]`. scale = `head_dim^-0.5`. Delegates to the shared
/// i32-overflow-safe [`candle_gen::sdpa_budgeted_bhsd`] (sc-9570), which chunks over the query rows once
/// the `[B,H,Sq,Sk]` scores tensor would exceed [`candle_gen::ATTN_SCORES_BUDGET`] (the candle CUDA
/// i32-index limit). The `softmax_last_dim` closure keeps the exact fused softmax; each query row's
/// softmax is over all keys and independent, so the chunked result is *mathematically* equal to the
/// single pass — not bitwise equal, since narrowing the query axis changes the GEMM `M` and so may change
/// the f32 accumulation order (SC-15943). Only the long edit/joint sequences trip it. This crate does the
/// head-merge transpose/reshape here.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    plan: AttentionPlan<'_>,
) -> GenResult<Tensor> {
    let scale = (head_dim as f64).powf(-0.5);
    let o = candle_gen::sdpa_planned_bhsd(q, k, v, scale, None, softmax_last_dim, plan)?; // [B,H,S,D]
    Ok(candle_gen::qkv::merge_heads(&o)?)
}

/// How one FLUX.2 joint attention call treats its rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum JointGuidance<'a> {
    /// Ordinary joint attention.
    Ordinary,
    /// Perturbed-attention guidance over `[txt, target, ref...]` rows: text and reference queries keep
    /// attention while the `target_rows` after the `text_rows` take their own `V`, one shared
    /// [`AttnPerturbation::PagSpan`] call over every row.
    Pag {
        text_rows: usize,
        target_rows: usize,
    },
    /// Normalized attention guidance over the rows the layout declares.
    Nag(AttnNag<'a>),
}

/// Joint attention over post-RoPE `[B,H,S,D]` q/k/v, returning `[B, S, H·D]`.
pub(crate) fn joint_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    plan: AttentionPlan<'_>,
    guidance: JointGuidance<'_>,
) -> GenResult<Tensor> {
    let out = match guidance {
        JointGuidance::Ordinary => return attention(q, k, v, head_dim, plan),
        JointGuidance::Pag {
            text_rows,
            target_rows,
        } => {
            // The target rows (at most every row after the text) take their own values; the text
            // and reference rows attend over every key.
            let target_rows = target_rows.min(q.dim(2)?.saturating_sub(text_rows));
            candle_gen::execution::policy("attention_budget", format!("{:?}", plan.budget).into());
            AttentionOp::attend(
                AttnInputs::new(q, k, v),
                AttnPolicy::dense()
                    .with_plan(plan)
                    .with_perturbation(AttnPerturbation::PagSpan(PagSpan::new(
                        text_rows,
                        target_rows,
                        text_rows,
                    ))),
            )?
        }
        JointGuidance::Nag(nag) => attend_nag(
            "flux2",
            AttnInputs::new(q, k, v).with_nag(nag),
            AttnPolicy::dense().with_plan(plan),
        )?,
    };
    Ok(candle_gen::qkv::merge_heads(&out)?)
}

/// The rows of one joint FLUX.2 sequence: positive text, the image stream (the target, then any
/// reference tokens), then the negative text NAG appends. Without NAG the negative span is empty and
/// the order is the stock `[txt, img]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JointRows {
    /// Positive caption rows.
    pub(crate) positive: usize,
    /// Image-stream rows, target then references.
    pub(crate) image: usize,
    /// Negative caption rows (0 without NAG).
    pub(crate) negative: usize,
}

impl JointRows {
    /// The stock `[txt, img]` rows.
    pub(crate) const fn plain(text: usize, image: usize) -> Self {
        Self {
            positive: text,
            image,
            negative: 0,
        }
    }

    /// The NAG declaration of these rows: only the leading `target` image rows are guided; the
    /// references after them are context of both branches.
    pub(crate) fn nag_layout(self, target: usize) -> GenResult<NagLayout> {
        let target = target.min(self.image);
        Ok(NagLayout::joint([
            NagSpan::positive(self.positive),
            NagSpan::target(target),
            NagSpan::shared(self.image - target),
            NagSpan::negative(self.negative),
        ])?)
    }

    /// `[txt, img]` -> `[positive txt, img, negative txt]` along `axis`; the text stream carries both
    /// captions as `[positive, negative]`.
    pub(crate) fn pack(self, text: &Tensor, image: &Tensor, axis: usize) -> Result<Tensor> {
        if self.negative == 0 {
            return Tensor::cat(&[text, image], axis);
        }
        let positive = text.narrow(axis, 0, self.positive)?;
        let negative = text.narrow(axis, self.positive, self.negative)?;
        Tensor::cat(&[&positive, image, &negative], axis)
    }

    /// Inverse of [`Self::pack`]: `(text, image)`.
    pub(crate) fn unpack(self, joint: &Tensor, axis: usize) -> Result<(Tensor, Tensor)> {
        let image = joint.narrow(axis, self.positive, self.image)?;
        let text = if self.negative == 0 {
            joint.narrow(axis, 0, self.positive)?
        } else {
            Tensor::cat(
                &[
                    &joint.narrow(axis, 0, self.positive)?,
                    &joint.narrow(axis, self.positive + self.image, self.negative)?,
                ],
                axis,
            )?
        };
        Ok((text, image))
    }
}

/// The negative caption of active NAG for one FLUX.2 forward.
#[derive(Clone, Copy, Debug)]
pub struct Flux2Nag<'a> {
    /// Raw negative caption embeds `[1 | B, Ln, joint]`, embedded with the positive caption.
    pub negative: &'a Tensor,
    /// Position ids of the negative caption.
    pub negative_ids: &'a [[i64; 4]],
    /// Leading image-stream rows that are generated (the rest are references).
    pub target_rows: usize,
    /// The request's NAG settings.
    pub config: &'a NagConfig,
}

/// The guided rows of one FLUX.2 forward: the rows, and the NAG declaration when NAG is bound.
struct BoundRows<'a> {
    rows: JointRows,
    nag: Option<(NagLayout, &'a NagConfig)>,
    text_rows_for_pag: usize,
}

impl<'a> BoundRows<'a> {
    /// The attention of one block: NAG when bound, otherwise PAG over `target_rows` when the stack
    /// perturbs the block.
    fn guidance(&self, perturb: Option<usize>) -> JointGuidance<'_> {
        match (&self.nag, perturb) {
            (Some((layout, config)), _) => JointGuidance::Nag(AttnNag { layout, config }),
            (None, Some(target_rows)) => JointGuidance::Pag {
                text_rows: self.text_rows_for_pag,
                target_rows,
            },
            (None, None) => JointGuidance::Ordinary,
        }
    }
}

/// Reshape `[B,S,inner]` → `[B,H,S,head_dim]`, applying per-head RMSNorm (over head_dim) when `norm`
/// is given (q/k), none for v.
fn to_heads(x: &Tensor, heads: usize, head_dim: usize, norm: Option<&RmsNorm>) -> Result<Tensor> {
    let x = candle_gen::qkv::split_heads(x, heads, head_dim)?;
    let x = match norm {
        Some(n) => n.forward(&x)?,
        None => x,
    };
    candle_gen::qkv::transpose_heads(&x)?.contiguous() // [B,H,S,head_dim]
}

/// Where DiT weights come from at construction (sc-21485): the diffusers-keyed **VarBuilder**
/// tree (directory snapshots, the in-memory dev ComfyUI map), or the shared mapped logical-weight
/// reader over a **planned** single-file checkpoint
/// ([`crate::single_file::PlannedDitWeights`]), which can hand back packed NVFP4 projections a
/// VarBuilder cannot express. One constructor tree serves both, so the model topology cannot
/// drift between the two sources.
#[derive(Clone)]
pub(crate) enum DitWeights<'a> {
    Vb(VarBuilder<'static>),
    Planned {
        src: &'a crate::single_file::PlannedDitWeights,
        prefix: String,
    },
}

impl<'a> DitWeights<'a> {
    fn join(prefix: &str, name: &str) -> String {
        if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}.{name}")
        }
    }

    /// Push one dotted path segment (the `VarBuilder::pp` analog).
    fn pp(&self, seg: impl std::string::ToString) -> DitWeights<'a> {
        match self {
            Self::Vb(vb) => Self::Vb(vb.pp(seg.to_string())),
            Self::Planned { src, prefix } => Self::Planned {
                src,
                prefix: Self::join(prefix, &seg.to_string()),
            },
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        match self {
            Self::Vb(vb) => vb.contains_tensor(name),
            Self::Planned { src, prefix } => src.contains(&Self::join(prefix, name)),
        }
    }

    /// Build one projection under this prefix. The VarBuilder arm keeps the packed-tier detecting
    /// [`QLinear::linear_detect`]; the planned arm constructs from the reader's Dense/`PackedNvfp4`
    /// logical tensor — the plan's decision, never a re-classification here.
    fn linear(&self, in_dim: usize, out_dim: usize, name: &str, bias: bool) -> Result<QLinear> {
        match self {
            Self::Vb(vb) => QLinear::linear_detect(in_dim, out_dim, vb, name, bias),
            Self::Planned { src, prefix } => {
                src.qlinear(&Self::join(prefix, name), in_dim, out_dim, bias)
            }
        }
    }

    /// Build one per-head RMSNorm (`{name}.weight`) at `eps`.
    fn rms_norm(&self, dim: usize, eps: f64, name: &str) -> Result<RmsNorm> {
        match self {
            Self::Vb(vb) => rms_norm(dim, eps, vb.pp(name)),
            Self::Planned { src, prefix } => {
                let key = format!("{}.weight", Self::join(prefix, name));
                src.rms_norm(&key, eps)
            }
        }
    }

    fn device(&self) -> Device {
        match self {
            Self::Vb(vb) => vb.device().clone(),
            Self::Planned { src, .. } => src.device().clone(),
        }
    }
}

/// A sinusoidal-scalar embedding MLP: `timestep_embedding → linear_1 → silu → linear_2` → `[1, inner]`.
/// Shared by the timestep and (dev) guidance branches of `time_guidance_embed`.
struct SinEmbed {
    linear_1: QLinear,
    linear_2: QLinear,
    channels: usize,
}

impl SinEmbed {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            linear_1: vb.linear(cfg.timestep_channels, inner, "linear_1", false)?,
            linear_2: vb.linear(inner, inner, "linear_2", false)?,
            channels: cfg.timestep_channels,
        })
    }

    fn forward(&self, scalar: f32, device: &Device) -> Result<Tensor> {
        let emb = timestep_embedding(scalar, self.channels, device)?;
        let h = self.linear_1.forward(&emb)?.silu()?;
        self.linear_2.forward(&h)
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.linear_1
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.linear_2
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))
    }
}

/// FLUX.2 `time_guidance_embed`: the timestep embedder (`timestep_embedder.*`, always present) plus —
/// on the guidance-distilled **dev** checkpoint only — a guidance embedder (`guidance_embedder.*`).
/// `temb = time_emb(σ·1000) + guidance_emb(guidance·1000)` (diffusers `Flux2TimestepGuidanceEmbeddings`,
/// no pooled-CLIP term); klein has no guidance embedder, so `temb` is the timestep embedding alone.
struct TimeGuidanceEmbed {
    timestep: SinEmbed,
    guidance: Option<SinEmbed>,
}

impl TimeGuidanceEmbed {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let timestep = SinEmbed::new(cfg, vb.pp("timestep_embedder"))?;
        // The guidance embedder exists only on dev; gate on the weight (mirrors the mlx `w.get(...)`
        // presence check) so a klein checkpoint loads without looking for absent keys.
        let guidance = if vb.contains_tensor("guidance_embedder.linear_1.weight") {
            Some(SinEmbed::new(cfg, vb.pp("guidance_embedder"))?)
        } else {
            None
        };
        Ok(Self { timestep, guidance })
    }

    /// `timestep` is fed as σ·1000 (the caller scales it). `guidance` is the raw guidance scale (e.g.
    /// 4.0); it is scaled ×1000 here (the diffusers `guidance = guidance * 1000` step) and added only
    /// when this is a dev transformer. A `Some(guidance)` on klein (no embedder) is silently ignored.
    fn forward(&self, timestep: f32, guidance: Option<f32>, device: &Device) -> Result<Tensor> {
        let mut temb = self.timestep.forward(timestep, device)?;
        if let (Some(g), Some(gemb)) = (guidance, &self.guidance) {
            temb = (temb + gemb.forward(g * 1000.0, device)?)?;
        }
        Ok(temb)
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.timestep.quantize_onto(quant, device)?;
        if let Some(g) = self.guidance.as_mut() {
            g.quantize_onto(quant, device)?;
        }
        Ok(())
    }
}

/// Global modulation: `silu(temb) → linear → split 3·sets` → `sets × (shift, scale, gate)` (each
/// `[B,1,inner]`).
struct Modulation {
    linear: QLinear,
    sets: usize,
}

impl Modulation {
    fn new(cfg: &Flux2Config, sets: usize, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            linear: vb.linear(inner, 3 * sets * inner, "linear", false)?,
            sets,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.linear
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))
    }

    fn forward(&self, temb: &Tensor) -> Result<Vec<(Tensor, Tensor, Tensor)>> {
        let m = self.linear.forward(&temb.silu()?)?.unsqueeze(1)?; // [B,1,3·sets·inner]
        let inner = m.dim(D::Minus1)? / (3 * self.sets);
        let mut out = Vec::with_capacity(self.sets);
        for i in 0..self.sets {
            let base = 3 * i * inner;
            let shift = m.narrow(D::Minus1, base, inner)?;
            let scale = m.narrow(D::Minus1, base + inner, inner)?;
            let gate = m.narrow(D::Minus1, base + 2 * inner, inner)?;
            out.push((shift, scale, gate));
        }
        Ok(out)
    }
}

/// Joint attention for a double block: separate img/txt q/k/v with per-head q/k RMSNorm, attention
/// over the concatenated `[txt, img]` sequence with interleaved RoPE, split back.
struct DoubleAttention {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    add_q: QLinear,
    add_k: QLinear,
    add_v: QLinear,
    to_add_out: QLinear,
    norm_added_q: RmsNorm,
    norm_added_k: RmsNorm,
    heads: usize,
    head_dim: usize,
}

impl DoubleAttention {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        let hd = cfg.head_dim;
        Ok(Self {
            to_q: vb.linear(inner, inner, "to_q", false)?,
            to_k: vb.linear(inner, inner, "to_k", false)?,
            to_v: vb.linear(inner, inner, "to_v", false)?,
            // `to_out.0`: the packed `.scales`/`.biases` siblings sit under the same dotted prefix, so
            // pass the full `to_out.0` base to `linear` (never `.pp("0")` past the sibling — the
            // sc-8670 remap trap the story flags).
            to_out: vb.linear(inner, inner, "to_out.0", false)?,
            norm_q: vb.rms_norm(hd, RMS_EPS, "norm_q")?,
            norm_k: vb.rms_norm(hd, RMS_EPS, "norm_k")?,
            add_q: vb.linear(inner, inner, "add_q_proj", false)?,
            add_k: vb.linear(inner, inner, "add_k_proj", false)?,
            add_v: vb.linear(inner, inner, "add_v_proj", false)?,
            to_add_out: vb.linear(inner, inner, "to_add_out", false)?,
            norm_added_q: vb.rms_norm(hd, RMS_EPS, "norm_added_q")?,
            norm_added_k: vb.rms_norm(hd, RMS_EPS, "norm_added_k")?,
            heads: cfg.num_heads,
            head_dim: hd,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        for l in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
            &mut self.add_q,
            &mut self.add_k,
            &mut self.add_v,
            &mut self.to_add_out,
        ] {
            l.quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        }
        self.norm_q = rms_norm_to(&self.norm_q, RMS_EPS, device)?;
        self.norm_k = rms_norm_to(&self.norm_k, RMS_EPS, device)?;
        self.norm_added_q = rms_norm_to(&self.norm_added_q, RMS_EPS, device)?;
        self.norm_added_k = rms_norm_to(&self.norm_added_k, RMS_EPS, device)?;
        Ok(())
    }

    /// `norm_img` / `norm_txt`: the modulated, normed streams. Returns `(img_out, txt_out)`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        norm_img: &Tensor,
        norm_txt: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> GenResult<(Tensor, Tensor)> {
        let (h, hd) = (self.heads, self.head_dim);

        // img stream q/k/v
        let iq = to_heads(&self.to_q.forward(norm_img)?, h, hd, Some(&self.norm_q))?;
        let ik = to_heads(&self.to_k.forward(norm_img)?, h, hd, Some(&self.norm_k))?;
        let iv = to_heads(&self.to_v.forward(norm_img)?, h, hd, None)?;
        let campaign_reference = crate::sc20686_observer::record_flux_kv_created(&ik, &iv);
        // txt stream q/k/v
        let tq = to_heads(
            &self.add_q.forward(norm_txt)?,
            h,
            hd,
            Some(&self.norm_added_q),
        )?;
        let tk = to_heads(
            &self.add_k.forward(norm_txt)?,
            h,
            hd,
            Some(&self.norm_added_k),
        )?;
        let tv = to_heads(&self.add_v.forward(norm_txt)?, h, hd, None)?;
        // Concat [txt, img] (`[positive, img, negative]` under NAG) along the sequence axis, apply
        // RoPE to the full q/k.
        let q = rows.pack(&tq, &iq, 2)?;
        let k = rows.pack(&tk, &ik, 2)?;
        let v = rows.pack(&tv, &iv, 2)?;
        let q = Flux2PosEmbed::apply(&q, cos, sin)?;
        let k = Flux2PosEmbed::apply(&k, cos, sin)?;

        let campaign_read = crate::sc20686_observer::begin_flux_kv_read(campaign_reference);
        // This is a fused joint attention over text, target-image, and reference-image tokens.
        // The observer retains its duration only as non-attributable execution context; it must
        // never be presented as isolated reference-K/V runtime.
        let o = joint_attention(&q, &k, &v, hd, attention_plan, guidance)?; // [B, S, inner]
        crate::sc20686_observer::record_flux_kv_read(campaign_read);
        let (txt_out, img_out) = rows.unpack(&o, 1)?;
        let txt_out = self.to_add_out.forward(&txt_out.contiguous()?)?;
        let img_out = self.to_out.forward(&img_out.contiguous()?)?;
        Ok((img_out, txt_out))
    }
}

/// SwiGLU feed-forward: `linear_in → swiglu → linear_out`.
struct FeedForward {
    linear_in: QLinear,
    linear_out: QLinear,
}

impl FeedForward {
    fn new(in_dim: usize, hidden: usize, vb: DitWeights<'_>) -> Result<Self> {
        Ok(Self {
            linear_in: vb.linear(in_dim, 2 * hidden, "linear_in", false)?,
            linear_out: vb.linear(hidden, in_dim, "linear_out", false)?,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.linear_in
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.linear_out
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = swiglu(&self.linear_in.forward(x)?)?;
        self.linear_out.forward(&h)
    }
}

struct DoubleBlock {
    attn: DoubleAttention,
    ff: FeedForward,
    ff_context: FeedForward,
}

impl DoubleBlock {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        let ff_hidden = (cfg.mlp_ratio * inner as f32) as usize;
        Ok(Self {
            attn: DoubleAttention::new(cfg, vb.pp("attn"))?,
            ff: FeedForward::new(inner, ff_hidden, vb.pp("ff"))?,
            ff_context: FeedForward::new(inner, ff_hidden, vb.pp("ff_context"))?,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.attn.quantize_onto(quant, device)?;
        self.ff.quantize_onto(quant, device)?;
        self.ff_context.quantize_onto(quant, device)
    }

    /// Returns `(txt, img)` (note order).
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img: &Tensor,
        txt: &Tensor,
        img_mod: &[(Tensor, Tensor, Tensor)],
        txt_mod: &[(Tensor, Tensor, Tensor)],
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> GenResult<(Tensor, Tensor)> {
        let (shift_msa, scale_msa, gate_msa) = &img_mod[0];
        let (shift_mlp, scale_mlp, gate_mlp) = &img_mod[1];
        let (c_shift_msa, c_scale_msa, c_gate_msa) = &txt_mod[0];
        let (c_shift_mlp, c_scale_mlp, c_gate_mlp) = &txt_mod[1];

        let norm_img = ln_modulate(img, scale_msa, shift_msa)?;
        let norm_txt = ln_modulate(txt, c_scale_msa, c_shift_msa)?;
        let (img_attn, txt_attn) = self.attn.forward(
            &norm_img,
            &norm_txt,
            cos,
            sin,
            attention_plan,
            rows,
            guidance,
        )?;
        let mut img = gated(img, gate_msa, &img_attn)?;
        let mut txt = gated(txt, c_gate_msa, &txt_attn)?;

        let norm_img2 = ln_modulate(&img, scale_mlp, shift_mlp)?;
        let img_ff = self.ff.forward(&norm_img2)?;
        img = gated(&img, gate_mlp, &img_ff)?;

        let norm_txt2 = ln_modulate(&txt, c_scale_mlp, c_shift_mlp)?;
        let txt_ff = self.ff_context.forward(&norm_txt2)?;
        txt = gated(&txt, c_gate_mlp, &txt_ff)?;

        Ok((txt, img))
    }
}

/// Single (fused parallel attention + SwiGLU) block: one projection produces q/k/v and the MLP input.
struct SingleBlock {
    to_qkv_mlp: QLinear,
    to_out: QLinear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    inner: usize,
    heads: usize,
    head_dim: usize,
}

impl SingleBlock {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        let mlp_hidden = cfg.single_mlp_hidden();
        let proj_out = 3 * inner + 2 * mlp_hidden;
        // The single block's projections nest under `attn.` in the diffusers checkpoint.
        let attn = vb.pp("attn");
        Ok(Self {
            to_qkv_mlp: attn.linear(inner, proj_out, "to_qkv_mlp_proj", false)?,
            to_out: attn.linear(inner + mlp_hidden, inner, "to_out", false)?,
            norm_q: attn.rms_norm(cfg.head_dim, RMS_EPS, "norm_q")?,
            norm_k: attn.rms_norm(cfg.head_dim, RMS_EPS, "norm_k")?,
            inner,
            heads: cfg.num_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.to_qkv_mlp
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.to_out
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.norm_q = rms_norm_to(&self.norm_q, RMS_EPS, device)?;
        self.norm_k = rms_norm_to(&self.norm_k, RMS_EPS, device)?;
        Ok(())
    }

    fn forward(
        &self,
        hidden: &Tensor,
        m: &(Tensor, Tensor, Tensor),
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> GenResult<Tensor> {
        let (shift, scale, gate) = m;
        let norm = ln_modulate(hidden, scale, shift)?;
        let proj = self.to_qkv_mlp.forward(&norm)?;
        let inner = self.inner;
        let qkv = proj.narrow(D::Minus1, 0, 3 * inner)?;
        let mlp = proj.narrow(D::Minus1, 3 * inner, proj.dim(D::Minus1)? - 3 * inner)?;

        let tables = candle_gen::qkv::RopeTables::new(cos, sin);
        let spec = candle_gen::qkv::AttnPrepSpec::new(self.heads, self.head_dim)
            .with_qk_norm(
                candle_gen::qkv::QkNormSpec::per_head(
                    self.norm_q.weight(),
                    self.norm_k.weight(),
                    RMS_EPS,
                )
                .with_dtype(candle_gen::qkv::NormDtype::Native),
            )
            .with_rotation_axes(candle_gen::qkv::RotationAxes::HeadMajor)
            .with_rope(candle_gen::qkv::RopeSpec {
                style: candle_gen::qkv::RopeStyle::AdjacentPair,
                q: Some(tables),
                k: Some(tables),
                rot_dims: None,
                dtype: candle_gen::qkv::RopeDtype::RestoreInput,
            });
        let heads = candle_gen::qkv::prepare(candle_gen::qkv::QkvSource::Packed(&qkv), &spec)?;
        let attn = joint_attention(
            &heads.q,
            &heads.k,
            &heads.v,
            self.head_dim,
            attention_plan,
            guidance,
        )?; // [B,S,inner]

        let mlp = swiglu(&mlp)?; // [B,S,mlp_hidden]
        let cat = Tensor::cat(&[&attn, &mlp], D::Minus1)?;
        let attn_output = self.to_out.forward(&cat)?;
        Ok(gated(hidden, gate, &attn_output)?)
    }
}

/// AdaLayerNorm-Continuous output head: `silu(temb) → linear → (scale, shift)`, then
/// `(1+scale)·LN(x) + shift`.
struct NormOut {
    linear: QLinear,
}

impl NormOut {
    fn new(cfg: &Flux2Config, vb: DitWeights<'_>) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            linear: vb.linear(inner, 2 * inner, "linear", false)?,
        })
    }

    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.linear
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))
    }

    fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let p = self.linear.forward(&temb.silu()?)?.unsqueeze(1)?; // [B,1,2·inner]
        let inner = p.dim(D::Minus1)? / 2;
        let scale = p.narrow(D::Minus1, 0, inner)?; // scale first
        let shift = p.narrow(D::Minus1, inner, inner)?;
        ln_modulate(x, &scale, &shift)
    }
}

/// The FLUX.2 MMDiT.
/// Per-render `[txt, img]` RoPE-table cache key (sc-8992): the tables depend only on the fixed
/// `img_ids`/`txt_ids` geometry (not σ / the current latent), so they are identical across every
/// denoise step (×2 under CFG) and rebuilt only when the ids change.
type Flux2RopeKey = (Vec<[i64; 4]>, Vec<[i64; 4]>);

enum Flux2Blocks {
    Resident {
        double: Vec<DoubleBlock>,
        single: Vec<SingleBlock>,
    },
    Streamed {
        weights: VarBuilder<'static>,
        config: Box<Flux2Config>,
        quant: Option<Quant>,
        target_device: Device,
    },
}

pub struct Flux2Transformer {
    x_embedder: QLinear,
    context_embedder: QLinear,
    time_embed: TimeGuidanceEmbed,
    mod_img: Modulation,
    mod_txt: Modulation,
    mod_single: Modulation,
    blocks: Flux2Blocks,
    norm_out: NormOut,
    proj_out: QLinear,
    pos_embed: Flux2PosEmbed,
    device: Device,
    /// `Mutex` (not `RefCell`) because the transformer is shared as `Arc<Flux2Transformer>` and must
    /// stay `Send + Sync`. Contended only within a single render; the lock is held only to swap handles.
    rope_cache: GeometryCache<Flux2RopeKey, (Tensor, Tensor)>,
}

impl Flux2Transformer {
    pub fn new(cfg: &Flux2Config, vb: VarBuilder<'static>) -> Result<Self> {
        Self::new_with_blocks(cfg, DitWeights::Vb(vb), false, None, None)
    }

    /// Build resident from a **planned single-file** weight source (sc-21485): the shared
    /// logical-weight reader hands each projection back as Dense or `PackedNvfp4`, and this
    /// constructor tree consumes either through [`DitWeights`]. Block streaming and load-time
    /// quant folding do not apply to this source (the packed rows are already quantized).
    pub(crate) fn new_planned(
        cfg: &Flux2Config,
        src: &crate::single_file::PlannedDitWeights,
    ) -> Result<Self> {
        Self::new_with_blocks(
            cfg,
            DitWeights::Planned {
                src,
                prefix: String::new(),
            },
            false,
            None,
            None,
        )
    }

    pub fn visit_adaptable_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        visitor("x_embedder", &mut self.x_embedder)?;
        visitor("context_embedder", &mut self.context_embedder)?;
        visitor(
            "time_guidance_embed.timestep_embedder.linear_1",
            &mut self.time_embed.timestep.linear_1,
        )?;
        visitor(
            "time_guidance_embed.timestep_embedder.linear_2",
            &mut self.time_embed.timestep.linear_2,
        )?;
        if let Some(guidance) = &mut self.time_embed.guidance {
            visitor(
                "time_guidance_embed.guidance_embedder.linear_1",
                &mut guidance.linear_1,
            )?;
            visitor(
                "time_guidance_embed.guidance_embedder.linear_2",
                &mut guidance.linear_2,
            )?;
        }
        visitor(
            "double_stream_modulation_img.linear",
            &mut self.mod_img.linear,
        )?;
        visitor(
            "double_stream_modulation_txt.linear",
            &mut self.mod_txt.linear,
        )?;
        visitor(
            "single_stream_modulation.linear",
            &mut self.mod_single.linear,
        )?;
        match &mut self.blocks {
            Flux2Blocks::Resident { double, single } => {
                for (index, block) in double.iter_mut().enumerate() {
                    let prefix = format!("transformer_blocks.{index}");
                    for (name, linear) in [
                        ("to_q", &mut block.attn.to_q),
                        ("to_k", &mut block.attn.to_k),
                        ("to_v", &mut block.attn.to_v),
                        ("to_out.0", &mut block.attn.to_out),
                        ("add_q_proj", &mut block.attn.add_q),
                        ("add_k_proj", &mut block.attn.add_k),
                        ("add_v_proj", &mut block.attn.add_v),
                        ("to_add_out", &mut block.attn.to_add_out),
                    ] {
                        visitor(&format!("{prefix}.attn.{name}"), linear)?;
                    }
                    visitor(&format!("{prefix}.ff.linear_in"), &mut block.ff.linear_in)?;
                    visitor(&format!("{prefix}.ff.linear_out"), &mut block.ff.linear_out)?;
                    visitor(
                        &format!("{prefix}.ff_context.linear_in"),
                        &mut block.ff_context.linear_in,
                    )?;
                    visitor(
                        &format!("{prefix}.ff_context.linear_out"),
                        &mut block.ff_context.linear_out,
                    )?;
                }
                for (index, block) in single.iter_mut().enumerate() {
                    let prefix = format!("single_transformer_blocks.{index}.attn");
                    visitor(&format!("{prefix}.to_qkv_mlp_proj"), &mut block.to_qkv_mlp)?;
                    visitor(&format!("{prefix}.to_out"), &mut block.to_out)?;
                }
            }
            Flux2Blocks::Streamed { .. } => {
                candle_gen::candle_core::bail!(
                    "FLUX.2 adapters require resident transformer blocks; disable block streaming"
                )
            }
        }
        visitor("norm_out.linear", &mut self.norm_out.linear)?;
        visitor("proj_out", &mut self.proj_out)
    }

    /// Build only the non-block FLUX.2 trunk and retain host-backed block weights. Each forward
    /// materializes one admitted window, executes it, synchronizes, and releases it before advancing.
    pub fn new_block_streamed(
        cfg: &Flux2Config,
        vb: VarBuilder<'static>,
        quant: Option<Quant>,
        target_device: Device,
    ) -> Result<Self> {
        Self::new_with_blocks(cfg, DitWeights::Vb(vb), true, quant, Some(target_device))
    }

    fn new_with_blocks(
        cfg: &Flux2Config,
        vb: DitWeights<'_>,
        stream_blocks: bool,
        quant: Option<Quant>,
        target_device: Option<Device>,
    ) -> Result<Self> {
        let inner = cfg.inner_dim();
        let blocks = if stream_blocks {
            let DitWeights::Vb(weights) = &vb else {
                candle_gen::candle_core::bail!(
                    "FLUX.2 block streaming requires a VarBuilder-backed transformer tier; the \
                     planned single-file source is resident-only"
                )
            };
            Flux2Blocks::Streamed {
                weights: weights.clone(),
                config: Box::new(*cfg),
                quant,
                target_device: target_device.clone().unwrap_or_else(|| vb.device()),
            }
        } else {
            let mut double = Vec::with_capacity(cfg.num_double_layers);
            for i in 0..cfg.num_double_layers {
                double.push(DoubleBlock::new(cfg, vb.pp("transformer_blocks").pp(i))?);
            }
            let mut single = Vec::with_capacity(cfg.num_single_layers);
            for i in 0..cfg.num_single_layers {
                single.push(SingleBlock::new(
                    cfg,
                    vb.pp("single_transformer_blocks").pp(i),
                )?);
            }
            Flux2Blocks::Resident { double, single }
        };
        let mut transformer = Self {
            x_embedder: vb.linear(cfg.in_channels, inner, "x_embedder", false)?,
            context_embedder: vb.linear(
                cfg.joint_attention_dim,
                inner,
                "context_embedder",
                false,
            )?,
            time_embed: TimeGuidanceEmbed::new(cfg, vb.pp("time_guidance_embed"))?,
            mod_img: Modulation::new(cfg, 2, vb.pp("double_stream_modulation_img"))?,
            mod_txt: Modulation::new(cfg, 2, vb.pp("double_stream_modulation_txt"))?,
            mod_single: Modulation::new(cfg, 1, vb.pp("single_stream_modulation"))?,
            blocks,
            norm_out: NormOut::new(cfg, vb.pp("norm_out"))?,
            proj_out: vb.linear(inner, cfg.out_channels, "proj_out", false)?,
            pos_embed: Flux2PosEmbed::new(cfg),
            device: vb.device(),
            rope_cache: GeometryCache::new(1),
        };
        if stream_blocks {
            if let Some(quant) = quant {
                let device = target_device
                    .as_ref()
                    .expect("streamed transformer target device");
                transformer.quantize_non_blocks(quant, device)?;
            }
        }
        Ok(transformer)
    }

    /// Build (or reuse) the `[txt, img]` RoPE `(cos, sin)` tables for this render's fixed geometry
    /// (sc-8992). Recomputed only when `img_ids`/`txt_ids` change vs the cached entry; otherwise the
    /// Arc-backed handles are cloned. The construction is identical to computing it inline, so every
    /// step remains byte-identical.
    fn rope_tables(&self, img_ids: &[[i64; 4]], txt_ids: &[[i64; 4]]) -> Result<(Tensor, Tensor)> {
        self.rope_cache.get_or_build_by(
            |(img, txt)| img.as_slice() == img_ids && txt.as_slice() == txt_ids,
            || (img_ids.to_vec(), txt_ids.to_vec()),
            || {
                let (txt_cos, txt_sin) = self.pos_embed.cos_sin(txt_ids, &self.device)?;
                let (img_cos, img_sin) = self.pos_embed.cos_sin(img_ids, &self.device)?;
                let cos = Tensor::cat(&[&txt_cos, &img_cos], 0)?;
                let sin = Tensor::cat(&[&txt_sin, &img_sin], 0)?;
                Ok((cos, sin))
            },
        )
    }

    /// Fold every projection to `Q4_0`/`Q8_0` **onto `device`** and carry the full-precision norms
    /// there too (CPU-staged dev quant path, sc-7457). Call after building the dense transformer on
    /// the CPU; afterwards the transformer's compute device is `device` (the GPU). Idempotent per
    /// `QLinear`. The affine-free LayerNorms hold no weights, and `pos_embed` builds its RoPE tables on
    /// `self.device` at forward time, so updating `self.device` is enough to move them.
    pub fn quantize(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.quantize_non_blocks(quant, device)?;
        if let Flux2Blocks::Resident { double, single } = &mut self.blocks {
            for b in double {
                b.quantize_onto(quant, device)?;
            }
            for b in single {
                b.quantize_onto(quant, device)?;
            }
        }
        Ok(())
    }

    fn quantize_non_blocks(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.x_embedder
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.context_embedder
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.time_embed.quantize_onto(quant, device)?;
        self.mod_img.quantize_onto(quant, device)?;
        self.mod_txt.quantize_onto(quant, device)?;
        self.mod_single.quantize_onto(quant, device)?;
        self.norm_out.quantize_onto(quant, device)?;
        self.proj_out
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        self.device = device.clone();
        // The RoPE cache pins tables on the old device; drop it so the next forward rebuilds on
        // `device` (sc-8992). Empty at load anyway, but keep this correct if quantize ever runs after
        // a warmup forward.
        self.rope_cache.clear();
        Ok(())
    }

    /// Declarative MMDiT [`BlockStackLayout`] for FLUX.2 given block counts and streamability.
    ///
    /// Falls back to a single-group layout when either sibling group has count `0` (mirroring
    /// `candle-gen-flux`'s single-group fallback).
    pub fn block_stack_layout_for(
        double_blocks: usize,
        single_blocks: usize,
        streamable: bool,
    ) -> BlockStackLayout {
        match (double_blocks, single_blocks) {
            (d, s) if d > 0 && s > 0 => BlockStackLayout::mmdit(
                "flux2",
                "transformer_blocks.",
                d,
                "single_transformer_blocks.",
                s,
                streamable,
            ),
            (d, 0) if d > 0 => BlockStackLayout::single_group(
                "flux2",
                BlockGroupLayout::new(
                    "double_blocks",
                    "transformer_blocks.",
                    BlockGroupKind::DoubleStream,
                    d,
                )
                .with_streamable(streamable)
                .with_perturbation(true),
            ),
            (0, s) if s > 0 => BlockStackLayout::single_group(
                "flux2",
                BlockGroupLayout::new(
                    "single_blocks",
                    "single_transformer_blocks.",
                    BlockGroupKind::SingleStream,
                    s,
                )
                .with_streamable(streamable)
                .with_perturbation(true),
            ),
            _ => BlockStackLayout::mmdit(
                "flux2",
                "transformer_blocks.",
                double_blocks,
                "single_transformer_blocks.",
                single_blocks,
                streamable,
            ),
        }
    }

    /// Declarative MMDiT [`BlockStackLayout`] describing FLUX.2's double and single block stacks
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        let (double_count, single_count, streamable) = match &self.blocks {
            Flux2Blocks::Resident { double, single } => (double.len(), single.len(), false),
            Flux2Blocks::Streamed { config, .. } => {
                (config.num_double_layers, config.num_single_layers, true)
            }
        };
        Self::block_stack_layout_for(double_count, single_count, streamable)
    }

    /// Predict velocity. `hidden_states` `[B, seq_img, 128]`, `encoder_hidden_states`
    /// `[B, seq_txt, joint]`, `img_ids`/`txt_ids` the 4-axis position ids, `timestep` = `σ·1000`.
    /// `guidance` is the raw embedded-guidance scale for the guidance-distilled **dev** path (e.g.
    /// 4.0), or `None` for klein (distilled / true-CFG); it is ignored unless this transformer carries
    /// the dev guidance embedder.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
    ) -> Result<Tensor> {
        self.forward_with_memory(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )),
            usize::MAX,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> GenResult<Tensor> {
        self.forward_with_memory_pag(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            attention_plan,
            transformer_window,
            cancel,
            None,
            None,
        )
    }

    /// [`Self::forward_with_memory`] with PAG `(layers, target rows)`, or active NAG (which refuses
    /// active PAG).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag: Option<(&[u32], usize)>,
        nag: Option<Flux2Nag<'_>>,
    ) -> GenResult<Tensor> {
        self.forward_inner(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            None,
            attention_plan,
            transformer_window,
            cancel,
            pag,
            nag,
        )
    }

    /// FLUX.2-dev Fun-Controlnet-Union forward (sc-7460/sc-2292): [`Self::forward`] plus a VACE control
    /// branch. `control = (branch, control_context, scale)` — the branch's per-block hints are computed
    /// once from the post-embedder image+caption streams and added to the base image stream after each
    /// base double block in `branch.places`, scaled by `scale`. At `scale = 0` the result is
    /// byte-identical to the base forward (the parity self-check).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_control(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control: (&Flux2ControlBranch, &Tensor, f32),
    ) -> Result<Tensor> {
        self.forward_with_control_memory(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                candle_gen::ATTN_SCORES_BUDGET as u64,
                false,
            )),
            usize::MAX,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_control_memory(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control: (&Flux2ControlBranch, &Tensor, f32),
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> GenResult<Tensor> {
        self.forward_with_control_memory_pag(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control,
            attention_plan,
            transformer_window,
            cancel,
            None,
            None,
        )
    }

    /// [`Self::forward_with_control_memory`] with PAG layers, or active NAG (which refuses active
    /// PAG). The control branch reads the positive caption only.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_control_memory_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control: (&Flux2ControlBranch, &Tensor, f32),
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_layers: Option<&[u32]>,
        nag: Option<Flux2Nag<'_>>,
    ) -> GenResult<Tensor> {
        let target_seq = hidden_states.dim(1)?;
        self.forward_inner(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            Some(control),
            attention_plan,
            transformer_window,
            cancel,
            pag_layers.map(|layers| (layers, target_seq)),
            nag,
        )
    }

    /// Embed the caption stream and build the RoPE tables of one forward, binding active NAG: the
    /// negative caption joins the text stream as `[positive, negative]` and its RoPE rows follow the
    /// image's. Returns `(txt, cos, sin, rows)`.
    #[allow(clippy::type_complexity)]
    fn bind_rows<'a>(
        &self,
        img: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        nag: Option<Flux2Nag<'a>>,
        pag_active: bool,
    ) -> GenResult<(Tensor, Tensor, Tensor, BoundRows<'a>)> {
        let txt = self
            .context_embedder
            .forward(&encoder_hidden_states.to_dtype(DType::F32)?)?;
        // RoPE table over the [txt, img] sequence. Step-invariant (fixed ids), so cached per render
        // and reused across every step / CFG pass (sc-8992).
        let (cos, sin) = self.rope_tables(img_ids, txt_ids)?;
        let rows = JointRows::plain(txt.dim(1)?, img.dim(1)?);
        let Some(nag) = nag else {
            return Ok((
                txt,
                cos,
                sin,
                BoundRows {
                    rows,
                    nag: None,
                    text_rows_for_pag: rows.positive,
                },
            ));
        };
        if pag_active {
            return Err(candle_gen::CandleError::Unsupported(
                "flux2: NAG cannot be combined with active PAG".into(),
            ));
        }
        let (batch, negative_rows, width) = nag.negative.dims3()?;
        if negative_rows != nag.negative_ids.len() {
            return Err(candle_gen::CandleError::Msg(format!(
                "flux2: NAG negative caption has {negative_rows} rows but {} position ids",
                nag.negative_ids.len()
            )));
        }
        let negative = nag.negative.to_dtype(DType::F32)?;
        let negative = if batch == txt.dim(0)? {
            negative
        } else {
            negative
                .broadcast_as((txt.dim(0)?, negative_rows, width))?
                .contiguous()?
        };
        let negative = self.context_embedder.forward(&negative)?;
        let (negative_cos, negative_sin) =
            self.pos_embed.cos_sin(nag.negative_ids, &self.device)?;
        let rows = JointRows {
            negative: negative_rows,
            ..rows
        };
        let layout = rows.nag_layout(nag.target_rows)?;
        Ok((
            Tensor::cat(&[&txt, &negative], 1)?,
            Tensor::cat(&[&cos, &negative_cos], 0)?,
            Tensor::cat(&[&sin, &negative_sin], 0)?,
            BoundRows {
                rows,
                nag: Some((layout, nag.config)),
                text_rows_for_pag: rows.positive,
            },
        ))
    }

    /// The control branch's view of a bound forward: the positive caption and its stock RoPE rows.
    fn control_view(
        bound: &BoundRows<'_>,
        txt: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if bound.nag.is_none() {
            return Ok((txt.clone(), cos.clone(), sin.clone()));
        }
        let rows = bound.rows;
        let stock = rows.positive + rows.image;
        Ok((
            txt.narrow(1, 0, rows.positive)?,
            cos.narrow(0, 0, stock)?,
            sin.narrow(0, 0, stock)?,
        ))
    }

    /// Shared body behind [`forward`](Self::forward) and [`forward_with_control`](Self::forward_with_control).
    /// `control` (when `Some`) injects the VACE control hints (dev pose, sc-7460); `None` is the plain
    /// base forward. The control hints are computed once from the post-embedder streams before the base
    /// double-block loop, then added into the base image stream after the mapped base double blocks.
    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control: Option<(&Flux2ControlBranch, &Tensor, f32)>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag: Option<(&[u32], usize)>,
        nag: Option<Flux2Nag<'_>>,
    ) -> GenResult<Tensor> {
        if matches!(self.blocks, Flux2Blocks::Streamed { .. }) {
            return self.forward_streamed_inner(
                hidden_states,
                encoder_hidden_states,
                img_ids,
                txt_ids,
                timestep,
                guidance,
                control,
                attention_plan,
                transformer_window,
                cancel,
                pag,
                nag,
            );
        }
        let temb = self.time_embed.forward(timestep, guidance, &self.device)?;
        let img = self
            .x_embedder
            .forward(&hidden_states.to_dtype(DType::F32)?)?;
        let pag_active = pag.is_some_and(|(layers, _)| !layers.is_empty());
        let (txt, cos, sin, bound) = self.bind_rows(
            &img,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            nag,
            pag_active,
        )?;

        let img_mod = self.mod_img.forward(&temb)?;
        let txt_mod = self.mod_txt.forward(&temb)?;

        // VACE control hints (sc-7460): computed once from the post-embedder image+caption streams,
        // before the base double-block loop (the fork's `forward_control`), then injected per block.
        let ctrl_injector = match control {
            Some((branch, cc, scale)) => {
                let (ctrl_txt, ctrl_cos, ctrl_sin) = Self::control_view(&bound, &txt, &cos, &sin)?;
                let hints = branch.forward_control(
                    &img,
                    &ctrl_txt,
                    cc,
                    &img_mod,
                    &txt_mod,
                    &ctrl_cos,
                    &ctrl_sin,
                    attention_plan,
                )?;
                ControlNetResidualInjector::new(
                    hints,
                    ControlResidualSchedule::MappedLayers(branch.places.clone()),
                    scale,
                )
            }
            None => ControlNetResidualInjector::empty(),
        };

        let Flux2Blocks::Resident { double, single } = &self.blocks else {
            return Err(candle_gen::CandleError::Msg(
                "flux2 streamed blocks are not yet driven".to_owned(),
            ));
        };
        let stack_layout = self.block_stack_layout();
        let stack = (stack_layout.total_blocks() > 0)
            .then(|| CandleBlockStack::new(stack_layout))
            .transpose()?;
        let double_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("double_blocks"));
        let single_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("single_blocks"));
        let target_seq = pag.map_or(0, |(_, ts)| ts);
        let mut stack_config = BlockStackConfig::resident_default().with_cancel_per_block(true);
        if let Some((layers, _)) = pag {
            if !layers.is_empty() {
                stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                    BlockPerturbationPolicy::pag_layers(layers, target_seq, BranchSet::PAG),
                );
            }
        }
        let run_double = |block: &DoubleBlock,
                          (txt, img): (Tensor, Tensor),
                          _kv: Option<&candle_gen::block_stack::ExtraKvPayload<()>>,
                          ctx: &candle_gen::block_stack::BlockHookContext<'_>|
         -> GenResult<(Tensor, Tensor)> {
            block.forward(
                &img,
                &txt,
                &img_mod,
                &txt_mod,
                &cos,
                &sin,
                attention_plan,
                bound.rows,
                bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
            )
        };
        let mut step_cache_hooks =
            candle_gen::step_cache::StepCacheDeferredTailPairSecondHooks::new(ctrl_injector);
        let (txt, img) = match (&stack, double_group) {
            (Some(stack), Some(double_group)) => {
                let (out, _) = stack.run_resident(
                    double_group,
                    double,
                    &stack_config,
                    cancel,
                    (txt, img),
                    &mut step_cache_hooks,
                    run_double,
                )?;
                out
            }
            _ => (txt, img),
        };

        let img_out = if step_cache_hooks.was_skipped() {
            img
        } else {
            let hidden = bound.rows.pack(&txt, &img, 1)?;
            let single_mod = self.mod_single.forward(&temb)?;
            let hidden = match (&stack, single_group) {
                (Some(stack), Some(single_group)) => {
                    let (out, _) = stack.run_resident(
                        single_group,
                        single,
                        &stack_config,
                        cancel,
                        hidden,
                        &mut NoopBlockHooks,
                        |block, hidden, _kv, ctx| {
                            block.forward(
                                &hidden,
                                &single_mod[0],
                                &cos,
                                &sin,
                                attention_plan,
                                bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                            )
                        },
                    )?;
                    out
                }
                _ => hidden,
            };

            let img_out = hidden.narrow(1, bound.rows.positive, bound.rows.image)?;
            step_cache_hooks.capture_final(&img_out)?;
            img_out
        };
        let img_out = self.norm_out.forward(&img_out.contiguous()?, &temb)?;
        Ok(self.proj_out.forward(&img_out)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streamed_inner(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control: Option<(&Flux2ControlBranch, &Tensor, f32)>,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag: Option<(&[u32], usize)>,
        nag: Option<Flux2Nag<'_>>,
    ) -> GenResult<Tensor> {
        let Flux2Blocks::Streamed {
            weights,
            config,
            quant,
            target_device,
        } = &self.blocks
        else {
            unreachable!("resident FLUX.2 blocks returned above")
        };
        let temb = self.time_embed.forward(timestep, guidance, &self.device)?;
        let img = self
            .x_embedder
            .forward(&hidden_states.to_dtype(DType::F32)?)?;
        let pag_active = pag.is_some_and(|(layers, _)| !layers.is_empty());
        let (txt, cos, sin, bound) = self.bind_rows(
            &img,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            nag,
            pag_active,
        )?;
        let img_mod = self.mod_img.forward(&temb)?;
        let txt_mod = self.mod_txt.forward(&temb)?;
        let ctrl_injector = match control {
            Some((branch, cc, scale)) => {
                let (ctrl_txt, ctrl_cos, ctrl_sin) = Self::control_view(&bound, &txt, &cos, &sin)?;
                let hints = branch.forward_control(
                    &img,
                    &ctrl_txt,
                    cc,
                    &img_mod,
                    &txt_mod,
                    &ctrl_cos,
                    &ctrl_sin,
                    attention_plan,
                )?;
                ControlNetResidualInjector::new(
                    hints,
                    ControlResidualSchedule::MappedLayers(branch.places.clone()),
                    scale,
                )
            }
            None => ControlNetResidualInjector::empty(),
        };

        let stack_layout = self.block_stack_layout();
        let stack = (stack_layout.total_blocks() > 0)
            .then(|| CandleBlockStack::new(stack_layout))
            .transpose()?;
        let double_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("double_blocks"));
        let single_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("single_blocks"));
        let target_seq = pag.map_or(0, |(_, ts)| ts);
        let mut stack_config =
            BlockStackConfig::windowed(transformer_window.max(1)).with_cancel_per_block(true);
        if let Some((layers, _)) = pag {
            if !layers.is_empty() {
                stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                    BlockPerturbationPolicy::pag_layers(layers, target_seq, BranchSet::PAG),
                );
            }
        }

        let mut step_cache_hooks =
            candle_gen::step_cache::StepCacheDeferredTailPairSecondHooks::new(ctrl_injector);
        let (txt, img) = match (&stack, double_group) {
            (Some(stack), Some(double_group)) => {
                let (out, _) = candle_gen::block_stack::run_streamed(
                    stack,
                    target_device,
                    double_group,
                    &stack_config,
                    cancel,
                    (txt, img),
                    &mut step_cache_hooks,
                    || Ok(weights.clone()),
                    |view, idx| {
                        let mut block = DoubleBlock::new(
                            config,
                            DitWeights::Vb(view.pp("transformer_blocks").pp(idx)),
                        )?;
                        if let Some(quant) = quant {
                            block.quantize_onto(*quant, target_device)?;
                        }
                        Ok(block)
                    },
                    |block, (txt, img), _kv, ctx| {
                        block.forward(
                            &img,
                            &txt,
                            &img_mod,
                            &txt_mod,
                            &cos,
                            &sin,
                            attention_plan,
                            bound.rows,
                            bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                        )
                    },
                )?;
                out
            }
            _ => (txt, img),
        };

        let img_out = if step_cache_hooks.was_skipped() {
            img
        } else {
            let hidden = bound.rows.pack(&txt, &img, 1)?;
            let single_mod = self.mod_single.forward(&temb)?;
            let hidden = match (&stack, single_group) {
                (Some(stack), Some(single_group)) => {
                    let (out, _) = candle_gen::block_stack::run_streamed(
                        stack,
                        target_device,
                        single_group,
                        &stack_config,
                        cancel,
                        hidden,
                        &mut NoopBlockHooks,
                        || Ok(weights.clone()),
                        |view, idx| {
                            let mut block = SingleBlock::new(
                                config,
                                DitWeights::Vb(view.pp("single_transformer_blocks").pp(idx)),
                            )?;
                            if let Some(quant) = quant {
                                block.quantize_onto(*quant, target_device)?;
                            }
                            Ok(block)
                        },
                        |block, hidden, _kv, ctx| {
                            block.forward(
                                &hidden,
                                &single_mod[0],
                                &cos,
                                &sin,
                                attention_plan,
                                bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                            )
                        },
                    )?;
                    out
                }
                _ => hidden,
            };
            let img_out = hidden.narrow(1, bound.rows.positive, bound.rows.image)?;
            step_cache_hooks.capture_final(&img_out)?;
            img_out
        };
        let img_out = self.norm_out.forward(&img_out.contiguous()?, &temb)?;
        Ok(self.proj_out.forward(&img_out)?)
    }
}

// ---- sc-7460: FLUX.2-dev Fun-Controlnet-Union (VACE-style strict pose) -------------------------
//
// Port of `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union` (`videox_fun/models/flux2_transformer2d_control.py`),
// mirroring the merged mlx-gen control branch (sc-2292): a VACE-style ControlNet on the FIRST 4 of
// dev's 8 base double blocks (`control_layers = range(0, num_double_layers, 2) = [0, 2, 4, 6]`). A
// `control_img_in` patch embedder maps the packed control context (control latent 128 + zero mask 4 +
// zero inpaint latent 128 = 260) into the inner dim; N control double blocks thread an internal
// `(c_image, txt)` pair — block 0 seeds `c = before_proj(c) + img_embed`, each runs a full base
// double-block forward and emits `after_proj(c)` as its hint — and the hints are added into the base
// image stream after the matching base double blocks, scaled by `control_context_scale`. The control
// blocks reuse the base `double_stream_modulation_{img,txt}` + RoPE (passed through); the threaded
// `txt` is local to the control stack (the base caption stream is untouched).

/// In-features of `control_img_in` = the packed control-context width: control latent 128, a zero
/// inpaint mask 4, and a zero inpaint latent 128 → 260, per `pipeline_flux2_control.py`
/// (`torch.concat([control_latents, mask_condition, inpaint_latent], dim=2)`). The union ControlNet's
/// pose-only layout zeros the mask + inpaint, leaving the VAE-encoded pose skeleton in `control_latents`.
pub const CONTROL_IN_DIM: usize = 260;

/// One VACE control block: a full FLUX.2 double block (its own attn / ff / ff_context weights) plus
/// the `after_proj` hint projection (every block) and `before_proj` (block 0 only) seeding the control
/// branch from the base image embedding. Port of `Flux2ControlTransformerBlock`. All three control
/// Linears are bias-carrying.
struct Flux2ControlBlock {
    base: DoubleBlock,
    /// `before_proj(c) + img_embed` seeds block 0 (`None` for the rest).
    before_proj: Option<QLinear>,
    /// `after_proj(c)` — the per-block hint added into the base image stream.
    after_proj: QLinear,
}

impl Flux2ControlBlock {
    fn new(cfg: &Flux2Config, vb: VarBuilder<'static>, has_before_proj: bool) -> Result<Self> {
        let inner = cfg.inner_dim();
        // The control block's attn/ff/ff_context keys match a base double block 1:1 (diffusers naming,
        // `attn.to_out.0` read natively by `DoubleBlock`); load dense, quantized in place after load.
        let base = DoubleBlock::new(cfg, DitWeights::Vb(vb.clone()))?;
        let after_proj = QLinear::linear_detect(inner, inner, &vb, "after_proj", true)?;
        let before_proj = if has_before_proj {
            Some(QLinear::linear_detect(
                inner,
                inner,
                &vb,
                "before_proj",
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            base,
            before_proj,
            after_proj,
        })
    }

    /// Quantize the block's base double block + the `after_proj`/`before_proj` projections **onto**
    /// `device` (all `% 32 == 0`). The only control Linear left dense is `control_img_in` (260
    /// in-features), handled in [`Flux2ControlBranch::quantize`].
    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.base.quantize_onto(quant, device)?;
        self.after_proj
            .quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        if let Some(bp) = &mut self.before_proj {
            bp.quantize_component(quant, ComponentFold::Int8FastOnto(device))?;
        }
        Ok(())
    }
}

/// The FLUX.2-dev Fun-Controlnet-Union control branch (sc-7460): the `control_img_in` patch embedder
/// plus the N control blocks injecting hints into the base double blocks at `control_layers`. Built
/// from the Fun-Controlnet-Union checkpoint and driven by [`Flux2Transformer::forward_with_control`].
pub struct Flux2ControlBranch {
    /// `control_img_in`: 260 → inner. Kept **dense** (260 in-features is not a multiple of the
    /// Q4_0/Q8_0 block size 32), matching the fork's `nn.quantize` predicate. Bias-carrying.
    control_img_in: QLinear,
    blocks: Vec<Flux2ControlBlock>,
    /// Base double-block indices each control block injects into (`control_layers`); `places[n]` is
    /// the base index for hint `n` (`[0, 2, 4, 6]` for dev's 8 double blocks).
    places: Vec<usize>,
}

/// Shared conditioning module specification for FLUX.2 ControlNet-Union (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the Candle control denoise loop
/// executes two-phase `low_res_start`.
pub fn flux2_controlnet_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::controlnet("flux2_controlnet_union", BoundaryRebuildSupport::Supported)
}

/// Shared conditioning module specification for FLUX.2 own-geometry reference-token concatenation
/// (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the Candle edit denoise loop
/// executes two-phase `low_res_start`.
pub fn flux2_ref_concat_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::reference_concat(
        "flux2_ref_concat",
        ReferenceConcatMode::OwnGeometry,
        BoundaryRebuildSupport::Supported,
        vec![
            candle_gen::gen_core::ConditioningKind::Reference,
            candle_gen::gen_core::ConditioningKind::MultiReference,
        ],
    )
}

impl Flux2ControlBranch {
    /// Build from the Fun-Controlnet-Union checkpoint VarBuilder. Keys are un-prefixed for a real
    /// checkpoint (`control_img_in.*`, `control_transformer_blocks.{i}.*`). `control_layers =
    /// range(0, num_double_layers, 2)`.
    pub fn new(cfg: &Flux2Config, vb: VarBuilder<'static>) -> Result<Self> {
        let inner = cfg.inner_dim();
        let places = cfg.control_layer_places();
        let control_img_in =
            QLinear::linear_detect(CONTROL_IN_DIM, inner, &vb, "control_img_in", true)?;
        let mut blocks = Vec::with_capacity(places.len());
        for i in 0..places.len() {
            blocks.push(Flux2ControlBlock::new(
                cfg,
                vb.pp("control_transformer_blocks").pp(i),
                i == 0,
            )?);
        }
        Ok(Self {
            control_img_in,
            blocks,
            places,
        })
    }

    /// Quantize the control blocks (+ their `after_proj`/`before_proj`) **onto** `device`;
    /// `control_img_in` stays dense and is moved to `device`.
    pub fn quantize(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.control_img_in.to_device(device)?;
        for b in &mut self.blocks {
            b.quantize_onto(quant, device)?;
        }
        Ok(())
    }

    /// Run the control stack → per-block hints (the fork's `forward_control`). `img_embed`/`txt_embed`
    /// are the post-embedder base streams; `control_context` is the packed 260-ch control context;
    /// `img_mod`/`txt_mod`/`cos`/`sin` are the shared base double-stream modulation + RoPE (the control
    /// blocks reuse the base modulation, per the fork). The threaded `txt` is local to the control
    /// stack — only the image-stream hints leave.
    #[allow(clippy::too_many_arguments)]
    fn forward_control(
        &self,
        img_embed: &Tensor,
        txt_embed: &Tensor,
        control_context: &Tensor,
        img_mod: &[(Tensor, Tensor, Tensor)],
        txt_mod: &[(Tensor, Tensor, Tensor)],
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
    ) -> GenResult<Vec<Tensor>> {
        let mut c = self
            .control_img_in
            .forward(&control_context.to_dtype(DType::F32)?)?;
        let mut txt = txt_embed.clone();
        let mut hints = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            if i == 0 {
                let bp = block.before_proj.as_ref().ok_or_else(|| {
                    candle_gen::candle_core::Error::Msg(
                        "flux2 control block 0 is missing before_proj".into(),
                    )
                })?;
                c = (&bp.forward(&c)? + img_embed)?;
            }
            // The base double block returns `(txt, img)`; the control image stream is `img` (`new_c`).
            let rows = JointRows::plain(txt.dim(1)?, c.dim(1)?);
            let (new_txt, new_c) = block.base.forward(
                &c,
                &txt,
                img_mod,
                txt_mod,
                cos,
                sin,
                attention_plan,
                rows,
                JointGuidance::Ordinary,
            )?;
            hints.push(block.after_proj.forward(&new_c)?);
            c = new_c;
            txt = new_txt;
        }
        Ok(hints)
    }
}

/// The FLUX.2-dev base MMDiT + its Fun-Controlnet-Union control branch (sc-7460). Composes the
/// parity-proven [`Flux2Transformer`] with a [`Flux2ControlBranch`]; [`forward`](Self::forward)
/// threads the control context + scale, and [`quantize`](Self::quantize) packs both onto the device.
pub struct Flux2ControlTransformer {
    base: Flux2Transformer,
    branch: Flux2ControlBranch,
}

impl Flux2ControlTransformer {
    pub fn new(base: Flux2Transformer, branch: Flux2ControlBranch) -> Self {
        Self { base, branch }
    }

    /// Quantize the base DiT + the control branch **onto** `device` (the dev CPU-stage path). The base
    /// is staged dense in CPU RAM and quantized onto the GPU; the control overlay is small and may be
    /// loaded dense on the GPU and quantized in place — either way `device` is the compute device.
    pub fn quantize(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.base.quantize(quant, device)?;
        self.branch.quantize(quant, device)?;
        Ok(())
    }

    /// Control forward: latent `[B, seq, in]` + text embeds + ids + timestep (σ·1000) + embedded
    /// `guidance` + packed `control_context` (260ch, same image seq as the latent) + `scale`. Returns
    /// the velocity `[B, seq_img, out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Tensor,
        control_context_scale: f32,
    ) -> Result<Tensor> {
        self.base.forward_with_control(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            (&self.branch, control_context, control_context_scale),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Tensor,
        control_context_scale: f32,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> GenResult<Tensor> {
        self.forward_with_memory_pag(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control_context,
            control_context_scale,
            attention_plan,
            transformer_window,
            cancel,
            None,
            None,
        )
    }

    /// [`Self::forward_with_memory`] with PAG layers, or active NAG (which refuses active PAG).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_pag(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Tensor,
        control_context_scale: f32,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &candle_gen::gen_core::CancelFlag,
        pag_layers: Option<&[u32]>,
        nag: Option<Flux2Nag<'_>>,
    ) -> GenResult<Tensor> {
        self.base.forward_with_control_memory_pag(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            (&self.branch, control_context, control_context_scale),
            attention_plan,
            transformer_window,
            cancel,
            pag_layers,
            nag,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_embedding_is_cos_then_sin_and_pos_zero_is_one_zero() {
        let emb = timestep_embedding(0.0, 256, &Device::Cpu).unwrap();
        assert_eq!(emb.dims(), &[1, 256]);
        let v = emb.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // t=0: all args 0 → cos 1 (first half), sin 0 (second half).
        for c in &v[..128] {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for s in &v[128..] {
            assert!(s.abs() < 1e-6);
        }
    }

    #[test]
    fn swiglu_halves_last_dim() {
        let x = Tensor::ones((1, 2, 8), DType::F32, &Device::Cpu).unwrap();
        let y = swiglu(&x).unwrap();
        assert_eq!(y.dims(), &[1, 2, 4]);
    }

    #[test]
    fn chunked_attention_matches_single_pass() {
        // Per-query-row softmax is independent, so chunking over query rows (forced via a tiny budget)
        // must match the single pass bit-for-bit — the guard for the i32-overflow fix (sc-5487).
        // Retargeted onto the shared `candle_gen::sdpa_budgeted_bhsd` (sc-9570) with this crate's exact
        // `softmax_last_dim` closure and no mask.
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 7usize, 4usize);
        let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let scale = (d as f64).powf(-0.5);
        let sm = |x: &Tensor| softmax_last_dim(x);
        // Huge budget → single pass; tiny budget (1) → chunked into single-row blocks; a MID-SIZE
        // budget forces multi-row chunks + a remainder (block=3 over s=7 → 3,3,1) — the sc-9116
        // test-hardening ask (a single-row chunk can hide an off-by-one the multi-row path would trip).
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

    #[test]
    fn modulate_is_one_plus_scale() {
        let norm = Tensor::ones((1, 2, 4), DType::F32, &Device::Cpu).unwrap();
        let scale = Tensor::zeros((1, 1, 4), DType::F32, &Device::Cpu).unwrap();
        let shift = Tensor::ones((1, 1, 4), DType::F32, &Device::Cpu).unwrap();
        // (1+0)*1 + 1 = 2
        let out = modulate(&norm, &scale, &shift).unwrap();
        let v = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for x in v {
            assert!((x - 2.0).abs() < 1e-6);
        }
    }

    /// The private FLUX.2 PAG split this crate carried before SW-7518, kept verbatim as the oracle of
    /// the shared [`AttnPerturbation::PagPrefix`] composition that replaced it.
    #[allow(clippy::too_many_arguments)]
    fn retired_pag_split(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        txt_seq: usize,
        target_seq: usize,
        head_dim: usize,
        plan: AttentionPlan<'_>,
    ) -> GenResult<Tensor> {
        let (b, h, q_seq, d) = q.dims4()?;
        let scale = (head_dim as f64).powf(-0.5);
        let q_txt = q.narrow(2, 0, txt_seq)?.contiguous()?;
        let o_txt =
            candle_gen::sdpa_planned_bhsd(&q_txt, k, v, scale, None, softmax_last_dim, plan)?
                .transpose(1, 2)?
                .reshape((b, txt_seq, h * d))?;
        let o_target = v
            .narrow(2, txt_seq, target_seq)?
            .transpose(1, 2)?
            .reshape((b, target_seq, h * d))?
            .to_dtype(o_txt.dtype())?;
        let target_end = txt_seq + target_seq;
        if q_seq > target_end {
            let ref_seq = q_seq - target_end;
            let q_ref = q.narrow(2, target_end, ref_seq)?.contiguous()?;
            let o_ref =
                candle_gen::sdpa_planned_bhsd(&q_ref, k, v, scale, None, softmax_last_dim, plan)?
                    .transpose(1, 2)?
                    .reshape((b, ref_seq, h * d))?;
            Ok(Tensor::cat(&[&o_txt, &o_target, &o_ref], 1)?)
        } else {
            Ok(Tensor::cat(&[&o_txt, &o_target], 1)?)
        }
    }

    fn bits(t: &Tensor) -> Vec<u64> {
        match t.dtype() {
            DType::F64 => t
                .flatten_all()
                .unwrap()
                .to_vec1::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect(),
            _ => t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(|x| u64::from(x.to_bits()))
                .collect(),
        }
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_split() {
        let dev = Device::Cpu;
        // Text + target alone, and text + target + references (the edit order); FLUX.2's head width.
        // The DiT attends in f32 (every stream is cast to f32 before the blocks), where the shared
        // op's `1/sqrt(d)` and the retired `d^-0.5` round to the same scale.
        for (txt_seq, target_seq, ref_seq) in [(3usize, 4usize, 0usize), (5, 6, 7), (0, 3, 2)] {
            let (b, h, d) = (1usize, 2usize, 128usize);
            let s = txt_seq + target_seq + ref_seq;
            {
                let dtype = DType::F32;
                let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                for budget in [u64::MAX, 11] {
                    let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                        budget, false,
                    ));
                    let retired =
                        retired_pag_split(&q, &k, &v, txt_seq, target_seq, d, plan).unwrap();
                    let shared = joint_attention(
                        &q,
                        &k,
                        &v,
                        d,
                        plan,
                        JointGuidance::Pag {
                            text_rows: txt_seq,
                            target_rows: target_seq,
                        },
                    )
                    .unwrap();
                    assert_eq!(retired.dims(), shared.dims());
                    assert_eq!(retired.dtype(), shared.dtype());
                    assert_eq!(
                        bits(&retired),
                        bits(&shared),
                        "txt {txt_seq} target {target_seq} refs {ref_seq} {dtype:?} budget {budget}"
                    );
                }
            }
        }
    }

    /// The SW-7518 FLUX.2 PAG composition this crate carried until SW-F405 (the text and target
    /// rows through the shared [`AttnPerturbation::PagPrefix`] over a pre-sliced text `q`, the
    /// reference rows through a second family SDPA call, concatenated), kept verbatim as the oracle
    /// of the single shared [`PagSpan`] call.
    fn retired_pag_prefix_composition(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        head_dim: usize,
        plan: AttentionPlan<'_>,
        text_rows: usize,
        target_rows: usize,
    ) -> GenResult<Tensor> {
        let out = {
            let q_seq = q.dim(2)?;
            let end = (text_rows + target_rows).min(q_seq);
            let q_text = q.narrow(2, 0, text_rows)?.contiguous()?;
            // `[attended text ; V of every later row]`, of which the target rows are kept.
            let prefix = AttentionOp::attend(
                AttnInputs::new(&q_text, k, v),
                AttnPolicy::dense().with_plan(plan).with_perturbation(
                    AttnPerturbation::PagPrefix {
                        prefix_len: text_rows,
                    },
                ),
            )?
            .narrow(2, 0, end)?;
            if q_seq > end {
                let q_ref = q.narrow(2, end, q_seq - end)?.contiguous()?;
                let scale = (head_dim as f64).powf(-0.5);
                let refs = candle_gen::sdpa_planned_bhsd(
                    &q_ref,
                    k,
                    v,
                    scale,
                    None,
                    softmax_last_dim,
                    plan,
                )?;
                Tensor::cat(&[&prefix, &refs], 2)?
            } else {
                prefix
            }
        };
        Ok(candle_gen::qkv::merge_heads(&out)?)
    }

    /// The single shared [`PagSpan`] call is bit-identical to the retired two-call composition:
    /// text + target, the edit order with references, no text rows, and a target span that runs
    /// past the sequence, unbounded and query-chunked. The DiT attends in F32 (every stream is cast
    /// to F32 before the blocks), the dtype Candle's CPU matmul runs.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        let dev = Device::Cpu;
        let (b, h, d) = (1usize, 2usize, 128usize);
        for (text, target, refs, declared_target) in [
            (3usize, 4usize, 0usize, 4usize),
            (5, 6, 7, 6),
            (0, 3, 2, 3),
            (3, 4, 0, 9),
        ] {
            let s = text + target + refs;
            {
                let dtype = DType::F32;
                let random = || {
                    Tensor::randn(0f32, 1f32, (b, h, s, d), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                };
                let (q, k, v) = (random(), random(), random());
                for budget in [u64::MAX, 11] {
                    let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                        budget, false,
                    ));
                    let retired =
                        retired_pag_prefix_composition(&q, &k, &v, d, plan, text, declared_target)
                            .unwrap();
                    let shared = __model_proof_output!(joint_attention(
                        &q,
                        &k,
                        &v,
                        d,
                        plan,
                        JointGuidance::Pag {
                            text_rows: text,
                            target_rows: declared_target,
                        },
                    ))
                    .unwrap();
                    let case =
                        format!("text {text} target {target} refs {refs} {dtype:?} {budget}");
                    assert_eq!(retired.dims(), shared.dims(), "{case}");
                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                    assert_eq!(bits(&retired), bits(&shared), "{case}");
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition"
        );
    }

    #[test]
    fn joint_rows_declare_target_guided_and_references_shared() {
        let rows = JointRows {
            positive: 3,
            image: 7,
            negative: 2,
        };
        let layout = rows.nag_layout(4).unwrap();
        assert_eq!(layout.target_rows(), 4);
        // Both branches see the 3 reference rows as keys: positive `[pos, img]`, negative
        // `[img, neg]`; reference queries attend in the positive branch only.
        assert_eq!(layout.branch_shapes(), [(10, 10), (6, 9)]);
        let dev = Device::Cpu;
        let text = Tensor::arange(0f32, 5.0, &dev)
            .unwrap()
            .reshape((1, 5, 1))
            .unwrap();
        let image = Tensor::arange(10f32, 17.0, &dev)
            .unwrap()
            .reshape((1, 7, 1))
            .unwrap();
        let joint = rows.pack(&text, &image, 1).unwrap();
        assert_eq!(
            joint.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [0., 1., 2., 10., 11., 12., 13., 14., 15., 16., 3., 4.]
        );
        let (text_back, image_back) = rows.unpack(&joint, 1).unwrap();
        assert_eq!(bits(&text_back), bits(&text));
        assert_eq!(bits(&image_back), bits(&image));
        let plain = JointRows::plain(5, 7);
        assert_eq!(
            bits(&plain.pack(&text, &image, 1).unwrap()),
            bits(&Tensor::cat(&[&text, &image], 1).unwrap())
        );
    }

    #[test]
    fn nag_attention_guides_only_target_rows_and_references_reach_both_branches() {
        let dev = Device::Cpu;
        let rows = JointRows {
            positive: 3,
            image: 6,
            negative: 2,
        };
        let target = 4;
        let (h, d) = (2usize, 8usize);
        let s = rows.positive + rows.image + rows.negative;
        let q = Tensor::randn(0f32, 1f32, (1, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (1, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (1, h, s, d), &dev).unwrap();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(u64::MAX, false));
        let layout = rows.nag_layout(target).unwrap();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let guided = joint_attention(
            &q,
            &k,
            &v,
            d,
            plan,
            JointGuidance::Nag(AttnNag {
                layout: &layout,
                config: &config,
            }),
        )
        .unwrap();
        assert_eq!(guided.dims(), &[1, s, h * d]);
        // The positive branch: `[positive, image]`; the negative branch: `[image, negative]`.
        let branch = |start: usize, len: usize| {
            let narrow = |t: &Tensor| t.narrow(2, start, len).unwrap().contiguous().unwrap();
            joint_attention(
                &narrow(&q),
                &narrow(&k),
                &narrow(&v),
                d,
                plan,
                JointGuidance::Ordinary,
            )
            .unwrap()
        };
        let positive = branch(0, rows.positive + rows.image);
        let negative = branch(rows.positive, rows.image + rows.negative);
        let rows_of = |t: &Tensor, start: usize, len: usize| t.narrow(1, start, len).unwrap();
        // Positive caption and reference rows are the positive branch's result.
        assert!(
            max_diff(
                &rows_of(&guided, 0, rows.positive),
                &rows_of(&positive, 0, rows.positive)
            ) < 1e-5
        );
        let refs = rows.image - target;
        assert!(
            max_diff(
                &rows_of(&guided, rows.positive + target, refs),
                &rows_of(&positive, rows.positive + target, refs)
            ) < 1e-5
        );
        // The negative caption rows are the negative branch's result.
        assert!(
            max_diff(
                &rows_of(&guided, rows.positive + rows.image, rows.negative),
                &rows_of(&negative, rows.image, rows.negative)
            ) < 1e-5
        );
        // The target rows are guided away from the positive branch.
        assert!(
            max_diff(
                &rows_of(&guided, rows.positive, target),
                &rows_of(&positive, rows.positive, target)
            ) > 1e-4
        );
    }
}

/// SW-6129: the FLUX.2 AdaLN sites are the shared fused composable-chain AdaLN ([`ln_modulate`]).
#[cfg(test)]
mod sw6129_adaln_route_tests {
    use super::*;

    /// Deterministic xorshift values in `[-amp, amp) + bias` (no device RNG).
    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, device: &Device) -> Tensor {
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
        Tensor::from_vec(v, dims, device).unwrap()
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

    /// CPU: bit-identical to the former `modulate(&layer_norm(x)?, scale, shift)` (f32 modulation)
    /// for an f32 / bf16 / f16 stream at FLUX.2's hidden 6144.
    #[test]
    fn ln_modulate_matches_the_former_layer_norm_and_modulate() {
        let dev = Device::Cpu;
        let d = 6144;
        let x32 = values(&[2, 16, d], 3, 3.0, 0.4, &dev);
        let scale = values(&[2, 1, d], 5, 0.5, 0.0, &dev);
        let shift = values(&[2, 1, d], 7, 0.5, 0.0, &dev);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let want = modulate(&layer_norm(&x).unwrap(), &scale, &shift).unwrap();
            let got = ln_modulate(&x, &scale, &shift).unwrap();
            assert_eq!(got.dtype(), DType::F32);
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// SW-6129 CUDA smoke: FLUX.2 `ln_modulate` in f32 (the DiT's compute dtype) at the 1024^2
    /// image `[1, 4096, 6144]` and text `[1, 512, 6144]` streams takes the fused AdaLN (every call
    /// `fused`) and is bit-identical to the switch-off chain.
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
        let d = 6144;
        let img = values(&[1, 4096, d], 11, 3.0, 0.3, &dev);
        let txt = values(&[1, 512, d], 12, 3.0, 0.3, &dev);
        let scale = values(&[1, 1, d], 13, 0.5, 0.0, &dev);
        let shift = values(&[1, 1, d], 14, 0.5, 0.0, &dev);
        let run = || {
            let a = ln_modulate(&img, &scale, &shift).unwrap();
            let b = ln_modulate(&txt, &scale, &shift).unwrap();
            Tensor::cat(&[&a, &b], 1).unwrap()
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
        assert_eq!(off.reference_for("disabled"), CALLS, "{off}");
        ADALN_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "flux2 ln_modulate (f32, [1,4096,6144] + [1,512,6144]): {mismatches} of {} elements \
             differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn block_stack_layout_declares_flux2_mmdit_groups() {
        let layout = super::Flux2Transformer::block_stack_layout_for(8, 48, true);
        layout.validate().expect("valid FLUX.2 MMDiT layout");
        assert_eq!(layout.architecture_id, "flux2");
        assert_eq!(layout.total_blocks(), 56);
        assert_eq!(layout.groups[0].group_id, "double_blocks");
        assert_eq!(layout.groups[1].group_id, "single_blocks");
        assert!(layout.is_streamable());

        // Single-group fallback when either sibling group has count 0.
        let double_only = super::Flux2Transformer::block_stack_layout_for(4, 0, false);
        double_only.validate().expect("double-only fallback valid");
        assert_eq!(double_only.groups.len(), 1);
        assert_eq!(double_only.group_index("double_blocks"), Some(0));
        assert_eq!(double_only.group_index("single_blocks"), None);

        let single_only = super::Flux2Transformer::block_stack_layout_for(0, 6, false);
        single_only.validate().expect("single-only fallback valid");
        assert_eq!(single_only.groups.len(), 1);
        assert_eq!(single_only.group_index("double_blocks"), None);
        assert_eq!(single_only.group_index("single_blocks"), Some(0));
    }
}
