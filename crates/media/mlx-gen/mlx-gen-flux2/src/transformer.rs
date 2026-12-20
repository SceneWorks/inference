//! FLUX.2 MMDiT transformer — 8 double (joint img+txt) blocks + 24 single (fused parallel
//! attention+SwiGLU) blocks, shared per-stream modulation, 4-axis interleaved RoPE, and an
//! `AdaLayerNormContinuous` output. Port of `models/flux2/model/flux2_transformer/`.
//!
//! Runs f32 activations (matmul(f32 act, bf16 weight)→f32): the `x_embedder` (K=128, M=seq≥2) is
//! the dense 16-bit Metal GEMM bug shape, so the whole stack must run f32 — which is also the
//! quality target. Linears are bias-less core [`AdaptableLinear`]s so `spec.quantize` can pack
//! every projection to Q4/Q8 in place (sc-2643; the fork quantizes every transformer `nn.Linear`).
//! RMSNorm/LayerNorm weights stay full precision. With f32 activations the quantized forward feeds
//! `quantized_matmul` f32 inputs (no bf16 upcast needed). LoRA over these bases = sc-2646.

use mlx_rs::error::Exception;
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::{add, concatenate_axis, multiply, sigmoid, split};
use mlx_rs::transforms::compile::{compile, compile_retained};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::loader::BflTarget;
use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{
    sdpa_budgeted_bhsd, AttentionChunkAxis, AttentionOp, AttentionPlan, AttnInputs,
    AttnPerturbation, AttnPolicy, AttnScale,
};
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockPerturbationPolicy, BlockStackConfig, BlockStackLayout,
    BranchKind, BranchSet, MlxBlockStack, MlxPostBlockHook, NoopBlockHooks,
};
use mlx_gen::conditioning::{
    BoundaryRebuildSupport, ConditioningModuleSpec, ControlNetResidualInjector,
    ControlResidualSchedule, ReferenceConcatMode,
};
use mlx_gen::gen_core::attention::PagSpan;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::nn::silu;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::chunk::{map_seq_chunks, MemoryConfig};
use crate::config::{Flux2Config, Flux2Quant};
use crate::kv_cache::{Flux2KvCache, Stream};
use crate::pos_embed::Flux2PosEmbed;
// The quant-aware bias-less Linear loader is shared with the text encoder (its canonical home, 6937).
use crate::text_encoder::lin;

/// Per-call KV-cache binding handed to an attention layer: `(cache, layer_idx_within_stream)`.
/// `None` on the dense path (txt2img, plain edit) and inside parity tests.
type CacheSlot<'a> = Option<(&'a Flux2KvCache, usize)>;

const LN_EPS: f32 = 1e-6;
const RMS_EPS: f32 = 1e-5;

// sc-2963 compiled-glue toggle + the `modulate`/`gated`/`rope_rotate` helpers are hoisted into core
// (F-101) so FLUX.1/FLUX.2 share one implementation. Re-export the toggle as this crate's public API;
// FLUX.2's modulate keeps a strong f32 `1` via `one_matches_scale = false`. SwiGLU stays crate-specific.
use mlx_gen::nn::compile_glue;
pub use mlx_gen::nn::{set_compile_glue, CompileGlueGuard};

const SITE_SWIGLU: &str = "flux2::transformer::swiglu";

fn swiglu_impl((a, b): (&Array, &Array)) -> std::result::Result<Array, Exception> {
    multiply(&multiply(a, &sigmoid(a)?)?, b)
}

thread_local! {
    static RETAINED_SWIGLU: std::cell::RefCell<Option<mlx_gen::nn::RetainedBinary>> =
        const { std::cell::RefCell::new(None) };
}

fn retained_swiglu(args: (&Array, &Array)) -> std::result::Result<Array, mlx_rs::error::Exception> {
    mlx_gen::nn::prepare_retained_compilation_thread();
    RETAINED_SWIGLU.with(|slot| {
        slot.borrow_mut()
            .get_or_insert_with(|| {
                mlx_gen::nn::RetainedBinary::new(compile_retained(swiglu_impl, true))
            })
            .call(SITE_SWIGLU, args)
    })
}

/// Exercise this crate's production retained handle once for the release memory audit.
#[doc(hidden)]
pub fn exercise_retained_compile_inventory(input: &Array) -> Result<()> {
    let output = retained_swiglu((input, input))?;
    mlx_gen::exec_policy::materialize(&output)?;
    drop(output);
    Ok(())
}

fn require_f32_input(x: &Array) -> Result<Array> {
    Ok(x.as_dtype(Dtype::Float32)?)
}

/// `[B,S,H·D]` → `[B,H,S,D]`, with per-head q/k RMSNorm (f32). Port of `AttentionUtils.process_qkv`.
#[allow(clippy::too_many_arguments)]
fn process_qkv(
    x: &Array,
    q_w: &AdaptableLinear,
    k_w: &AdaptableLinear,
    v_w: &AdaptableLinear,
    norm_q: &Array,
    norm_k: &Array,
    heads: i32,
    head_dim: i32,
) -> Result<(Array, Array, Array)> {
    let sh = x.shape();
    let (b, s) = (sh[0], sh[1]);
    let to_bhsd = |a: Array| -> Result<Array> {
        Ok(a.reshape(&[b, s, heads, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?)
    };
    let q = to_bhsd(q_w.forward(x)?)?;
    let k = to_bhsd(k_w.forward(x)?)?;
    let v = to_bhsd(v_w.forward(x)?)?;
    let q = rms_norm(&q, norm_q, RMS_EPS)?;
    let k = rms_norm(&k, norm_k, RMS_EPS)?;
    Ok((q, k, v))
}

/// Interleaved RoPE (`AttentionUtils.apply_rope_bshd`): pairs `(x[2i], x[2i+1])` rotated by
/// `cos/sin[i]`. `cos`/`sin`: `[S, head_dim/2]`; `q`/`k`: `[B,H,S,head_dim]`. The shared
/// [`mlx_gen::qkv::apply_rope`] (SW-6140): the same `nn::rope_rotate` glue kernel over the same
/// `[1, 1, S, head_dim/2]` table broadcast, no casts (`Promoted`), as this crate's private copy.
fn apply_rope(q: &Array, k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
    let one = |x: &Array| -> Result<Array> {
        mlx_gen::qkv::apply_rope(
            x,
            mlx_gen::qkv::RopeTables::new(cos, sin),
            mlx_gen::qkv::RopeStyle::AdjacentPair,
            mlx_gen::qkv::RotationAxes::HeadMajor,
            None,
            mlx_gen::qkv::RopeDtype::Promoted,
        )
    };
    Ok((one(q)?, one(k)?))
}

/// SC-20686 operation names for the MLX FLUX.2 joint attention (Metal lane). The non-kv edit
/// recomputes its reference K/V inside every double-stream `DoubleAttention` evaluation (the same
/// boundary the Candle lane observes); the 9b-kv edit reads its persistent reference-K/V cache.
pub(crate) const SC20686_REFERENCE_SLICE_CREATE: &str =
    "DoubleAttention::to_k/to_v(reference-slice)";
pub(crate) const SC20686_JOINT_READ: &str =
    "DoubleAttention::attention(joint-context-non-attributable)";
pub(crate) const SC20686_KV_CACHED_READ: &str = "Flux2KvCache::cached(joint-attention)";

/// Open the SC-20686 read window for one joint attention (campaign mode only):
/// * 9b-kv edit, [`crate::kv_cache::CacheMode::Cached`] step — a read of the persistent slot;
/// * non-kv edit, double stream, reference-carrying forward — the recomputed reference slice.
///
/// Returns `Ok(None)` — no evaluation, no allocation — whenever no campaign is armed.
fn sc20686_joint_read(
    cache: CacheSlot<'_>,
    stream: Stream,
    q: &Array,
    k: &Array,
    v: &Array,
) -> Result<Option<(mlx_gen::sc20686::ReadWindow, &'static str)>> {
    if !mlx_gen::sc20686::active() {
        return Ok(None);
    }
    let target = match cache {
        Some((c, idx)) => c.sc20686_cached_read(stream, idx).map(|id| {
            (
                mlx_gen::sc20686::ReadTarget::Cache(id),
                SC20686_KV_CACHED_READ,
            )
        }),
        None if stream == Stream::Double && mlx_gen::sc20686::in_reference_forward() => {
            mlx_gen::sc20686::record_recomputed_kv(
                k,
                v,
                mlx_gen::sc20686::bound_skv(),
                SC20686_REFERENCE_SLICE_CREATE,
            )?
            .map(|dense| {
                (
                    mlx_gen::sc20686::ReadTarget::Recomputed(dense),
                    SC20686_JOINT_READ,
                )
            })
        }
        None => None,
    };
    let Some((target, operation)) = target else {
        return Ok(None);
    };
    Ok(mlx_gen::sc20686::begin_read(Some(target), &[q, k, v])?.map(|window| (window, operation)))
}

/// Close an [`sc20686_joint_read`] window. Joint attention also covers text and target tokens, so
/// its duration is non-attributable context on both FLUX routes.
fn sc20686_finish_joint_read(
    window: Option<(mlx_gen::sc20686::ReadWindow, &'static str)>,
    output: &Array,
) -> Result<()> {
    match window {
        Some((window, operation)) => {
            mlx_gen::sc20686::finish_read(Some(window), output, operation, false)
        }
        None => Ok(()),
    }
}

/// SDPA over `[B,H,S,D]` → `[B,S,H·D]`.
fn attention(
    q: &Array,
    k: &Array,
    v: &Array,
    head_dim: i32,
    plan: AttentionPlan<'_>,
) -> Result<Array> {
    let b = q.shape()[0];
    let scale = (head_dim as f32).powf(-0.5);
    let o = sdpa_budgeted_bhsd(q, k, v, scale, None, plan)?;
    Ok(o.transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, -1, q.shape()[1] * head_dim])?)
}

/// How one FLUX.2 joint attention call treats its rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum JointGuidance<'a> {
    /// Ordinary joint attention.
    Ordinary,
    /// Perturbed-attention guidance over `[txt, target, ref...]` rows: text and reference queries keep
    /// attention (over the spliced `cached_ref` K/V in `CacheMode::Cached` too) while the
    /// `target_rows` after the `text_rows` take their own `V`, one shared
    /// [`AttnPerturbation::PagSpan`] call over every query row.
    Pag { text_rows: i32, target_rows: i32 },
    /// Normalized attention guidance over the rows the layout declares.
    Nag(AttnNag<'a>),
}

/// Joint attention over post-RoPE `[B,H,S,D]` q/k/v, returning `[B, S, H·D]`.
pub(crate) fn joint_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    head_dim: i32,
    plan: AttentionPlan<'_>,
    guidance: JointGuidance<'_>,
) -> Result<Array> {
    let scale = (head_dim as f32).powf(-0.5);
    let policy = || {
        AttnPolicy::dense()
            .with_plan(plan)
            .with_chunk_axis(AttentionChunkAxis::QueryRows)
            .with_scale(AttnScale::Explicit(scale))
    };
    let out = match guidance {
        JointGuidance::Ordinary => return attention(q, k, v, head_dim, plan),
        JointGuidance::Pag {
            text_rows,
            target_rows,
        } => {
            // The target rows (at most every query row after the text) take their own values; the
            // text and reference rows attend over every key.
            let rows = |n: i32| usize::try_from(n.max(0)).unwrap_or(0);
            let text = rows(text_rows);
            let target = rows(target_rows).min(rows(q.shape()[2]).saturating_sub(text));
            AttentionOp::attend(
                AttnInputs::new(q, k, v),
                policy()
                    .with_perturbation(AttnPerturbation::PagSpan(PagSpan::new(text, target, text))),
            )?
        }
        JointGuidance::Nag(nag) => {
            mlx_gen::nag::attend(AttnInputs::new(q, k, v).with_nag(nag), policy())?
        }
    };
    let b = q.shape()[0];
    Ok(out
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, -1, q.shape()[1] * head_dim])?)
}

/// The rows of one joint FLUX.2 sequence: positive text, the image stream (the target, then any
/// reference tokens), then the negative text NAG appends. Without NAG the negative span is empty and
/// the order is the stock `[txt, img]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JointRows {
    /// Positive caption rows.
    pub(crate) positive: i32,
    /// Image-stream rows, target then references.
    pub(crate) image: i32,
    /// Negative caption rows (0 without NAG).
    pub(crate) negative: i32,
}

impl JointRows {
    /// The stock `[txt, img]` rows.
    pub(crate) const fn plain(text: i32, image: i32) -> Self {
        Self {
            positive: text,
            image,
            negative: 0,
        }
    }

    /// The NAG declaration of these rows: only the leading `target` image rows are guided; the
    /// references after them are context of both branches. On a cached reference K/V step the keys
    /// carry `spliced` more reference rows than the queries, spliced in after the image rows and
    /// before the negative caption (`Flux2KvCache::apply_with_tail`); those reference keys are
    /// context of both branches too. `spliced == 0` is the joint layout.
    pub(crate) fn nag_layout(self, target: i32, spliced: i32) -> Result<NagLayout> {
        let target = target.clamp(0, self.image.max(0));
        let references = (self.image.max(0) - target) as usize;
        let spans = |references: usize| {
            [
                NagSpan::positive(self.positive.max(0) as usize),
                NagSpan::target(target as usize),
                NagSpan::shared(references),
                NagSpan::negative(self.negative.max(0) as usize),
            ]
        };
        Ok(NagLayout::new(
            spans(references),
            spans(references + spliced.max(0) as usize),
        )?)
    }

    /// `[txt, img]` -> `[positive txt, img, negative txt]` along `axis`; the text stream carries both
    /// captions as `[positive, negative]`.
    pub(crate) fn pack(self, text: &Array, image: &Array, axis: i32) -> Result<Array> {
        if self.negative == 0 {
            return Ok(concatenate_axis(&[text, image], axis)?);
        }
        let parts = text.split_axis(&[self.positive], axis)?;
        Ok(concatenate_axis(&[&parts[0], image, &parts[1]], axis)?)
    }

    /// Inverse of [`Self::pack`]: `(text, image)`.
    pub(crate) fn unpack(self, joint: &Array, axis: i32) -> Result<(Array, Array)> {
        if self.negative == 0 {
            let mut parts = joint.split_axis(&[self.positive], axis)?;
            let image = parts.swap_remove(1);
            return Ok((parts.swap_remove(0), image));
        }
        let parts = joint.split_axis(&[self.positive, self.positive + self.image], axis)?;
        let text = concatenate_axis(&[&parts[0], &parts[2]], axis)?;
        Ok((text, parts[1].clone()))
    }
}

/// The negative caption of active NAG for one FLUX.2 forward.
#[derive(Clone, Copy)]
pub struct Flux2Nag<'a> {
    /// Raw negative caption embeds `[1 | B, Ln, joint]`, embedded with the positive caption.
    pub negative: &'a Array,
    /// Position ids of the negative caption, `[Ln, 4]` (or `[1, Ln, 4]`).
    pub negative_ids: &'a Array,
    /// Leading image-stream rows that are generated (the rest are references).
    pub target_rows: i32,
    /// The request's NAG settings.
    pub config: &'a NagConfig,
}

/// The guided rows of one FLUX.2 forward: the rows, and the NAG declaration when NAG is bound.
struct BoundRows<'a> {
    rows: JointRows,
    nag: Option<(NagLayout, &'a NagConfig)>,
}

impl BoundRows<'_> {
    /// The attention of one block: NAG when bound, otherwise PAG over `target_rows` when the stack
    /// perturbs the block.
    fn guidance(&self, perturb: Option<i32>) -> JointGuidance<'_> {
        match (&self.nag, perturb) {
            (Some((layout, config)), _) => JointGuidance::Nag(AttnNag { layout, config }),
            (None, Some(target_rows)) => JointGuidance::Pag {
                text_rows: self.rows.positive,
                target_rows,
            },
            (None, None) => JointGuidance::Ordinary,
        }
    }
}

/// SwiGLU: split last axis in half, `silu(x1) · x2`. The `split` runs eagerly (a shapeless
/// `mx.compile` can't infer a split's output shapes); the fusable `silu(x1)·x2` arithmetic is
/// compiled into one kernel when the sc-2963 glue toggle is on. The inline `a·sigmoid(a)` mirrors
/// [`mlx_gen::nn::silu`] op-for-op; under MLX 0.32 the compiled path remains exact to eager at bf16
/// and may differ by 1-2 ULP at f32, within [`mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL`].
fn swiglu(x: &Array) -> Result<Array> {
    let p = split(x, 2, -1)?;
    if compile_glue() {
        if mlx_gen::nn::retained_compilation_requested() {
            Ok(retained_swiglu((&p[0], &p[1]))?)
        } else {
            mlx_gen::diagnostics::record_compile(
                SITE_SWIGLU,
                mlx_gen::diagnostics::CompileDisposition::OneShot,
            );
            Ok(compile(swiglu_impl, true)((&p[0], &p[1]))?)
        }
    } else {
        mlx_gen::diagnostics::record_fallback(SITE_SWIGLU, "compiled_glue_disabled");
        Ok(swiglu_impl((&p[0], &p[1]))?)
    }
}

/// `(1 + scale) · norm(x) + shift` — FLUX.2 keeps a strong f32 `1`. Forwards to the shared
/// [`mlx_gen::nn::modulate`] with `one_matches_scale = false`.
fn modulate(norm: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    mlx_gen::nn::modulate(norm, scale, shift, false)
}

/// Gated residual `x + gate·y`. Forwards to the shared [`mlx_gen::nn::gated`].
fn gated(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    mlx_gen::nn::gated(x, gate, y)
}

/// Sinusoidal timestep embedding (diffusers `_timestep_embedding`, flip_sin_to_cos): `[B]` → `[B,
/// dim]` = `concat([cos(args), sin(args)])`.
fn timestep_embedding(t: &Array, dim: usize) -> Result<Array> {
    mlx_gen::timestep::timestep_sincos_with_spec(
        t,
        dim,
        &mlx_gen::timestep::SinusoidSpec::diffusers_cos_first(),
    )
}

struct FeedForward {
    linear_in: AdaptableLinear,
    linear_out: AdaptableLinear,
}

impl FeedForward {
    fn from_weights(w: &Weights, prefix: &str, quant: Option<Flux2Quant>) -> Result<Self> {
        Ok(Self {
            linear_in: lin(w, &format!("{prefix}.linear_in.weight"), quant)?,
            linear_out: lin(w, &format!("{prefix}.linear_out.weight"), quant)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let x = self.linear_in.forward(x)?;
        let x = swiglu(&x)?;
        self.linear_out.forward(&x)
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.linear_in.quantize(bits, None)?;
        self.linear_out.quantize(bits, None)?;
        Ok(())
    }
}

pub(crate) struct DoubleBlock {
    attn: DoubleAttention,
    ff: FeedForward,
    ff_context: FeedForward,
}

struct DoubleAttention {
    to_q: AdaptableLinear,
    to_k: AdaptableLinear,
    to_v: AdaptableLinear,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    add_q: AdaptableLinear,
    add_k: AdaptableLinear,
    add_v: AdaptableLinear,
    to_add_out: AdaptableLinear,
    norm_added_q: Array,
    norm_added_k: Array,
    heads: i32,
    head_dim: i32,
}

impl DoubleAttention {
    pub(crate) fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        head_dim: i32,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        let g = |n: &str| w.require(&format!("{prefix}.{n}.weight")).cloned();
        let l = |n: &str| lin(w, &format!("{prefix}.{n}.weight"), quant);
        Ok(Self {
            to_q: l("to_q")?,
            to_k: l("to_k")?,
            to_v: l("to_v")?,
            to_out: l("to_out")?,
            norm_q: g("norm_q")?,
            norm_k: g("norm_k")?,
            add_q: l("add_q_proj")?,
            add_k: l("add_k_proj")?,
            add_v: l("add_v_proj")?,
            to_add_out: l("to_add_out")?,
            norm_added_q: g("norm_added_q")?,
            norm_added_k: g("norm_added_k")?,
            heads,
            head_dim,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        for p in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
            &mut self.add_q,
            &mut self.add_k,
            &mut self.add_v,
            &mut self.to_add_out,
        ] {
            p.quantize(bits, None)?;
        }
        Ok(())
    }

    /// Joint attention. Returns `(img_attn_out, txt_attn_out)`. `cache` (the 9b-kv edit path)
    /// stores/splices the trailing reference K/V for this double-stream layer post-RoPE.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        img: &Array,
        txt: &Array,
        cos: &Array,
        sin: &Array,
        cache: CacheSlot<'_>,
        attention_plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> Result<(Array, Array)> {
        let (iq, ik, iv) = process_qkv(
            img,
            &self.to_q,
            &self.to_k,
            &self.to_v,
            &self.norm_q,
            &self.norm_k,
            self.heads,
            self.head_dim,
        )?;
        let (tq, tk, tv) = process_qkv(
            txt,
            &self.add_q,
            &self.add_k,
            &self.add_v,
            &self.norm_added_q,
            &self.norm_added_k,
            self.heads,
            self.head_dim,
        )?;
        // [txt, img] order along the sequence (axis 2 in BHSD); `[positive, img, negative]` under NAG.
        let q = rows.pack(&tq, &iq, 2)?;
        let k = rows.pack(&tk, &ik, 2)?;
        let v = rows.pack(&tv, &iv, 2)?;
        let (q, k) = apply_rope(&q, &k, cos, sin)?;
        // KV-cache hook (post-RoPE, pre-SDPA): extract stores the trailing ref K/V; cached splices
        // it back so the `[txt, target]` queries attend over `[txt, target, ref]`.
        // SC-20686: the read window opens on q + the FRESH K/V, so a cached step's splice of the
        // stored reference K/V (the concatenation) is materialized inside the window.
        let sc20686 = sc20686_joint_read(cache, Stream::Double, &q, &k, &v)?;
        // Under NAG the negative caption rows follow the reference span.
        let (k, v) = match cache {
            Some((c, idx)) => c.apply_with_tail(Stream::Double, idx, k, v, rows.negative)?,
            None => (k, v),
        };
        let o = joint_attention(&q, &k, &v, self.head_dim, attention_plan, guidance)?;
        sc20686_finish_joint_read(sc20686, &o)?;
        // `[txt ; img]` is a contiguous split at the text rows; split rather than gather two aranges
        // (F-111).
        let (txt_out, img_out) = rows.unpack(&o, 1)?;
        let txt_out = self.to_add_out.forward(&txt_out)?;
        let img_out = self.to_out.forward(&img_out)?;
        Ok((img_out, txt_out))
    }
}

impl DoubleBlock {
    pub(crate) fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        head_dim: i32,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        Ok(Self {
            attn: DoubleAttention::from_weights(
                w,
                &format!("{prefix}.attn"),
                heads,
                head_dim,
                quant,
            )?,
            ff: FeedForward::from_weights(w, &format!("{prefix}.ff"), quant)?,
            ff_context: FeedForward::from_weights(w, &format!("{prefix}.ff_context"), quant)?,
        })
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn.quantize(bits)?;
        self.ff.quantize(bits)?;
        self.ff_context.quantize(bits)?;
        Ok(())
    }

    /// `img_mod` / `txt_mod`: `[(shift_msa,scale_msa,gate_msa),(shift_mlp,scale_mlp,gate_mlp)]`.
    /// `ffn_chunk` (sc-6266) bounds the image FFN's SwiGLU intermediate over sequence row-blocks;
    /// `None` ⇒ the whole sequence at once, byte-identical to the shipped path.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        mut img: Array,
        mut txt: Array,
        img_mod: &[(Array, Array, Array); 2],
        txt_mod: &[(Array, Array, Array); 2],
        cos: &Array,
        sin: &Array,
        cache: CacheSlot<'_>,
        ffn_chunk: Option<usize>,
        attention_plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> Result<(Array, Array)> {
        let (shift_msa, scale_msa, gate_msa) = &img_mod[0];
        let (shift_mlp, scale_mlp, gate_mlp) = &img_mod[1];
        let (c_shift_msa, c_scale_msa, c_gate_msa) = &txt_mod[0];
        let (c_shift_mlp, c_scale_mlp, c_gate_mlp) = &txt_mod[1];

        let norm_img = modulate(&layer_norm(&img, None, None, LN_EPS)?, scale_msa, shift_msa)?;
        let norm_txt = modulate(
            &layer_norm(&txt, None, None, LN_EPS)?,
            c_scale_msa,
            c_shift_msa,
        )?;

        let (img_attn, txt_attn) = self.attn.forward(
            &norm_img,
            &norm_txt,
            cos,
            sin,
            cache,
            attention_plan,
            rows,
            guidance,
        )?;
        img = gated(&img, gate_msa, &img_attn)?;
        txt = gated(&txt, c_gate_msa, &txt_attn)?;

        let norm_img2 = modulate(&layer_norm(&img, None, None, LN_EPS)?, scale_mlp, shift_mlp)?;
        // sc-6266: chunk the (largest) image FFN intermediate over sequence row-blocks on the gated
        // long-sequence multi-reference edit path. `ffn_chunk == None` ⇒ a single `ff.forward` call,
        // byte-identical to the shipped forward.
        let img_ff = map_seq_chunks(&norm_img2, ffn_chunk, |c| self.ff.forward(c))?;
        img = gated(&img, gate_mlp, &img_ff)?;

        let norm_txt2 = modulate(
            &layer_norm(&txt, None, None, LN_EPS)?,
            c_scale_mlp,
            c_shift_mlp,
        )?;
        let txt_ff = self.ff_context.forward(&norm_txt2)?;
        txt = gated(&txt, c_gate_mlp, &txt_ff)?;

        Ok((txt, img))
    }
}

pub(crate) struct SingleBlock {
    to_qkv_mlp: AdaptableLinear,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    heads: i32,
    head_dim: i32,
    inner: i32,
}

impl SingleBlock {
    pub(crate) fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        head_dim: i32,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        Ok(Self {
            to_qkv_mlp: lin(w, &format!("{prefix}.attn.to_qkv_mlp_proj.weight"), quant)?,
            to_out: lin(w, &format!("{prefix}.attn.to_out.weight"), quant)?,
            norm_q: w.require(&format!("{prefix}.attn.norm_q.weight"))?.clone(),
            norm_k: w.require(&format!("{prefix}.attn.norm_k.weight"))?.clone(),
            heads,
            head_dim,
            inner: heads * head_dim,
        })
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.to_qkv_mlp.quantize(bits, None)?;
        self.to_out.quantize(bits, None)?;
        Ok(())
    }

    /// `mod`: `(shift, scale, gate)`. `cache` (9b-kv edit) stores/splices the reference K/V for
    /// this single-stream layer post-RoPE; `rows` is the packing of `hidden`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Array,
        m: &(Array, Array, Array),
        cos: &Array,
        sin: &Array,
        cache: CacheSlot<'_>,
        attention_plan: AttentionPlan<'_>,
        rows: JointRows,
        guidance: JointGuidance<'_>,
    ) -> Result<Array> {
        let (shift, scale, gate) = m;
        let norm = modulate(&layer_norm(hidden, None, None, LN_EPS)?, scale, shift)?;
        let proj = self.to_qkv_mlp.forward(&norm)?;

        let sh = proj.shape();
        let (b, s) = (sh[0], sh[1]);
        // `proj` is the fused `[q | k | v | mlp]` along axis 2 at contiguous boundaries; split at the
        // three offsets rather than gathering four aranges (F-111).
        let parts = proj.split_axis(&[self.inner, 2 * self.inner, 3 * self.inner], 2)?;
        let q = parts[0].clone();
        let k = parts[1].clone();
        let v = parts[2].clone();
        let mlp = parts[3].clone();

        let to_bhsd = |a: Array| -> Result<Array> {
            Ok(a.reshape(&[b, s, self.heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = rms_norm(&to_bhsd(q)?, &self.norm_q, RMS_EPS)?;
        let k = rms_norm(&to_bhsd(k)?, &self.norm_k, RMS_EPS)?;
        let v = to_bhsd(v)?;
        let (q, k) = apply_rope(&q, &k, cos, sin)?;
        // SC-20686: the read window opens on q + the FRESH K/V, so a cached step's splice of the
        // stored reference K/V (the concatenation) is materialized inside the window.
        let sc20686 = sc20686_joint_read(cache, Stream::Single, &q, &k, &v)?;
        // Under NAG the negative caption rows follow the reference span.
        let (k, v) = match cache {
            Some((c, idx)) => c.apply_with_tail(Stream::Single, idx, k, v, rows.negative)?,
            None => (k, v),
        };
        let attn = joint_attention(&q, &k, &v, self.head_dim, attention_plan, guidance)?;
        sc20686_finish_joint_read(sc20686, &attn)?;

        let mlp = swiglu(&mlp)?;
        let cat = concatenate_axis(&[&attn, &mlp], -1)?;
        let attn_output = self.to_out.forward(&cat)?;
        gated(hidden, gate, &attn_output)
    }
}

/// Per-stream modulation producer: `silu(temb) → linear → split into `sets` × (shift,scale,gate)`.
struct Modulation {
    inner: mlx_gen::adaln::Modulation,
    sets: usize,
}

impl Modulation {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        sets: usize,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        Ok(Self {
            inner: mlx_gen::adaln::Modulation::new(
                lin(w, &format!("{prefix}.linear.weight"), quant)?,
                3 * sets,
            ),
            sets,
        })
    }

    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits, None)
    }

    /// `temb`: `[B, dim]` → `Vec<(shift,scale,gate)>` of length `sets`, each `[B,1,dim]`.
    fn forward(&self, temb: &Array) -> Result<Vec<(Array, Array, Array)>> {
        let chunks = self.inner.forward(temb)?;
        if chunks.len() != 3 * self.sets {
            return Err(Error::Msg(format!(
                "flux2 modulation: expected {} chunks (3×{} sets), got {}",
                3 * self.sets,
                self.sets,
                chunks.len()
            )));
        }
        let mut out = Vec::with_capacity(self.sets);
        for i in 0..self.sets {
            out.push((
                chunks[3 * i].expand_dims(1)?,
                chunks[3 * i + 1].expand_dims(1)?,
                chunks[3 * i + 2].expand_dims(1)?,
            ));
        }
        Ok(out)
    }
}

/// The FLUX.2 MMDiT transformer.
pub struct Flux2Transformer {
    pos_embed: Flux2PosEmbed,
    time_linear1: AdaptableLinear,
    time_linear2: AdaptableLinear,
    /// The embedded-guidance branch (`time_guidance_embed.guidance_embedder.linear_{1,2}`) — `Some`
    /// for the guidance-distilled **dev** (sc-2365), `None` for the CFG-free klein. When present,
    /// `temb` adds a guidance embedding to the timestep embedding (the FLUX.1-dev pattern).
    guidance_linear1: Option<AdaptableLinear>,
    guidance_linear2: Option<AdaptableLinear>,
    mod_img: Modulation,
    mod_txt: Modulation,
    mod_single: Modulation,
    x_embedder: AdaptableLinear,
    context_embedder: AdaptableLinear,
    double_blocks: Vec<DoubleBlock>,
    single_blocks: Vec<SingleBlock>,
    norm_out_linear: AdaptableLinear,
    proj_out: AdaptableLinear,
    time_channels: usize,
    block_stream: Option<crate::residency::Flux2BlockStream>,
}

/// The conditioning inputs every [`Flux2Transformer`] forward shares, grouped so the four entry
/// points (`forward` / `forward_with_cache` / `forward_with_mem` / `forward_with_control`) each carry
/// one `&Flux2ForwardInputs` plus only their distinguishing extra (cache / mem / control) instead of
/// 7-9 positional args — and so the two same-typed `&Array` id tensors are named at every call site
/// (F-072). `hidden_states`: `[B, seq_img, in_channels]`; `encoder_hidden_states`: `[B, seq_txt,
/// joint_attention_dim]`; `img_ids`/`txt_ids`: `[seq, 4]` (or `[1, seq, 4]`); `timestep` is the scaled
/// sigma (×1000); `guidance` is the embedded-guidance scale (`Some` for dev, `None` for klein).
#[derive(Clone, Copy)]
pub struct Flux2ForwardInputs<'a> {
    pub hidden_states: &'a Array,
    pub encoder_hidden_states: &'a Array,
    pub img_ids: &'a Array,
    pub txt_ids: &'a Array,
    pub timestep: f32,
    pub guidance: Option<f32>,
}

impl Flux2Transformer {
    /// Load the transformer from a **dense** weight map (the parity-test + dense-snapshot path).
    pub fn from_weights(w: &Weights, cfg: &Flux2Config) -> Result<Self> {
        Self::from_weights_quant(w, cfg, None)
    }

    /// Load the transformer, building each Linear from packed Q4/Q8 parts when `quant` is `Some`
    /// AND the on-disk weights carry the packed `.scales`/`.biases` (a pre-quantized snapshot,
    /// sc-5917). `quant == None` ⇒ the dense path, identical to [`from_weights`](Self::from_weights).
    /// The packed path never materializes a dense bf16 weight, so the dev 32B DiT loads at its Q4
    /// resident footprint (~17 GB) rather than the 60 GB bf16 load transient.
    pub fn from_weights_quant(
        w: &Weights,
        cfg: &Flux2Config,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        let heads = cfg.num_heads as i32;
        let head_dim = cfg.head_dim as i32;
        let double_blocks = (0..cfg.num_double_layers)
            .map(|i| {
                DoubleBlock::from_weights(
                    w,
                    &format!("transformer_blocks.{i}"),
                    heads,
                    head_dim,
                    quant,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let single_blocks = (0..cfg.num_single_layers)
            .map(|i| {
                SingleBlock::from_weights(
                    w,
                    &format!("single_transformer_blocks.{i}"),
                    heads,
                    head_dim,
                    quant,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // The guidance embedder is present only on the guidance-distilled dev checkpoint; klein has
        // no `guidance_embedder.*` keys, so this is `None` there (the `.weight` key gates both the
        // dense and the pre-quantized snapshot — the packed codes also live at `.weight`).
        let guidance_key = |n: &str| format!("time_guidance_embed.guidance_embedder.{n}.weight");
        let (guidance_linear1, guidance_linear2) = if w.get(&guidance_key("linear_1")).is_some() {
            (
                Some(lin(w, &guidance_key("linear_1"), quant)?),
                Some(lin(w, &guidance_key("linear_2"), quant)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            pos_embed: Flux2PosEmbed::new(cfg.rope_theta, cfg.axes_dim),
            time_linear1: lin(w, "time_guidance_embed.linear_1.weight", quant)?,
            time_linear2: lin(w, "time_guidance_embed.linear_2.weight", quant)?,
            guidance_linear1,
            guidance_linear2,
            mod_img: Modulation::from_weights(w, "double_stream_modulation_img", 2, quant)?,
            mod_txt: Modulation::from_weights(w, "double_stream_modulation_txt", 2, quant)?,
            mod_single: Modulation::from_weights(w, "single_stream_modulation", 1, quant)?,
            x_embedder: lin(w, "x_embedder.weight", quant)?,
            context_embedder: lin(w, "context_embedder.weight", quant)?,
            double_blocks,
            single_blocks,
            norm_out_linear: lin(w, "norm_out.linear.weight", quant)?,
            proj_out: lin(w, "proj_out.weight", quant)?,
            time_channels: cfg.timestep_channels,
            block_stream: None,
        })
    }

    /// Arm exact snapshot-backed reconstruction for Klein's double and single block stacks. The
    /// caller must finalize only after quantization and adapter transforms have completed.
    pub(crate) fn with_block_stream(
        mut self,
        inventory: crate::artifact_inventory::KleinArtifactInventory,
        cfg: Flux2Config,
        quant: Option<Flux2Quant>,
    ) -> Self {
        self.block_stream = Some(crate::residency::Flux2BlockStream::new(
            inventory, cfg, quant,
        ));
        self
    }

    /// Arm snapshot-directory-backed reconstruction for FLUX.2-dev double and single block stacks
    /// (t2i, edit, and control).
    pub(crate) fn with_snapshot_block_stream(
        mut self,
        transformer_dir: std::path::PathBuf,
        cfg: Flux2Config,
        quant: Option<Flux2Quant>,
    ) -> Self {
        self.arm_snapshot_block_stream(transformer_dir, cfg, quant);
        self
    }

    /// In-place version of [`Self::with_snapshot_block_stream`].
    pub(crate) fn arm_snapshot_block_stream(
        &mut self,
        transformer_dir: std::path::PathBuf,
        cfg: Flux2Config,
        quant: Option<Flux2Quant>,
    ) {
        self.block_stream = Some(crate::residency::Flux2BlockStream::from_snapshot_dir(
            transformer_dir,
            cfg,
            quant,
        ));
    }

    /// Whether this transformer is backed by a deferred snapshot block stream.
    pub fn has_block_stream(&self) -> bool {
        self.block_stream.is_some()
    }

    /// Whether this transformer runs quantized projections (resident or streamed).
    pub fn is_quantized(&self) -> bool {
        self.x_embedder.is_quantized()
            || self
                .double_blocks
                .first()
                .is_some_and(|b| b.attn.to_q.is_quantized())
            || self
                .single_blocks
                .first()
                .is_some_and(|b| b.to_qkv_mlp.is_quantized())
            || self
                .block_stream
                .as_ref()
                .is_some_and(crate::residency::Flux2BlockStream::is_quantized)
    }

    pub(crate) fn finalize_block_stream(&mut self) -> Result<()> {
        let Some(stream) = self.block_stream.as_ref() else {
            return Ok(());
        };
        crate::residency::evict_resident_blocks(
            &mut self.double_blocks,
            &mut self.single_blocks,
            stream.double_blocks(),
            stream.single_blocks(),
        )
    }

    /// Quantize every transformer `nn.Linear` to Q4/Q8 (group_size 64) in place — the mlx-rs
    /// equivalent of the fork's `nn.quantize(transformer, predicate=hasattr to_quantized, bits)`.
    /// RMSNorm/LayerNorm weights are not Linears, so they stay full precision (as in the fork).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.time_linear1.quantize(bits, None)?;
        self.time_linear2.quantize(bits, None)?;
        for g in [&mut self.guidance_linear1, &mut self.guidance_linear2]
            .into_iter()
            .flatten()
        {
            g.quantize(bits, None)?;
        }
        self.mod_img.quantize(bits)?;
        self.mod_txt.quantize(bits)?;
        self.mod_single.quantize(bits)?;
        self.x_embedder.quantize(bits, None)?;
        self.context_embedder.quantize(bits, None)?;
        for b in &mut self.double_blocks {
            b.quantize(bits)?;
        }
        for b in &mut self.single_blocks {
            b.quantize(bits)?;
        }
        if let Some(stream) = self.block_stream.as_mut() {
            stream.set_runtime_quant_bits(bits);
        }
        self.norm_out_linear.quantize(bits, None)?;
        self.proj_out.quantize(bits, None)?;
        Ok(())
    }

    /// Test-only (sc-2643 byte-parity gate): the quantized `(wq, scales, biases, group_size, bits)`
    /// of `transformer_blocks.0.attn.to_q` — a representative bias-less, bf16-native Linear. `None`
    /// if the transformer is still dense.
    #[doc(hidden)]
    pub fn probe_quant_to_q(&self) -> Option<(&Array, &Array, &Array, i32, i32)> {
        let (wq, sc, bi, _bias, gs, b) = self.double_blocks[0].attn.to_q.quantized_params()?;
        Some((wq, sc, bi, gs, b))
    }

    /// `timestep` is fed as sigma·1000 (the caller scales it). `guidance` is the raw guidance scale
    /// (e.g. 4.0) for the guidance-distilled dev path, or `None` for klein. Mirrors diffusers
    /// `Flux2TimestepGuidanceEmbeddings`: `timestep_emb + guidance_emb` (no pooled-CLIP term), each
    /// `time_proj → linear_1 → silu → linear_2`, with guidance scaled ×1000 here (the
    /// `transformer_flux2.py` `guidance = guidance * 1000` step) before the shared sinusoidal proj.
    fn temb(&self, timestep: f32, guidance: Option<f32>) -> Result<Array> {
        let embed = |scalar: f32, l1: &AdaptableLinear, l2: &AdaptableLinear| -> Result<Array> {
            let t = Array::from_slice(&[scalar], &[1]);
            let emb = timestep_embedding(&t, self.time_channels)?;
            l2.forward(&silu(&l1.forward(&emb)?)?)
        };
        let mut temb = embed(timestep, &self.time_linear1, &self.time_linear2)?;
        if let (Some(g), Some(g1), Some(g2)) =
            (guidance, &self.guidance_linear1, &self.guidance_linear2)
        {
            // diffusers scales guidance ×1000 at the transformer boundary (the timestep is already
            // ×1000 by the caller). A `Some(guidance)` on a klein transformer (no guidance embedder)
            // is silently ignored — the embedded-guidance path is dev-only.
            temb = add(&temb, &embed(g * 1000.0, g1, g2)?)?;
        }
        Ok(temb)
    }

    fn norm_out(&self, x: &Array, temb: &Array) -> Result<Array> {
        let p = self.norm_out_linear.forward(&silu(temb)?)?; // [B, 2·dim]
        let parts = split(&p, 2, 1)?;
        let scale = parts[0].expand_dims(1)?; // [B,1,dim]
        let shift = parts[1].expand_dims(1)?;
        let normed = layer_norm(x, None, None, LN_EPS)?;
        // Strong-f32 `1`, eager: the shared `nn::modulate_eager` (SW-6140), the same three-op
        // chain as the inline affine it replaced (`norm_out` never joined the compiled glue).
        mlx_gen::nn::modulate_eager(&normed, &scale, &shift, false)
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
        let (double_count, single_count) = self
            .block_stream
            .as_ref()
            .map_or((self.double_blocks.len(), self.single_blocks.len()), |s| {
                (s.double_blocks(), s.single_blocks())
            });
        Self::block_stack_layout_for(double_count, single_count, self.block_stream.is_some())
    }

    /// `hidden_states`: `[B, seq_img, in_channels]`; `encoder_hidden_states`: `[B, seq_txt,
    /// joint_attention_dim]`; `img_ids`/`txt_ids`: `[seq, 4]` (or `[1, seq, 4]`). `timestep` is the
    /// scaled sigma (×1000). Returns the velocity `[B, seq_img, out_channels]`. Dense path: no cache,
    /// no embedded guidance (klein). The richer entry points take a [`Flux2ForwardInputs`]:
    /// [`Self::forward_with_cache`] / [`Self::forward_with_mem`] / [`Self::forward_with_control`].
    pub fn forward(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
    ) -> Result<Array> {
        self.forward_inner(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            None,
            None,
            None,
            &MemoryConfig::OFF,
            AttentionPlan::UNBOUNDED,
            None,
            None,
            None,
        )
    }

    /// As [`Self::forward`] with an optional 9b-kv [`Flux2KvCache`] threaded through every attention
    /// layer (the double + single stacks indexed independently from 0). On the
    /// [`crate::kv_cache::CacheMode::Extract`] step the `img_ids` carry the reference tokens
    /// (`[target, ref]`); on [`crate::kv_cache::CacheMode::Cached`] steps they carry `[target]` only
    /// and the cached ref K/V are spliced back inside each attention. This is the **cache** entry
    /// point — `cache` and `control` (see [`Self::forward_with_control`]) are mutually exclusive.
    pub fn forward_with_cache(
        &self,
        inputs: &Flux2ForwardInputs,
        cache: Option<&Flux2KvCache>,
    ) -> Result<Array> {
        self.forward_inner(
            inputs.hidden_states,
            inputs.encoder_hidden_states,
            inputs.img_ids,
            inputs.txt_ids,
            inputs.timestep,
            inputs.guidance,
            cache,
            None,
            &MemoryConfig::OFF,
            AttentionPlan::UNBOUNDED,
            None,
            None,
            None,
        )
    }

    /// As [`Self::forward_with_cache`], with an explicit [`MemoryConfig`] that bounds the per-step
    /// activation high-water (sc-6266). The generate loop passes [`MemoryConfig::LONG_SEQ`] only on
    /// the gated long-sequence multi-reference edit path; every other path uses [`MemoryConfig::OFF`]
    /// (this method with `OFF` is byte-identical to [`Self::forward_with_cache`]).
    pub fn forward_with_mem(
        &self,
        inputs: &Flux2ForwardInputs,
        cache: Option<&Flux2KvCache>,
        mem: &MemoryConfig,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &mlx_gen::CancelFlag)>,
    ) -> Result<Array> {
        self.forward_with_mem_pag(inputs, cache, mem, attention_plan, block_window, None, None)
    }

    /// As [`Self::forward_with_mem`] with optional Perturbed-Attention Guidance `(layers, target_seq)`
    /// or active NAG (which refuses active PAG). NAG composes with the reference K/V cache: the
    /// cached reference keys are context of both branches.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mem_pag(
        &self,
        inputs: &Flux2ForwardInputs,
        cache: Option<&Flux2KvCache>,
        mem: &MemoryConfig,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &mlx_gen::CancelFlag)>,
        pag: Option<(&[u32], i32)>,
        nag: Option<Flux2Nag<'_>>,
    ) -> Result<Array> {
        self.forward_inner(
            inputs.hidden_states,
            inputs.encoder_hidden_states,
            inputs.img_ids,
            inputs.txt_ids,
            inputs.timestep,
            inputs.guidance,
            cache,
            None,
            mem,
            attention_plan,
            block_window,
            pag,
            nag,
        )
    }

    /// FLUX.2-dev Fun-Controlnet-Union forward (sc-2292): [`Self::forward_with_cache`] plus a VACE
    /// control branch. `control = (branch, control_context, scale)` — the branch's per-block hints are
    /// computed once from the post-embedder image+caption streams and added to the base image stream
    /// after each base double block in `branch.places`, scaled by `scale`. At `scale = 0` the result
    /// is byte-identical to the base forward (the parity self-check). This is the **control** entry
    /// point — it takes no KV cache (`cache` XOR `control`; dev control is a single embedded-guidance
    /// forward).
    pub fn forward_with_control(
        &self,
        inputs: &Flux2ForwardInputs,
        control: (&Flux2ControlBranch, &Array, f32),
    ) -> Result<Array> {
        self.forward_with_control_mem(inputs, control, &MemoryConfig::OFF)
    }

    /// As [`Self::forward_with_control`], with an explicit [`MemoryConfig`] (sc-18317).
    ///
    /// The control route shares the base double/single stacks, so it shares their activation levers;
    /// it did not share the sc-6266 wiring because that story only gated the multi-reference edit
    /// sequence. This is the seam the dev-control generate path threads the request's typed execution
    /// selections through. `MemoryConfig::OFF` here is byte-identical to
    /// [`Self::forward_with_control`], which is why that method remains the shim.
    pub fn forward_with_control_mem(
        &self,
        inputs: &Flux2ForwardInputs,
        control: (&Flux2ControlBranch, &Array, f32),
        mem: &MemoryConfig,
    ) -> Result<Array> {
        self.forward_with_control_mem_pag(inputs, control, mem, None)
    }

    /// As [`Self::forward_with_control_mem`] with optional Perturbed-Attention Guidance `pag_layers`.
    pub fn forward_with_control_mem_pag(
        &self,
        inputs: &Flux2ForwardInputs,
        control: (&Flux2ControlBranch, &Array, f32),
        mem: &MemoryConfig,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        self.forward_with_control_mem_pag_options(
            inputs,
            control,
            mem,
            AttentionPlan::UNBOUNDED,
            None,
            pag_layers,
            None,
        )
    }

    /// As [`Self::forward_with_control_mem_pag`] with explicit bounded attention and transformer
    /// block-window streaming options (OPT-10), and active NAG (which refuses active PAG). The control
    /// branch reads the positive caption only.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_control_mem_pag_options(
        &self,
        inputs: &Flux2ForwardInputs,
        control: (&Flux2ControlBranch, &Array, f32),
        mem: &MemoryConfig,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &mlx_gen::CancelFlag)>,
        pag_layers: Option<&[u32]>,
        nag: Option<Flux2Nag<'_>>,
    ) -> Result<Array> {
        let target_seq = inputs.hidden_states.shape()[1];
        self.forward_inner(
            inputs.hidden_states,
            inputs.encoder_hidden_states,
            inputs.img_ids,
            inputs.txt_ids,
            inputs.timestep,
            inputs.guidance,
            None,
            Some(control),
            mem,
            attention_plan,
            block_window,
            pag_layers.map(|layers| (layers, target_seq)),
            nag,
        )
    }

    /// Shared body behind [`forward_with_cache`](Self::forward_with_cache) and
    /// [`forward_with_control`](Self::forward_with_control). `cache` threads the 9b-kv reference K/V
    /// (klein edit); `control` injects VACE control hints (dev pose). The two are mutually exclusive
    /// in practice (kv = klein edit; control = dev pose).
    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
        guidance: Option<f32>,
        cache: Option<&Flux2KvCache>,
        control: Option<(&Flux2ControlBranch, &Array, f32)>,
        mem: &MemoryConfig,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &mlx_gen::CancelFlag)>,
        pag: Option<(&[u32], i32)>,
        nag: Option<Flux2Nag<'_>>,
    ) -> Result<Array> {
        if nag.is_some() && pag.is_some_and(|(layers, _)| !layers.is_empty()) {
            return Err(Error::Unsupported(
                "flux2: NAG cannot be combined with active PAG".to_owned(),
            ));
        }
        let temb = self.temb(timestep, guidance)?;
        let img = self
            .x_embedder
            .forward(&require_f32_input(hidden_states)?)?;
        let txt = self
            .context_embedder
            .forward(&require_f32_input(encoder_hidden_states)?)?;

        let drop_batch = |ids: &Array| -> Result<Array> {
            let sh = ids.shape();
            if sh.len() == 3 {
                // The pos-embed table is built per-position for a single batch row; a B>1 ids tensor
                // would silently produce the wrong RoPE (and the reshape only works for B==1) (F-063).
                if sh[0] != 1 {
                    return Err(Error::Msg(format!(
                        "flux2 pos-embed ids: batch dim must be 1, got shape {sh:?}"
                    )));
                }
                Ok(ids.reshape(&[sh[1], sh[2]])?)
            } else {
                Ok(ids.clone())
            }
        };
        let (img_cos, img_sin) = self.pos_embed.forward(&drop_batch(img_ids)?)?;
        let (txt_cos, txt_sin) = self.pos_embed.forward(&drop_batch(txt_ids)?)?;
        let cos = concatenate_axis(&[&txt_cos, &img_cos], 0)?;
        let sin = concatenate_axis(&[&txt_sin, &img_sin], 0)?;
        // Active NAG: the negative caption joins the text stream as `[positive, negative]`, its RoPE
        // rows after the image's. The control branch keeps the positive caption and stock rows.
        let control_txt = txt.clone();
        let (control_cos, control_sin) = (cos.clone(), sin.clone());
        let mut bound = BoundRows {
            rows: JointRows::plain(txt.shape()[1], img.shape()[1]),
            nag: None,
        };
        let (txt, cos, sin) = match nag {
            None => (txt, cos, sin),
            Some(nag) => {
                let negative = require_f32_input(nag.negative)?;
                let sh = negative.shape();
                let negative = if sh[0] == txt.shape()[0] {
                    negative
                } else {
                    mlx_rs::ops::broadcast_to(&negative, &[txt.shape()[0], sh[1], sh[2]])?
                };
                let negative = self.context_embedder.forward(&negative)?;
                let (neg_cos, neg_sin) = self.pos_embed.forward(&drop_batch(nag.negative_ids)?)?;
                if neg_cos.shape()[0] != negative.shape()[1] {
                    return Err(Error::Msg(format!(
                        "flux2: NAG negative caption has {} rows but {} position ids",
                        negative.shape()[1],
                        neg_cos.shape()[0]
                    )));
                }
                bound.rows.negative = negative.shape()[1];
                // A cached reference K/V step splices the stored reference keys in front of the
                // negative caption; they are context of both branches.
                let spliced = cache.map_or(0, Flux2KvCache::spliced_rows);
                bound.nag = Some((bound.rows.nag_layout(nag.target_rows, spliced)?, nag.config));
                (
                    concatenate_axis(&[&txt, &negative], 1)?,
                    concatenate_axis(&[&cos, &neg_cos], 0)?,
                    concatenate_axis(&[&sin, &neg_sin], 0)?,
                )
            }
        };

        let mi = self.mod_img.forward(&temb)?;
        let mt = self.mod_txt.forward(&temb)?;
        let img_mod = [mi[0].clone(), mi[1].clone()];
        let txt_mod = [mt[0].clone(), mt[1].clone()];

        // VACE control hints (sc-2292): computed once from the post-embedder image+caption streams,
        // before the base double-block loop (the fork's `forward_control`), then injected via the
        // shared `ControlNetResidualInjector` (`SW-7008` / `COMP-5`).
        let ctrl_injector = match control {
            Some((branch, cc, scale)) => {
                let hints = branch.forward_control_with_attention(
                    &img,
                    &control_txt,
                    cc,
                    &img_mod,
                    &txt_mod,
                    &control_cos,
                    &control_sin,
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
            .then(|| MlxBlockStack::new(stack_layout))
            .transpose()?;
        let double_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("double_blocks"));
        let single_group = stack
            .as_ref()
            .and_then(|s| s.layout().group_index("single_blocks"));
        let target_seq = pag.map_or(0, |(_, ts)| ts);
        let mut stack_config = BlockStackConfig::resident_default();
        if let Some((layers, _)) = pag {
            if !layers.is_empty() {
                stack_config = stack_config.with_branch(BranchKind::Pag).with_perturbation(
                    BlockPerturbationPolicy::pag_layers(
                        layers,
                        target_seq.max(0) as usize,
                        BranchSet::PAG,
                    ),
                );
            }
        }
        // A deferred/streamed transformer whose caller passes `block_window = None` defaults to
        // streaming at the declared window size rather than attempting eager resident execution
        // over evicted/unquantized lazy blocks.
        let default_cancel = mlx_gen::CancelFlag::default();
        let effective_window = match block_window {
            Some(window) => Some(window),
            None if self.block_stream.is_some() => Some((
                crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
                &default_cancel,
            )),
            None => None,
        };

        let ctrl_is_inert = ctrl_injector.is_inert();
        let kv_extracting =
            cache.is_some_and(|c| c.mode() == Some(crate::kv_cache::CacheMode::Extract));
        if kv_extracting && mlx_gen::step_cache::is_active() {
            mlx_gen::step_cache::record_uncached_eval();
        }
        let step_cache_active = mlx_gen::step_cache::is_active() && !kv_extracting;
        let mut step_cache_hooks =
            mlx_gen::step_cache::StepCacheDeferredTailPairSecondHooks::new_if(
                MlxPostBlockHook::new(
                    move |(txt, mut img): (Array, Array), ctx| -> Result<(Array, Array)> {
                        let idx = ctx.local_index;
                        if !ctrl_is_inert {
                            img = ctrl_injector.apply_to_hidden(idx, img)?;
                        }
                        if mem.evaluates_after_block(idx) {
                            mlx_gen::exec_policy::materialize_all([&img, &txt])?;
                        }
                        Ok((txt, img))
                    },
                ),
                !kv_extracting,
            );
        let (txt, img) = match (effective_window, &stack, double_group) {
            (_, None, _) | (_, _, None) => (txt, img),
            (None, Some(stack), Some(double_group)) => {
                let cancel = mlx_gen::CancelFlag::default();
                let run_double = |block: &DoubleBlock,
                                  (txt, img): (Array, Array),
                                  _kv: Option<&mlx_gen::block_stack::ExtraKvPayload<()>>,
                                  ctx: &mlx_gen::block_stack::BlockHookContext<'_>|
                 -> Result<(Array, Array)> {
                    let idx = ctx.local_index;
                    block.forward(
                        img,
                        txt,
                        &img_mod,
                        &txt_mod,
                        &cos,
                        &sin,
                        cache.map(|c| (c, idx)),
                        mem.ffn_chunk_rows(),
                        attention_plan,
                        bound.rows,
                        bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                    )
                };
                if !step_cache_active && ctrl_is_inert && mem.eval_cadence.is_none() {
                    let (out, _) = stack.run_resident(
                        double_group,
                        &self.double_blocks,
                        &stack_config,
                        &cancel,
                        (txt, img),
                        &mut NoopBlockHooks,
                        run_double,
                    )?;
                    out
                } else {
                    let (out, _) = stack.run_resident(
                        double_group,
                        &self.double_blocks,
                        &stack_config,
                        &cancel,
                        (txt, img),
                        &mut step_cache_hooks,
                        run_double,
                    )?;
                    out
                }
            }
            (Some((size, cancel)), Some(stack), Some(double_group)) => {
                if !self.double_blocks.is_empty() || !self.single_blocks.is_empty() {
                    return Err(Error::Unsupported(
                        "flux2: deferred block streaming requires an evicted transformer stack"
                            .to_owned(),
                    ));
                }
                let source = self.block_stream.as_ref().ok_or_else(|| {
                    Error::Unsupported("flux2: no snapshot-backed block stream".to_owned())
                })?;
                let streamed_cfg = stack_config
                    .clone()
                    .with_window(Some(size))
                    .with_cancel_per_block(false);
                let run_double = |block: &DoubleBlock,
                                  (txt, img): (Array, Array),
                                  _kv: Option<&mlx_gen::block_stack::ExtraKvPayload<()>>,
                                  ctx: &mlx_gen::block_stack::BlockHookContext<'_>|
                 -> Result<(Array, Array)> {
                    let idx = ctx.local_index;
                    block.forward(
                        img,
                        txt,
                        &img_mod,
                        &txt_mod,
                        &cos,
                        &sin,
                        cache.map(|c| (c, idx)),
                        mem.ffn_chunk_rows(),
                        attention_plan,
                        bound.rows,
                        bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                    )
                };
                if !step_cache_active && ctrl_is_inert {
                    let (out, _) = stack.run_streamed(
                        double_group,
                        &streamed_cfg,
                        cancel,
                        (txt, img),
                        &mut NoopBlockHooks,
                        || source.open(),
                        |view, idx| source.materialize_double(view, idx, cancel),
                        |(txt, img)| {
                            mlx_gen::exec_policy::materialize_all([txt, img])?;
                            source.verify_materialized_window()
                        },
                        run_double,
                    )?;
                    out
                } else {
                    let (out, _) = stack.run_streamed(
                        double_group,
                        &streamed_cfg,
                        cancel,
                        (txt, img),
                        &mut step_cache_hooks,
                        || source.open(),
                        |view, idx| source.materialize_double(view, idx, cancel),
                        |(txt, img)| {
                            mlx_gen::exec_policy::materialize_all([txt, img])?;
                            source.verify_materialized_window()
                        },
                        run_double,
                    )?;
                    out
                }
            }
        };

        let hidden = if step_cache_hooks.was_skipped() {
            img
        } else {
            let txt_seq = txt.shape()[1];
            let hidden = bound.rows.pack(&txt, &img, 1)?;
            let ms = self.mod_single.forward(&temb)?;
            let hidden = match (effective_window, &stack, single_group) {
                (_, None, _) | (_, _, None) => hidden,
                (None, Some(stack), Some(single_group)) => {
                    let cancel = mlx_gen::CancelFlag::default();
                    let run_single = |block: &SingleBlock,
                                      hidden: Array,
                                      _kv: Option<&mlx_gen::block_stack::ExtraKvPayload<()>>,
                                      ctx: &mlx_gen::block_stack::BlockHookContext<'_>|
                     -> Result<Array> {
                        let idx = ctx.local_index;
                        block.forward(
                            &hidden,
                            &ms[0],
                            &cos,
                            &sin,
                            cache.map(|c| (c, idx)),
                            attention_plan,
                            bound.rows,
                            bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                        )
                    };
                    if mem.eval_cadence.is_none() {
                        let (out, _) = stack.run_resident(
                            single_group,
                            &self.single_blocks,
                            &stack_config,
                            &cancel,
                            hidden,
                            &mut NoopBlockHooks,
                            run_single,
                        )?;
                        out
                    } else {
                        let mut post_hook = MlxPostBlockHook::new(|hidden: Array, ctx| {
                            if mem.evaluates_after_block(ctx.local_index) {
                                mlx_gen::exec_policy::materialize(&hidden)?;
                            }
                            Ok(hidden)
                        });
                        let (out, _) = stack.run_resident(
                            single_group,
                            &self.single_blocks,
                            &stack_config,
                            &cancel,
                            hidden,
                            &mut post_hook,
                            run_single,
                        )?;
                        out
                    }
                }
                (Some((size, cancel)), Some(stack), Some(single_group)) => {
                    let source = self.block_stream.as_ref().ok_or_else(|| {
                        Error::Unsupported("flux2: no snapshot-backed block stream".to_owned())
                    })?;
                    let streamed_cfg = stack_config
                        .clone()
                        .with_window(Some(size))
                        .with_cancel_per_block(false);
                    let (out, _) = stack.run_streamed(
                        single_group,
                        &streamed_cfg,
                        cancel,
                        hidden,
                        &mut NoopBlockHooks,
                        || source.open(),
                        |view, idx| source.materialize_single(view, idx, cancel),
                        |hidden| {
                            mlx_gen::exec_policy::materialize(hidden)?;
                            source.verify_materialized_window()
                        },
                        |block, hidden, _kv, ctx| {
                            let idx = ctx.local_index;
                            block.forward(
                                &hidden,
                                &ms[0],
                                &cos,
                                &sin,
                                cache.map(|c| (c, idx)),
                                attention_plan,
                                bound.rows,
                                bound.guidance(ctx.perturbation.is_active().then_some(target_seq)),
                            )
                        },
                    )?;
                    out
                }
            };

            // Keep only the image tokens.
            let total_seq = hidden.shape()[1];
            if total_seq < txt_seq {
                return Err(Error::Msg(format!(
                    "flux2: combined sequence length {total_seq} is shorter than the text sequence {txt_seq}"
                )));
            }
            // Drop the text rows: keep the contiguous image run via a split boundary, not an arange
            // gather (F-111).
            let (_, img_out) = bound.rows.unpack(&hidden, 1)?;
            step_cache_hooks.capture_final(&img_out)?;
            img_out
        };
        let hidden = self.norm_out(&hidden, &temb)?;
        self.proj_out.forward(&hidden)
    }
}

// ---- sc-2292: FLUX.2-dev Fun-Controlnet-Union (VACE-style strict pose) -------------------------
//
// Port of `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union` (`videox_fun/models/flux2_transformer2d_control.py`):
// a VACE-style ControlNet (modified from `vace/models/wan/wan_vace.py`) added on the FIRST 4 of dev's
// 8 base double blocks (`control_layers = range(0, num_double_layers, 2) = [0, 2, 4, 6]`). A
// `control_img_in` patch embedder maps the packed control context (control latent 128 + mask 4 +
// inpaint latent 128 = 260) into the inner dim; N control double blocks thread an internal
// `(c_image, txt)` pair — block 0 seeds `c = before_proj(c) + img_embed`, each runs a full base
// double-block forward and emits `after_proj(c)` as its hint — and the hints are added into the base
// image stream after the matching base double blocks, scaled by `control_context_scale`. The control
// blocks reuse the base `double_stream_modulation_{img,txt}` + RoPE (the fork passes them through);
// the threaded `txt` is local to the control stack (the base caption stream is untouched).

/// In-features of `control_img_in`: the packed control context = control latent (128) + mask (4) +
/// inpaint latent (128) = 260, per `pipeline_flux2_control.py`
/// (`torch.concat([control_latents, mask_condition, inpaint_latent], dim=2)`).
pub const CONTROL_IN_DIM: i32 = 260;

/// One VACE control block: a full FLUX.2 double block (its own attn / ff / ff_context weights) plus
/// the `after_proj` hint projection (every block) and `before_proj` (block 0 only) seeding the
/// control branch from the base image embedding. Port of `Flux2ControlTransformerBlock`.
struct Flux2ControlBlock {
    base: DoubleBlock,
    /// `before_proj(c) + img_embed` seeds block 0 (`None` for the rest). Bias-carrying.
    before_proj: Option<AdaptableLinear>,
    /// `after_proj(c)` — the per-block hint added into the base image stream. Bias-carrying.
    after_proj: AdaptableLinear,
}

impl Flux2ControlBlock {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        head_dim: i32,
        has_before_proj: bool,
    ) -> Result<Self> {
        // The control block's attn/ff/ff_context keys match a base double block 1:1; load dense
        // (the bf16 control overlay is small enough to quantize in place after load).
        let base = DoubleBlock::from_weights(w, prefix, heads, head_dim, None)?;
        let after_proj = mlx_gen::quant::lin(
            w,
            &format!("{prefix}.after_proj"),
            true,
            mlx_gen::quant::DEFAULT_GROUP_SIZE,
        )?;
        let before_proj = if has_before_proj {
            Some(mlx_gen::quant::lin(
                w,
                &format!("{prefix}.before_proj"),
                true,
                mlx_gen::quant::DEFAULT_GROUP_SIZE,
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

    /// Quantize the block's base double block + the `after_proj`/`before_proj` projections (all
    /// `% 64 == 0`). The control Linear excluded from load-time packing is `control_img_in` (260 in-features), handled
    /// in [`Flux2ControlBranch::quantize`].
    fn quantize(&mut self, bits: i32) -> Result<()> {
        self.base.quantize(bits)?;
        self.after_proj.quantize(bits, None)?;
        if let Some(bp) = &mut self.before_proj {
            bp.quantize(bits, None)?;
        }
        Ok(())
    }
}

/// The FLUX.2-dev Fun-Controlnet-Union control branch (sc-2292): the `control_img_in` patch embedder
/// plus the N control blocks injecting hints into the base double blocks at `control_layers`. Built
/// from the Fun-Controlnet-Union checkpoint and driven by [`Flux2Transformer::forward_with_control`].
pub struct Flux2ControlBranch {
    /// `control_img_in`: 260 → inner. Retains its source format because 260 is not group-64 aligned.
    /// The fork's load-time affine quantization predicate skips it. Bias-carrying.
    control_img_in: AdaptableLinear,
    blocks: Vec<Flux2ControlBlock>,
    /// Base double-block indices each control block injects into (`control_layers`); `places[n]` is
    /// the base index for hint `n` (`[0, 2, 4, 6]` for dev's 8 double blocks).
    places: Vec<usize>,
}

/// Shared conditioning module specification for FLUX.2 ControlNet-Union (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the MLX control denoise loop
/// executes two-phase `low_res_start`.
pub fn flux2_controlnet_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::controlnet("flux2_controlnet_union", BoundaryRebuildSupport::Supported)
}

/// Shared conditioning module specification for FLUX.2 own-geometry reference-token concatenation
/// (`COMP-5` / `SW-7008`): reference latents carry their own RoPE coordinates independent of the
/// target phase grid (`GeometryFree`).
pub fn flux2_ref_concat_module_spec() -> ConditioningModuleSpec {
    ConditioningModuleSpec::reference_concat(
        "flux2_ref_concat",
        ReferenceConcatMode::OwnGeometry,
        BoundaryRebuildSupport::Supported,
        vec![
            mlx_gen::ConditioningKind::Reference,
            mlx_gen::ConditioningKind::MultiReference,
        ],
    )
    .with_proof_qualified()
}

impl Flux2ControlBranch {
    /// Build from the Fun-Controlnet-Union checkpoint (`control` Weights). Keys are un-prefixed for a
    /// real checkpoint (`control_img_in.*`, `control_transformer_blocks.{i}.*`); `prefix` is e.g.
    /// `"w"` for a synthetic fixture. `control_layers = range(0, num_double_layers, 2)`.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Flux2Config) -> Result<Self> {
        let p = |s: &str| {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };
        let heads = cfg.num_heads as i32;
        let head_dim = cfg.head_dim as i32;
        let places = cfg.control_layer_places();
        let control_img_in = mlx_gen::quant::lin(
            w,
            &p("control_img_in"),
            true,
            mlx_gen::quant::DEFAULT_GROUP_SIZE,
        )?;
        let blocks = (0..places.len())
            .map(|i| {
                Flux2ControlBlock::from_weights(
                    w,
                    &p(&format!("control_transformer_blocks.{i}")),
                    heads,
                    head_dim,
                    i == 0,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            control_img_in,
            blocks,
            places,
        })
    }

    /// Quantize the control blocks (+ their `after_proj`/`before_proj`); `control_img_in` retains its source format.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for b in &mut self.blocks {
            b.quantize(bits)?;
        }
        Ok(())
    }

    /// The number of per-block control hints this branch emits (= the number of control blocks =
    /// `control_layers.len()`). Exposed for the sc-8978 numeric golden.
    pub fn num_hints(&self) -> usize {
        self.blocks.len()
    }

    /// Run the control stack → per-block hints (the fork's `forward_control`). `img_embed`/`txt_embed`
    /// are the post-embedder base streams; `control_context` is the packed 260-ch control context;
    /// `img_mod`/`txt_mod`/`cos`/`sin` are the shared base double-stream modulation + RoPE (the control
    /// blocks reuse the base modulation, per the fork). The threaded `txt` is local to the control
    /// stack — only the image-stream hints leave. `pub` so the sc-8978 numeric golden can drive it
    /// directly against the authoritative VideoX-Fun `Flux2ControlTransformer2DModel.forward_control`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_control(
        &self,
        img_embed: &Array,
        txt_embed: &Array,
        control_context: &Array,
        img_mod: &[(Array, Array, Array); 2],
        txt_mod: &[(Array, Array, Array); 2],
        cos: &Array,
        sin: &Array,
    ) -> Result<Vec<Array>> {
        self.forward_control_with_attention(
            img_embed,
            txt_embed,
            control_context,
            img_mod,
            txt_mod,
            cos,
            sin,
            AttentionPlan::UNBOUNDED,
        )
    }

    /// As [`Self::forward_control`], threading a bounded [`AttentionPlan`] through each control
    /// double block (OPT-10).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_control_with_attention(
        &self,
        img_embed: &Array,
        txt_embed: &Array,
        control_context: &Array,
        img_mod: &[(Array, Array, Array); 2],
        txt_mod: &[(Array, Array, Array); 2],
        cos: &Array,
        sin: &Array,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Vec<Array>> {
        let mut c = self
            .control_img_in
            .forward(&require_f32_input(control_context)?)?;
        let mut txt = txt_embed.clone();
        let mut hints = Vec::with_capacity(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate() {
            if i == 0 {
                let bp = block.before_proj.as_ref().ok_or_else(|| {
                    Error::Msg("flux2 control block 0 is missing before_proj".into())
                })?;
                c = add(&bp.forward(&c)?, img_embed)?;
            }
            let rows = JointRows::plain(txt.shape()[1], c.shape()[1]);
            let (new_txt, new_c) = block.base.forward(
                c,
                txt,
                img_mod,
                txt_mod,
                cos,
                sin,
                None,
                None,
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

/// The FLUX.2-dev base MMDiT + its Fun-Controlnet-Union control branch (sc-2292). Composes the
/// parity-proven [`Flux2Transformer`] with a [`Flux2ControlBranch`]; [`forward`](Self::forward)
/// threads the control context + scale, and [`quantize`](Self::quantize) packs both (the base
/// no-ops if it was loaded pre-quantized; the dense control overlay packs here).
pub struct Flux2ControlTransformer {
    base: Flux2Transformer,
    branch: Flux2ControlBranch,
}

impl Flux2ControlTransformer {
    pub fn new(base: Flux2Transformer, branch: Flux2ControlBranch) -> Self {
        Self { base, branch }
    }

    /// Quantize the base + the control branch. On a dev pre-quantized snapshot (sc-5917) the base is
    /// already packed, so `base.quantize` is a no-op; the bf16 control overlay packs here.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.base.quantize(bits)?;
        self.branch.quantize(bits)?;
        Ok(())
    }

    /// Adapter host = the base DiT (LoRA/LoKr target; the control branch is never an adapter target,
    /// mirroring the Z-Image control port).
    pub fn base_mut(&mut self) -> &mut Flux2Transformer {
        &mut self.base
    }

    /// Whether the base transformer is backed by a deferred snapshot block stream.
    pub fn has_block_stream(&self) -> bool {
        self.base.has_block_stream()
    }

    /// Whether the base transformer runs quantized projections (resident or streamed).
    pub fn is_quantized(&self) -> bool {
        self.base.is_quantized()
    }

    /// Control forward: latent `[B, seq, in]` + text embeds + ids + timestep + embedded `guidance` +
    /// packed `control_context` (260ch, same image seq as the latent) + `control_context_scale`.
    /// Returns the velocity `[B, seq_img, out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Array,
        control_context_scale: f32,
    ) -> Result<Array> {
        self.forward_with_mem(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control_context,
            control_context_scale,
            &MemoryConfig::OFF,
        )
    }

    /// As [`Self::forward`], with an explicit [`MemoryConfig`] (sc-18317) so the dev-control generate
    /// path can honour a request's typed graph-evaluation cadence / FFN chunk. `MemoryConfig::OFF` is
    /// byte-identical to [`Self::forward`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mem(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Array,
        control_context_scale: f32,
        mem: &MemoryConfig,
    ) -> Result<Array> {
        self.forward_with_mem_pag(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control_context,
            control_context_scale,
            mem,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mem_pag(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Array,
        control_context_scale: f32,
        mem: &MemoryConfig,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        self.forward_with_mem_pag_options(
            hidden_states,
            encoder_hidden_states,
            img_ids,
            txt_ids,
            timestep,
            guidance,
            control_context,
            control_context_scale,
            mem,
            AttentionPlan::UNBOUNDED,
            None,
            pag_layers,
            None,
        )
    }

    /// As [`Self::forward_with_mem_pag`] with explicit bounded attention and transformer
    /// block-window streaming options (OPT-10), and active NAG (which refuses active PAG).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_mem_pag_options(
        &self,
        hidden_states: &Array,
        encoder_hidden_states: &Array,
        img_ids: &Array,
        txt_ids: &Array,
        timestep: f32,
        guidance: Option<f32>,
        control_context: &Array,
        control_context_scale: f32,
        mem: &MemoryConfig,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &mlx_gen::CancelFlag)>,
        pag_layers: Option<&[u32]>,
        nag: Option<Flux2Nag<'_>>,
    ) -> Result<Array> {
        self.base.forward_with_control_mem_pag_options(
            &Flux2ForwardInputs {
                hidden_states,
                encoder_hidden_states,
                img_ids,
                txt_ids,
                timestep,
                guidance,
            },
            (&self.branch, control_context, control_context_scale),
            mem,
            attention_plan,
            block_window,
            pag_layers,
            nag,
        )
    }
}

// ---- LoRA/LoKr adapter routing (sc-2646) ------------------------------------------------------
//
// The Rust analog of the fork's `Flux2LoRAMapping`: map the trained-file (diffusers) module paths
// to the crate's `AdaptableLinear` fields, across the FULL transformer-only surface (globals +
// double + single blocks). VAE + Qwen3 TE are NOT LoRA targets. The fork's standard/diffusers
// naming is what these resolve (bare / `transformer.` / `diffusion_model.` prefixes are stripped by
// the core loader before the path reaches here); the BFL/ComfyUI fused-qkv-split + kohya `lora_unet_`
// namings are a separate cross-family format (sc-2618), not handled here.

impl AdaptableHost for Modulation {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["linear"] => Some(self.inner.linear_mut()),
            _ => None,
        }
    }
}

impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["linear_in"] => Some(&mut self.linear_in),
            ["linear_out"] => Some(&mut self.linear_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["linear_in", "linear_out"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for DoubleAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        // Trained-file (diffusers) naming → fields: image stream `to_q/k/v`/`to_out`; text stream
        // `add_{q,k,v}_proj` → `add_{q,k,v}` and `to_add_out`.
        match path {
            ["to_q"] => Some(&mut self.to_q),
            ["to_k"] => Some(&mut self.to_k),
            ["to_v"] => Some(&mut self.to_v),
            // The fork accepts both the bare `to_out` and the HF-style `to_out.0` (diffusers wraps
            // the output projection in a `Sequential[Linear, Dropout]`); both address this Linear.
            ["to_out"] | ["to_out", "0"] => Some(&mut self.to_out),
            ["add_q_proj"] => Some(&mut self.add_q),
            ["add_k_proj"] => Some(&mut self.add_k),
            ["add_v_proj"] => Some(&mut self.add_v),
            ["to_add_out"] => Some(&mut self.to_add_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        // Both `to_out` and the HF-style `to_out.0` alias resolve to the output projection, and the
        // fork carries a `lora_unet_…_attn_to_out` *and* `…_attn_to_out_0` kohya pattern — emit both
        // so either flattened spelling resolves.
        [
            "to_q",
            "to_k",
            "to_v",
            "to_out",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }
}

impl AdaptableHost for DoubleBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            ["ff", rest @ ..] => self.ff.adaptable_mut(rest),
            ["ff_context", rest @ ..] => self.ff_context.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.extend(prefixed_paths("ff", &self.ff));
        out.extend(prefixed_paths("ff_context", &self.ff_context));
        out
    }
}

impl AdaptableHost for SingleBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        // The fused `to_qkv_mlp_proj` takes a single LoRA covering q/k/v/mlp jointly (the fork maps
        // it as one target); `to_out` is the output projection.
        match path {
            ["attn", "to_qkv_mlp_proj"] => Some(&mut self.to_qkv_mlp),
            ["attn", "to_out"] => Some(&mut self.to_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["attn.to_qkv_mlp_proj", "attn.to_out"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for Flux2Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // Globals.
            ["x_embedder"] => Some(&mut self.x_embedder),
            ["context_embedder"] => Some(&mut self.context_embedder),
            ["proj_out"] => Some(&mut self.proj_out),
            ["norm_out", "linear"] => Some(&mut self.norm_out_linear),
            ["double_stream_modulation_img", rest @ ..] => self.mod_img.adaptable_mut(rest),
            ["double_stream_modulation_txt", rest @ ..] => self.mod_txt.adaptable_mut(rest),
            ["single_stream_modulation", rest @ ..] => self.mod_single.adaptable_mut(rest),
            ["time_guidance_embed", "linear_1"] => Some(&mut self.time_linear1),
            ["time_guidance_embed", "linear_2"] => Some(&mut self.time_linear2),
            // The embedded-guidance branch (`time_guidance_embed.guidance_embedder.linear_{1,2}`)
            // exists only on FLUX.2-**dev** (sc-5920); klein is guidance-distilled so these fields
            // are `None` → `as_mut()` yields `None` → unmatched, exactly as before. Routed for
            // symmetry with the timestep branch above so a dev "all-linear" LoRA that includes the
            // guidance embedder resolves instead of failing the strict no-silent-drop apply.
            ["time_guidance_embed", "guidance_embedder", "linear_1"] => {
                self.guidance_linear1.as_mut()
            }
            ["time_guidance_embed", "guidance_embedder", "linear_2"] => {
                self.guidance_linear2.as_mut()
            }
            ["transformer_blocks", n, rest @ ..] => self
                .double_blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["single_transformer_blocks", n, rest @ ..] => self
                .single_blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            _ => None,
        }
    }

    /// kohya-reachable targets (sc-2618): the diffusers-named double + single block linears. Globals
    /// (`x_embedder`/`context_embedder`/`proj_out`/`norm_out`/the modulations/`time_guidance_embed`)
    /// carry no `lora_unet_` pattern in the fork mapping, so they are excluded (reachable via the
    /// dotted form). The fused→split BFL convention (`double_blocks_*`/`single_blocks_*`) is a
    /// different format (sc-2743) and is intentionally NOT enumerated → such keys surface as unmatched.
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.double_blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("transformer_blocks.{i}"), b));
        }
        for (i, b) in self.single_blocks.iter().enumerate() {
            out.extend(prefixed_paths(&format!("single_transformer_blocks.{i}"), b));
        }
        out
    }

    /// BFL / ComfyUI fused→split targets (sc-2743), the Rust analog of the fork's
    /// `Flux2LoRAMapping._get_bfl_*` + the `base_model.model.` global renames. Three things sc-2618's
    /// diffusers/peft/kohya paths can't do, all here:
    /// - **fused-qkv split**: the BFL `double_blocks.{n}.{img,txt}_attn.qkv` linear is one fused
    ///   `[3·inner, …]` projection; FLUX.2's model keeps q/k/v SEPARATE (`attn.to_q/to_k/to_v`,
    ///   `add_{q,k,v}_proj`), so each destination row-slices its third (equal 3-way; `inner`-independent).
    /// - **BFL module renames**: `img_attn.proj`→`to_out`, `txt_attn.proj`→`to_add_out`,
    ///   `{img,txt}_mlp.{0,2}`→`ff{_context}.linear_{in,out}`, `single_blocks.{n}.linear{1,2}`→
    ///   `attn.{to_qkv_mlp_proj,to_out}` (linear1 stays FUSED in FLUX.2 → no split), and the global
    ///   `base_model.model.` renames (`img_in`→`x_embedder`, `final_layer.linear`→`proj_out`, …).
    /// - **the `diffusion_model.` / `base_model.model.` dotted prefixes** carrying BFL module names.
    ///
    /// klein-absent globals (`norm_out`, `guidance_linear_*`) have no `base_model.model.` BFL spelling
    /// in the fork, so they're omitted; their diffusers-named forms stay peft-reachable. The 4-way
    /// qkv-mlp split (`_split_qkv_mlp_up`) is FLUX.1's (separate `proj_mlp`) and lands with sc-2657.
    fn bfl_targets(&self) -> Vec<BflTarget> {
        let table = mlx_gen::gen_core::adapter_routing::families::flux2_mlx_alias_table();
        mlx_gen::adapters::loader::bfl_targets_from_alias_table(
            &table,
            &[
                ("double_blocks", self.double_blocks.len()),
                ("single_blocks", self.single_blocks.len()),
            ],
            &["diffusion_model.", "base_model.model."],
            &["base_model.model."],
            true,
        )
    }
}

/// Configuration glue so callers can keep the transformer's dims in one place.
pub type Flux2TransformerConfig = Flux2Config;

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::adapters::loader::LoraRowSlice;
    use mlx_gen::adapters::{install_adapter, Adapter};
    use mlx_gen::attention::slice_axis;

    #[test]
    fn retained_binary_swiglu_matches_oneshot_and_preserves_numeric_contract() {
        use mlx_gen::diagnostics::{
            self, CompileDisposition, DiagnosticCounter, ToggleDisposition, RETAINED_COMPILATION,
        };
        use mlx_rs::Dtype::{Bfloat16, Float32};

        for dtype in [Float32, Bfloat16] {
            let x = Array::from_slice(&[1.0f32, -2.0, 0.5, 3.0, -0.25, 2.0, 4.0, -1.0], &[1, 1, 8])
                .as_dtype(dtype)
                .unwrap();
            set_compile_glue(false);
            let eager = swiglu(&x).unwrap();
            eager.eval().unwrap();

            mlx_rs::transforms::compile::clear_cache();
            let scope =
                diagnostics::begin_request(format!("flux2-oneshot-binary-{dtype:?}"), "test")
                    .unwrap();
            set_compile_glue(true);
            let oneshot = swiglu(&x).unwrap();
            oneshot.eval().unwrap();
            let oneshot_report = scope.finish();
            set_compile_glue(false);
            assert_eq!(
                oneshot_report.counters,
                vec![DiagnosticCounter::Compile {
                    site: SITE_SWIGLU,
                    disposition: CompileDisposition::OneShot,
                    count: 1,
                }],
                "no-toggle request must record only the one-shot compile"
            );

            mlx_rs::transforms::compile::clear_cache();
            RETAINED_SWIGLU.with(|slot| *slot.borrow_mut() = None);
            let scope = diagnostics::begin_request_with_toggles(
                format!("flux2-retained-binary-{dtype:?}"),
                "test",
                &[RETAINED_COMPILATION],
            )
            .unwrap();
            set_compile_glue(true);
            let first = swiglu(&x).unwrap();
            first.eval().unwrap();
            let second = swiglu(&x).unwrap();
            second.eval().unwrap();
            let retained_report = scope.finish();
            set_compile_glue(false);
            assert_eq!(
                retained_report.counters,
                vec![
                    DiagnosticCounter::Compile {
                        site: SITE_SWIGLU,
                        disposition: CompileDisposition::RetainedMiss,
                        count: 1,
                    },
                    DiagnosticCounter::Compile {
                        site: SITE_SWIGLU,
                        disposition: CompileDisposition::RetainedHit,
                        count: 1,
                    },
                    DiagnosticCounter::Toggle {
                        toggle: RETAINED_COMPILATION,
                        disposition: ToggleDisposition::Applied,
                        count: 2,
                    },
                ],
                "retained request must prove one miss, one hit, and two applied calls"
            );

            assert_eq!(eager.dtype(), dtype);
            assert_eq!(oneshot.dtype(), dtype);
            assert_eq!(first.dtype(), dtype);
            assert_eq!(second.dtype(), dtype);
            assert_eq!(
                first, oneshot,
                "retained miss must match one-shot {dtype:?}"
            );
            assert_eq!(
                second, oneshot,
                "retained hit must match one-shot {dtype:?}"
            );

            // MLX 0.32 fused f32 elementwise glue may round 1-2 ULP differently from eager, while
            // bf16 remains bit-identical. Retention must not change either established contract.
            let tol = if dtype == Float32 {
                mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
            } else {
                0.0
            };
            let rel = mlx_gen::nn::max_rel_diff(&oneshot, &eager);
            assert!(
                rel <= tol,
                "swiglu one-shot vs eager {dtype:?}: rel|Δ|={rel:e} exceeds {tol:e}"
            );
            assert_eq!(mlx_gen::nn::max_rel_diff(&first, &eager), rel);
            assert_eq!(mlx_gen::nn::max_rel_diff(&second, &eager), rel);
        }
        RETAINED_SWIGLU.with(|slot| *slot.borrow_mut() = None);
    }

    #[test]
    fn timestep_embedding_shape_and_flip() {
        let t = Array::from_slice(&[1000.0f32], &[1]);
        let emb = timestep_embedding(&t, 256).unwrap();
        assert_eq!(emb.shape(), &[1, 256]);
    }

    // ---- sc-2646 adapter routing (diffusers-name → field translation) -------------------------

    fn dummy_lin() -> AdaptableLinear {
        AdaptableLinear::dense(Array::from_slice(&[0.0f32], &[1, 1]), None)
    }
    fn dummy_arr() -> Array {
        Array::from_slice(&[1.0f32], &[1])
    }
    fn noop_adapter() -> Adapter {
        Adapter::Lora {
            a: Array::from_slice(&[0.0f32], &[1, 1]),
            b: Array::from_slice(&[0.0f32], &[1, 1]),
            scale: 0.0,
        }
    }
    /// Path resolves iff installing a no-op adapter there succeeds.
    fn resolves(host: &mut impl AdaptableHost, path: &str) -> bool {
        install_adapter(host, path, noop_adapter()).is_ok()
    }

    fn double_attn() -> DoubleAttention {
        DoubleAttention {
            to_q: dummy_lin(),
            to_k: dummy_lin(),
            to_v: dummy_lin(),
            to_out: dummy_lin(),
            norm_q: dummy_arr(),
            norm_k: dummy_arr(),
            add_q: dummy_lin(),
            add_k: dummy_lin(),
            add_v: dummy_lin(),
            to_add_out: dummy_lin(),
            norm_added_q: dummy_arr(),
            norm_added_k: dummy_arr(),
            heads: 1,
            head_dim: 1,
        }
    }

    #[test]
    fn double_attention_routes_diffusers_names() {
        let mut attn = double_attn();
        for p in [
            "to_q",
            "to_k",
            "to_v",
            "to_out",
            "to_out.0", // HF-style diffusers Sequential alias (the fork accepts both)
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
        ] {
            assert!(resolves(&mut attn, p), "{p} should resolve");
        }
        // Internal field names + off-surface must not resolve.
        for p in ["add_q", "add_k", "add_v", "to_add_out.0", "qkv"] {
            assert!(!resolves(&mut attn, p), "{p} must not resolve");
        }
    }

    #[test]
    fn double_block_routes_attn_and_ffs() {
        let mut block = DoubleBlock {
            attn: double_attn(),
            ff: FeedForward {
                linear_in: dummy_lin(),
                linear_out: dummy_lin(),
            },
            ff_context: FeedForward {
                linear_in: dummy_lin(),
                linear_out: dummy_lin(),
            },
        };
        for p in [
            "attn.to_q",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.linear_in",
            "ff.linear_out",
            "ff_context.linear_in",
            "ff_context.linear_out",
        ] {
            assert!(resolves(&mut block, p), "{p} should resolve");
        }
        for p in ["ff.net.0.proj", "mlp.linear_in", "attn.to_qkv_mlp_proj"] {
            assert!(!resolves(&mut block, p), "{p} must not resolve");
        }
    }

    #[test]
    fn single_block_routes_fused_qkv_mlp() {
        let mut block = SingleBlock {
            to_qkv_mlp: dummy_lin(),
            to_out: dummy_lin(),
            norm_q: dummy_arr(),
            norm_k: dummy_arr(),
            heads: 1,
            head_dim: 1,
            inner: 1,
        };
        // The fused projection is addressed by its checkpoint name `attn.to_qkv_mlp_proj`.
        assert!(resolves(&mut block, "attn.to_qkv_mlp_proj"));
        assert!(resolves(&mut block, "attn.to_out"));
        // The internal field name + split q/k/v must NOT resolve (single LoRA covers them jointly).
        for p in ["to_qkv_mlp", "attn.to_q", "attn.to_qkv_mlp_proj.0"] {
            assert!(!resolves(&mut block, p), "{p} must not resolve");
        }
    }

    #[test]
    fn modulation_and_feed_forward_route_leaf_names() {
        let mut m = modulation(1);
        assert!(resolves(&mut m, "linear"));
        assert!(!resolves(&mut m, "weight"));

        let mut ff = FeedForward {
            linear_in: dummy_lin(),
            linear_out: dummy_lin(),
        };
        assert!(resolves(&mut ff, "linear_in"));
        assert!(resolves(&mut ff, "linear_out"));
        assert!(!resolves(&mut ff, "net.0.proj"));
    }

    fn ff() -> FeedForward {
        FeedForward {
            linear_in: dummy_lin(),
            linear_out: dummy_lin(),
        }
    }
    fn modulation(sets: usize) -> Modulation {
        Modulation {
            inner: mlx_gen::adaln::Modulation::new(dummy_lin(), 3 * sets),
            sets,
        }
    }

    /// A minimal transformer (1 double + 1 single block) for the top-level key→module routing —
    /// the globals' diffusers-name translations + the block-index parse.
    fn tiny_transformer() -> Flux2Transformer {
        Flux2Transformer {
            pos_embed: Flux2PosEmbed::new(2000.0, [32, 32, 32, 32]),
            time_linear1: dummy_lin(),
            time_linear2: dummy_lin(),
            guidance_linear1: None,
            guidance_linear2: None,
            mod_img: modulation(2),
            mod_txt: modulation(2),
            mod_single: modulation(1),
            x_embedder: dummy_lin(),
            context_embedder: dummy_lin(),
            double_blocks: vec![DoubleBlock {
                attn: double_attn(),
                ff: ff(),
                ff_context: ff(),
            }],
            single_blocks: vec![SingleBlock {
                to_qkv_mlp: dummy_lin(),
                to_out: dummy_lin(),
                norm_q: dummy_arr(),
                norm_k: dummy_arr(),
                heads: 1,
                head_dim: 1,
                inner: 1,
            }],
            norm_out_linear: dummy_lin(),
            proj_out: dummy_lin(),
            time_channels: 256,
            block_stream: None,
        }
    }

    #[test]
    fn transformer_routes_full_diffusers_surface() {
        let mut t = tiny_transformer();
        // Globals (diffusers names → internal fields).
        for p in [
            "x_embedder",
            "context_embedder",
            "proj_out",
            "norm_out.linear",
            "double_stream_modulation_img.linear",
            "double_stream_modulation_txt.linear",
            "single_stream_modulation.linear",
            "time_guidance_embed.linear_1",
            "time_guidance_embed.linear_2",
            // Double block 0.
            "transformer_blocks.0.attn.to_q",
            "transformer_blocks.0.attn.add_k_proj",
            "transformer_blocks.0.attn.to_add_out",
            "transformer_blocks.0.ff.linear_in",
            "transformer_blocks.0.ff_context.linear_out",
            // Single block 0.
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
            "single_transformer_blocks.0.attn.to_out",
        ] {
            assert!(resolves(&mut t, p), "{p} should resolve");
        }
        // Off-surface / wrong index / klein-absent guidance linears must NOT resolve.
        for p in [
            "norm_out_linear",
            "time_guidance_embed.guidance_linear_1",
            "transformer_blocks.1.attn.to_q", // only 1 double block here
            "single_transformer_blocks.5.attn.to_out",
            "transformer_blocks.0.attn.qkv",
            "vae.encoder",
        ] {
            assert!(!resolves(&mut t, p), "{p} must not resolve");
        }
    }

    // ---- sc-2618 kohya `lora_unet_` routing (no real weights) ---------------------------------

    fn scratch_file(tmp: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        // Per-process scratch dir: two concurrent `cargo test` processes share `$TMPDIR`, so a fixed
        // name lets one run's fixtures be rewritten under the other's feet.
        let dir = tmp.path().join("mlx_gen_flux2_kohya_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// `adaptable_paths()` is the kohya-reachable surface; every entry must resolve via
    /// `adaptable_mut` (drift guard) and flatten to a collision-free stem (so the table is 1:1).
    #[test]
    fn adaptable_paths_resolve_and_flatten_uniquely() {
        let mut t = tiny_transformer();
        let paths = t.adaptable_paths();
        assert!(!paths.is_empty());
        // Drift guard: each enumerated path resolves through the matcher.
        for p in &paths {
            assert!(
                resolves(&mut t, p),
                "enumerated {p} does not resolve via adaptable_mut"
            );
        }
        // Globals are excluded from the kohya surface.
        for g in [
            "x_embedder",
            "proj_out",
            "norm_out.linear",
            "time_guidance_embed.linear_1",
        ] {
            assert!(
                !paths.iter().any(|p| p == g),
                "global {g} must be excluded from kohya"
            );
        }
        // Collision-free flattening.
        let flat: std::collections::BTreeSet<String> =
            paths.iter().map(|p| p.replace('.', "_")).collect();
        assert_eq!(
            flat.len(),
            paths.len(),
            "two paths flattened to the same kohya stem"
        );
        // The `to_out` / `to_out.0` aliases both appear (the fork emits both kohya spellings).
        assert!(paths
            .iter()
            .any(|p| p == "transformer_blocks.0.attn.to_out"));
        assert!(paths
            .iter()
            .any(|p| p == "transformer_blocks.0.attn.to_out.0"));
    }

    /// A diffusers-named kohya file applies through the strict provider seam (every stem resolves).
    #[test]
    fn kohya_diffusers_applies() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};

        let small = Array::from_slice(&[0.01f32], &[1, 1]); // [r=1,in=1] / [out=1,r=1]
        let meta = None as Option<&std::collections::HashMap<String, String>>;

        // One kohya key pair per reachable stem.
        let mut t = tiny_transformer();
        let n = t.adaptable_paths().len();
        let mut arrays: Vec<(String, &Array)> = Vec::new();
        for stem in t.adaptable_paths().iter().map(|p| p.replace('.', "_")) {
            arrays.push((format!("lora_unet_{stem}.lora_down.weight"), &small));
            arrays.push((format!("lora_unet_{stem}.lora_up.weight"), &small));
        }
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let path = scratch_file(&tmp, "flux2_kohya_diffusers.safetensors");
        Array::save_safetensors(refs, meta, &path).unwrap();
        let report = apply_flux2_adapters(
            &mut t,
            &[AdapterSpec {
                path,
                scale: 1.0,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(
            report.applied, n,
            "every diffusers-named kohya stem should resolve"
        );
        assert!(report.unmatched_paths.is_empty());
    }

    // ---- sc-5920 FLUX.2-dev adapters (wider/deeper graph + the dev guidance embedder) ----------
    //
    // dev shares the `Flux2Transformer` (so the klein adapter engine + key→module map serve it), but
    // its DiT is wider/deeper — 8 double + **48** single blocks (vs klein's 24) — and it carries the
    // embedded-guidance embedder klein lacks. These no-real-weight tests pin that the path-addressed
    // install covers the full dev graph; `dev_adapter_real_weights.rs` is the on-Mac render check.

    /// A dev-shaped transformer: 8 double + 48 single blocks and the embedded-guidance embedder
    /// present (`Some`) — the structural deltas from `tiny_transformer` (klein) that this story pins.
    fn dev_transformer() -> Flux2Transformer {
        Flux2Transformer {
            pos_embed: Flux2PosEmbed::new(2000.0, [32, 32, 32, 32]),
            time_linear1: dummy_lin(),
            time_linear2: dummy_lin(),
            // dev's embedded distilled-guidance branch (klein is `None` here).
            guidance_linear1: Some(dummy_lin()),
            guidance_linear2: Some(dummy_lin()),
            mod_img: modulation(2),
            mod_txt: modulation(2),
            mod_single: modulation(1),
            x_embedder: dummy_lin(),
            context_embedder: dummy_lin(),
            double_blocks: (0..8)
                .map(|_| DoubleBlock {
                    attn: double_attn(),
                    ff: ff(),
                    ff_context: ff(),
                })
                .collect(),
            single_blocks: (0..48)
                .map(|_| SingleBlock {
                    to_qkv_mlp: dummy_lin(),
                    to_out: dummy_lin(),
                    norm_q: dummy_arr(),
                    norm_k: dummy_arr(),
                    heads: 1,
                    head_dim: 1,
                    inner: 1,
                })
                .collect(),
            norm_out_linear: dummy_lin(),
            proj_out: dummy_lin(),
            time_channels: 256,
            block_stream: None,
        }
    }

    /// The dev key→module map resolves the WIDER/DEEPER graph (every one of the 8 double + 48 single
    /// blocks, incl. the last) plus the dev-only embedded-guidance embedder, and still rejects
    /// out-of-range indices.
    #[test]
    fn dev_routes_wider_graph_and_guidance_embedder() {
        let mut t = dev_transformer();

        // The dev embedded-guidance embedder resolves (on klein, `guidance_linear*` is `None` →
        // `as_mut()` is `None` → these would NOT resolve — the structural delta this story pins).
        for p in [
            "time_guidance_embed.guidance_embedder.linear_1",
            "time_guidance_embed.guidance_embedder.linear_2",
        ] {
            assert!(
                resolves(&mut t, p),
                "dev guidance embedder {p} should resolve"
            );
        }

        // Every double block (0..8) and EVERY single block (0..48), including the deepest indices that
        // klein's 24-block graph never reaches — the path-addressed install scales with the config.
        for i in 0..8 {
            for tgt in [
                "attn.to_q",
                "attn.to_add_out",
                "ff.linear_out",
                "ff_context.linear_in",
            ] {
                let p = format!("transformer_blocks.{i}.{tgt}");
                assert!(resolves(&mut t, &p), "{p} should resolve");
            }
        }
        for i in 0..48 {
            for tgt in ["attn.to_qkv_mlp_proj", "attn.to_out"] {
                let p = format!("single_transformer_blocks.{i}.{tgt}");
                assert!(resolves(&mut t, &p), "{p} should resolve");
            }
        }

        // Out of range for dev (8 double: 0..7; 48 single: 0..47) and the klein-spelled guidance
        // linears (not the dev `guidance_embedder.*` path) must NOT resolve.
        for p in [
            "transformer_blocks.8.attn.to_q",
            "single_transformer_blocks.48.attn.to_out",
            "time_guidance_embed.guidance_linear_1",
        ] {
            assert!(!resolves(&mut t, p), "{p} must not resolve");
        }
    }

    /// The full dev kohya surface applies through the strict provider: one `lora_unet_` key-pair per
    /// enumerated stem resolves, none unmatched. Pins the dev surface count = 8 double × 13 + 48
    /// single × 2 = 200 (klein's is 8×13 + 24×2 = 152), proving the wider/deeper graph is covered.
    #[test]
    fn dev_kohya_full_surface_applies() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};

        let small = Array::from_slice(&[0.01f32], &[1, 1]);
        let meta = None as Option<&std::collections::HashMap<String, String>>;

        let mut t = dev_transformer();
        let n = t.adaptable_paths().len();
        assert_eq!(n, 200, "dev kohya surface (8×13 double + 48×2 single)");

        let mut arrays: Vec<(String, &Array)> = Vec::new();
        for stem in t.adaptable_paths().iter().map(|p| p.replace('.', "_")) {
            arrays.push((format!("lora_unet_{stem}.lora_down.weight"), &small));
            arrays.push((format!("lora_unet_{stem}.lora_up.weight"), &small));
        }
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let path = scratch_file(&tmp, "flux2_dev_kohya_full.safetensors");
        Array::save_safetensors(refs, meta, &path).unwrap();
        let report = apply_flux2_adapters(
            &mut t,
            &[AdapterSpec {
                path,
                scale: 1.0,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(report.applied, n, "every dev kohya stem should resolve");
        assert!(report.unmatched_paths.is_empty());
    }

    /// A peft LoKr file (bare module paths, `networkType=lokr`) resolves + installs across a span of
    /// the dev graph (first/last single block, a deep double block) — LoKr falls out of the same
    /// family-agnostic engine as LoRA, on the wider graph.
    #[test]
    fn dev_lokr_resolves_on_wider_graph() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};

        // Minimal valid peft LoKr for a [1,1] base: w1=[1,1], low-rank w2 = w2_a@w2_b = [1,1] →
        // kron(w1, w2) reshapes to [1,1]. (The real-weight test exercises true block shapes.)
        let w1 = Array::from_slice(&[1.0f32], &[1, 1]);
        let w2a = Array::from_slice(&[0.5f32], &[1, 1]);
        let w2b = Array::from_slice(&[0.5f32], &[1, 1]);
        let targets = [
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
            "single_transformer_blocks.47.attn.to_out",
            "transformer_blocks.7.attn.to_q",
            "transformer_blocks.7.ff.linear_in",
        ];
        let mut arrays: Vec<(String, &Array)> = Vec::new();
        for tgt in targets {
            arrays.push((format!("{tgt}.lokr_w1"), &w1));
            arrays.push((format!("{tgt}.lokr_w2_a"), &w2a));
            arrays.push((format!("{tgt}.lokr_w2_b"), &w2b));
        }
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let mut md = std::collections::HashMap::new();
        md.insert("networkType".to_string(), "lokr".to_string());
        md.insert("rank".to_string(), "1".to_string());
        md.insert("alpha".to_string(), "1".to_string());
        let path = scratch_file(&tmp, "flux2_dev_lokr.safetensors");
        Array::save_safetensors(refs, Some(&md), &path).unwrap();

        let mut t = dev_transformer();
        let report = apply_flux2_adapters(
            &mut t,
            &[AdapterSpec {
                path,
                scale: 1.0,
                kind: AdapterKind::Lokr,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(
            report.applied,
            targets.len(),
            "every dev LoKr target should resolve"
        );
        assert!(report.unmatched_paths.is_empty());
        // Each target carries one real LoKr delta (not silently dropped / turned into a no-op).
        for tgt in targets {
            let segs: Vec<&str> = tgt.split('.').collect();
            let installed = AdaptableHost::adaptable_mut(&mut t, &segs)
                .unwrap()
                .adapters();
            assert!(
                matches!(installed, [Adapter::Lokr { .. }]),
                "expected exactly one LoKr adapter at {tgt}"
            );
        }
    }

    // ---- sc-2743 BFL / ComfyUI fused→split routing (no real weights) --------------------------

    /// The full `bfl_targets()` surface: drift guard (every target resolves), count, collision-free
    /// target paths, the fused-qkv 3-way fan-out, and the FLUX.2 single-block `linear1` staying FUSED.
    #[test]
    fn bfl_targets_resolve_full_surface() {
        let mut t = tiny_transformer();
        let targets = t.bfl_targets();
        // 8 globals + (1 double block × 12) + (1 single block × 2) = 22.
        assert_eq!(
            targets.len(),
            22,
            "BFL target count for a 1-double + 1-single tiny transformer"
        );
        // Drift guard: every BFL target path resolves through the matcher.
        for tg in &targets {
            let segs: Vec<&str> = tg.target_path.split('.').collect();
            assert!(
                AdaptableHost::adaptable_mut(&mut t, &segs).is_some(),
                "BFL target {} does not resolve via adaptable_mut",
                tg.target_path
            );
        }
        // Distinct destinations (the qkv fan-out is across DIFFERENT targets, never a collision).
        let distinct: std::collections::BTreeSet<&String> =
            targets.iter().map(|tg| &tg.target_path).collect();
        assert_eq!(distinct.len(), targets.len(), "two BFL targets collide");

        // Fused img-qkv up key feeds exactly to_q/to_k/to_v with Chunk index 0/1/2.
        let qkv_up = "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight";
        let mut fanned: Vec<(String, i32)> = targets
            .iter()
            .filter(|tg| tg.up_keys.iter().any(|k| k == qkv_up))
            .map(|tg| {
                let idx = match &tg.up_slice {
                    Some(LoraRowSlice::Chunk { index, .. }) => *index,
                    _ => panic!("qkv target {} lacks a Chunk up-slice", tg.target_path),
                };
                (tg.target_path.clone(), idx)
            })
            .collect();
        fanned.sort();
        assert_eq!(
            fanned,
            vec![
                ("transformer_blocks.0.attn.to_k".to_string(), 1),
                ("transformer_blocks.0.attn.to_q".to_string(), 0),
                ("transformer_blocks.0.attn.to_v".to_string(), 2),
            ]
        );

        // FLUX.2 single-block `linear1` stays FUSED → maps to `to_qkv_mlp_proj` with NO slice.
        let l1 = targets
            .iter()
            .find(|tg| tg.target_path == "single_transformer_blocks.0.attn.to_qkv_mlp_proj")
            .expect("single linear1 target");
        assert!(
            l1.up_slice.is_none() && l1.down_slice.is_none(),
            "FLUX.2 single linear1 must not split (it is fused in the model)"
        );
    }

    /// sc-2743 gate at the FLUX.2 dispatch level: a BFL *fused* qkv kohya file resolves and installs
    /// the BYTE-IDENTICAL `to_q/to_k/to_v` adapters as the equivalent diffusers split-target file
    /// (the diffusers path is fork-verified, sc-2646 → transitively the BFL path matches the fork).
    #[test]
    fn bfl_fused_qkv_resolves_and_splits_like_diffusers() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::adapters::Adapter;
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        let meta = None as Option<&std::collections::HashMap<String, String>>;

        // out=2 per head, 3 heads → fused up [6,1]; r=1 (not ÷3) → shared down [1,in=2]; alpha=4.
        let (inner, inp, r) = (2i32, 2i32, 1i32);
        let bq = [0.10f32, 0.11];
        let bk = [0.20f32, 0.21];
        let bv = [0.30f32, 0.31];
        let mut fused = bq.to_vec();
        fused.extend_from_slice(&bk);
        fused.extend_from_slice(&bv);
        let b_fused = Array::from_slice(&fused, &[3 * inner, r]);
        let b_q = Array::from_slice(&bq, &[inner, r]);
        let b_k = Array::from_slice(&bk, &[inner, r]);
        let b_v = Array::from_slice(&bv, &[inner, r]);
        let a = Array::from_slice(&[0.5f32, -0.5], &[r, inp]);
        let alpha = Array::from_slice(&[4.0f32], &[1]);

        let bpath = scratch_file(&tmp, "flux2_bfl_qkv.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight",
                    &b_fused,
                ),
                (
                    "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight",
                    &a,
                ),
                ("lora_unet_double_blocks_0_img_attn_qkv.alpha", &alpha),
            ],
            meta,
            &bpath,
        )
        .unwrap();
        let mut tb = tiny_transformer();
        let rb = apply_flux2_adapters(
            &mut tb,
            &[AdapterSpec {
                path: bpath,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(rb.applied, 3, "one fused qkv → three split targets");
        assert!(rb.unmatched_paths.is_empty());

        // Equivalent diffusers split-target file: per-head up, SHARED down, same alpha.
        let ppath = scratch_file(&tmp, "flux2_bfl_split_peft.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    &b_q,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    &a,
                ),
                ("transformer.transformer_blocks.0.attn.to_q.alpha", &alpha),
                (
                    "transformer.transformer_blocks.0.attn.to_k.lora_B.weight",
                    &b_k,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_k.lora_A.weight",
                    &a,
                ),
                ("transformer.transformer_blocks.0.attn.to_k.alpha", &alpha),
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_B.weight",
                    &b_v,
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_v.lora_A.weight",
                    &a,
                ),
                ("transformer.transformer_blocks.0.attn.to_v.alpha", &alpha),
            ],
            meta,
            &ppath,
        )
        .unwrap();
        let mut tp = tiny_transformer();
        apply_flux2_adapters(
            &mut tp,
            &[AdapterSpec {
                path: ppath,
                scale: 0.8,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();

        for tgt in ["to_q", "to_k", "to_v"] {
            let segs = ["transformer_blocks", "0", "attn", tgt];
            let pull = |t: &mut Flux2Transformer| match AdaptableHost::adaptable_mut(t, &segs)
                .unwrap()
                .adapters()
            {
                [Adapter::Lora { a, b, .. }] => (a.clone(), b.clone()),
                _ => panic!("expected one LoRA at {tgt}"),
            };
            let (ba, bb) = pull(&mut tb);
            let (pa, pb) = pull(&mut tp);
            assert!(
                mlx_rs::ops::array_eq(&ba, &pa, false)
                    .unwrap()
                    .item::<bool>()
                    && mlx_rs::ops::array_eq(&bb, &pb, false)
                        .unwrap()
                        .item::<bool>(),
                "BFL split and diffusers split installed different adapters at {tgt}"
            );
        }
    }

    /// sc-8345 regression: a metadata LoKr in BFL/ComfyUI `diffusion_model.` fused naming — the exact
    /// convention from the reported `flux2_klein_9b_edit` failure ("112 adapter target(s) matched no
    /// module") — must now resolve on the real `Flux2Transformer`. The fused img-qkv reconstructs at the
    /// fused shape and row-slices into to_q/to_k/to_v; the `img_attn.proj` rename lands whole on to_out.
    /// `apply_flux2_adapters` goes through the strict no-silent-drop policy, so the `.unwrap()` itself
    /// proves zero unmatched (pre-fix it would Err); correctness of each slice is checked against an
    /// independent reconstruct-then-slice (LoKr can't be expressed as a per-split file the way LoRA can).
    #[test]
    fn bfl_named_lokr_resolves_on_real_transformer() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::adapters::{reconstruct_lokr_delta, Adapter};
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        use mlx_rs::ops::indexing::TryIndexOp;
        use mlx_rs::Dtype;

        // tiny_transformer linears are all [1,1] → the fused img-qkv source is [3,1], proj is [1,1].
        let qkv_w1 = Array::from_slice(&[1.0f32, 0.5, -0.25], &[3, 1]);
        let qkv_w2 = Array::from_slice(&[2.0f32], &[1, 1]);
        let proj_w1 = Array::from_slice(&[0.3f32], &[1, 1]);
        let proj_w2 = Array::from_slice(&[1.5f32], &[1, 1]);
        let meta = std::collections::HashMap::from([
            ("networkType".to_string(), "lokr".to_string()),
            ("alpha".to_string(), "1.0".to_string()),
            ("rank".to_string(), "1".to_string()),
        ]);
        let path = scratch_file(&tmp, "flux2_bfl_lokr_diffmodel.safetensors");
        Array::save_safetensors(
            vec![
                (
                    "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1",
                    &qkv_w1,
                ),
                (
                    "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w2",
                    &qkv_w2,
                ),
                (
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w1",
                    &proj_w1,
                ),
                (
                    "diffusion_model.double_blocks.0.img_attn.proj.lokr_w2",
                    &proj_w2,
                ),
            ],
            Some(&meta),
            &path,
        )
        .unwrap();

        let mut t = tiny_transformer();
        let report = apply_flux2_adapters(
            &mut t,
            &[AdapterSpec {
                path,
                scale: 0.7,
                kind: AdapterKind::Lokr,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(report.applied, 4, "3 qkv splits + 1 proj rename");
        assert!(report.unmatched_paths.is_empty());

        let full = reconstruct_lokr_delta(
            1.0,
            1.0,
            &[3, 1],
            Some(&qkv_w1),
            None,
            None,
            Some(&qkv_w2),
            None,
            None,
            Dtype::Bfloat16,
        )
        .unwrap();
        for (idx, dst) in ["to_q", "to_k", "to_v"].iter().enumerate() {
            let segs = ["transformer_blocks", "0", "attn", dst];
            let lin = AdaptableHost::adaptable_mut(&mut t, &segs).unwrap();
            let Adapter::Lokr { delta, scale } = &lin.adapters()[0] else {
                panic!("expected a LoKr adapter at {dst}");
            };
            assert_eq!(*scale, 0.7);
            let start = idx as i32;
            let want = full.try_index((start..start + 1, ..)).unwrap();
            assert!(
                mlx_rs::ops::all_close(delta, &want, 1e-5, 1e-5, false)
                    .unwrap()
                    .item::<bool>(),
                "qkv split {dst} delta mismatch"
            );
        }
    }

    /// sc-2743: BFL plain renames resolve across all three prefix conventions — `base_model.model.`
    /// globals (`img_in`→`x_embedder`, `final_layer.linear`→`proj_out`), a `diffusion_model.` dotted
    /// block (`…img_attn.proj`→`to_out`), and a `base_model.model.` dotted single block
    /// (`…linear1`→`to_qkv_mlp_proj`).
    #[test]
    fn bfl_renames_and_prefixes_resolve() {
        let tmp = tempfile::tempdir().unwrap();
        use crate::adapters::apply_flux2_adapters;
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        let meta = None as Option<&std::collections::HashMap<String, String>>;
        let s = Array::from_slice(&[0.01f32], &[1, 1]);
        let path = scratch_file(&tmp, "flux2_bfl_renames.safetensors");
        Array::save_safetensors(
            vec![
                ("base_model.model.img_in.lora_A.weight", &s),
                ("base_model.model.img_in.lora_B.weight", &s),
                ("base_model.model.final_layer.linear.lora_A.weight", &s),
                ("base_model.model.final_layer.linear.lora_B.weight", &s),
                (
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight",
                    &s,
                ),
                (
                    "diffusion_model.double_blocks.0.img_attn.proj.lora_B.weight",
                    &s,
                ),
                ("base_model.model.single_blocks.0.linear1.lora_A.weight", &s),
                ("base_model.model.single_blocks.0.linear1.lora_B.weight", &s),
            ],
            meta,
            &path,
        )
        .unwrap();
        let mut t = tiny_transformer();
        let rep = apply_flux2_adapters(
            &mut t,
            &[AdapterSpec {
                path,
                scale: 1.0,
                kind: AdapterKind::Lora,
                pass_scales: None,
                moe_expert: None,
            }],
        )
        .unwrap();
        assert_eq!(
            rep.applied, 4,
            "all four BFL renames across the prefix conventions resolve"
        );
        assert!(rep.unmatched_paths.is_empty());
    }

    /// The private FLUX.2 PAG split this crate carried before SW-7518, kept verbatim as the oracle of
    /// the shared [`AttnPerturbation::PagPrefix`] composition that replaced it.
    fn retired_pag_split(
        q: &Array,
        k: &Array,
        v: &Array,
        txt_seq: i32,
        target_seq: i32,
        head_dim: i32,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        let b = q.shape()[0];
        let heads = q.shape()[1];
        let q_seq = q.shape()[2];
        let scale = (head_dim as f32).powf(-0.5);
        let target_end = txt_seq + target_seq;
        let q_parts = if q_seq > target_end {
            q.split_axis(&[txt_seq, target_end], 2)?
        } else {
            q.split_axis(&[txt_seq], 2)?
        };
        let o_txt = sdpa_budgeted_bhsd(&q_parts[0], k, v, scale, None, plan)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, txt_seq, heads * head_dim])?;
        let v_parts = if v.shape()[2] > target_end {
            v.split_axis(&[txt_seq, target_end], 2)?
        } else {
            v.split_axis(&[txt_seq], 2)?
        };
        let o_target = v_parts[1].transpose_axes(&[0, 2, 1, 3])?.reshape(&[
            b,
            target_seq,
            heads * head_dim,
        ])?;
        if q_seq > target_end {
            let ref_seq = q_seq - target_end;
            let o_ref = sdpa_budgeted_bhsd(&q_parts[2], k, v, scale, None, plan)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, ref_seq, heads * head_dim])?;
            Ok(concatenate_axis(&[&o_txt, &o_target, &o_ref], 1)?)
        } else {
            Ok(concatenate_axis(&[&o_txt, &o_target], 1)?)
        }
    }

    /// Deterministic `[1, h, rows, d]` values.
    fn bhsd_values(h: i32, rows: i32, d: i32, phase: f32) -> Array {
        let elems = (h * rows * d) as usize;
        let vals: Vec<f32> = (0..elems)
            .map(|i| (i as f32 * 0.29 + phase).sin())
            .collect();
        Array::from_slice(&vals, &[1, h, rows, d])
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        a.subtract(b)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
    }

    #[test]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_split() {
        let (h, d) = (2i32, 128i32);
        // The packed edit (`[txt, target, ref]` queries), the cached KV edit (`[txt, target]`
        // queries over `[txt, target, cached_ref]` K/V), and t2i.
        for (txt_seq, target_seq, ref_seq, cached) in [
            (3i32, 2i32, 3i32, false),
            (3, 2, 3, true),
            (4, 5, 0, false),
            (0, 3, 2, false),
        ] {
            let full = txt_seq + target_seq + ref_seq;
            for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                let q = bhsd_values(h, full, d, 0.2).as_dtype(dtype).unwrap();
                let k = bhsd_values(h, full, d, -0.4).as_dtype(dtype).unwrap();
                let v = bhsd_values(h, full, d, 1.1).as_dtype(dtype).unwrap();
                let q = if cached {
                    slice_axis(&q, 2, 0, txt_seq + target_seq).unwrap()
                } else {
                    q
                };
                for plan in [
                    AttentionPlan::UNBOUNDED,
                    AttentionPlan::budgeted(
                        mlx_gen::attention::AttentionBudget::from_score_elements(11, false),
                    ),
                ] {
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
                    assert_eq!(retired.shape(), shared.shape());
                    assert_eq!(retired.dtype(), shared.dtype());
                    assert!(
                        mlx_rs::ops::array_eq(&retired, &shared, false)
                            .unwrap()
                            .item::<bool>(),
                        "txt {txt_seq} target {target_seq} refs {ref_seq} cached {cached} {dtype:?}"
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
        q: &Array,
        k: &Array,
        v: &Array,
        head_dim: i32,
        plan: AttentionPlan<'_>,
        text_rows: i32,
        target_rows: i32,
    ) -> Result<Array> {
        let scale = (head_dim as f32).powf(-0.5);
        let policy = || {
            AttnPolicy::dense()
                .with_plan(plan)
                .with_chunk_axis(AttentionChunkAxis::QueryRows)
                .with_scale(AttnScale::Explicit(scale))
        };
        let out = {
            let q_seq = q.shape()[2];
            let end = (text_rows + target_rows).min(q_seq);
            let q_text = slice_axis(q, 2, 0, text_rows)?;
            // `[attended text ; V of every later row]`, of which the target rows are kept.
            let prefix = slice_axis(
                &AttentionOp::attend(
                    AttnInputs::new(&q_text, k, v),
                    policy().with_perturbation(AttnPerturbation::PagPrefix {
                        prefix_len: text_rows.max(0) as usize,
                    }),
                )?,
                2,
                0,
                end,
            )?;
            if q_seq > end {
                let q_ref = slice_axis(q, 2, end, q_seq - end)?;
                let refs = sdpa_budgeted_bhsd(&q_ref, k, v, scale, None, plan)?;
                concatenate_axis(&[&prefix, &refs], 2)?
            } else {
                prefix
            }
        };
        let b = q.shape()[0];
        Ok(out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, -1, q.shape()[1] * head_dim])?)
    }

    /// The single shared [`PagSpan`] call is bit-identical to the retired two-call composition:
    /// the packed edit, the cached KV edit (`[txt, target]` queries over `[txt, target,
    /// cached_ref]` K/V), t2i, no text rows, and a target span past the queries, in F32 and BF16,
    /// unbounded and query-chunked. MLX twin of the Candle proof of the same name.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        let (h, d) = (2i32, 128i32);
        for (txt_seq, target_seq, ref_seq, cached, declared_target) in [
            (3i32, 2i32, 3i32, false, 2i32),
            (3, 2, 3, true, 2),
            (4, 5, 0, false, 5),
            (0, 3, 2, false, 3),
            (4, 5, 0, false, 9),
        ] {
            let full = txt_seq + target_seq + ref_seq;
            for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                let q = bhsd_values(h, full, d, 0.2).as_dtype(dtype).unwrap();
                let k = bhsd_values(h, full, d, -0.4).as_dtype(dtype).unwrap();
                let v = bhsd_values(h, full, d, 1.1).as_dtype(dtype).unwrap();
                let q = if cached {
                    slice_axis(&q, 2, 0, txt_seq + target_seq).unwrap()
                } else {
                    q
                };
                for plan in [
                    AttentionPlan::UNBOUNDED,
                    AttentionPlan::budgeted(
                        mlx_gen::attention::AttentionBudget::from_score_elements(11, false),
                    ),
                ] {
                    let retired = retired_pag_prefix_composition(
                        &q,
                        &k,
                        &v,
                        d,
                        plan,
                        txt_seq,
                        declared_target,
                    )
                    .unwrap();
                    let shared = joint_attention(
                        &q,
                        &k,
                        &v,
                        d,
                        plan,
                        JointGuidance::Pag {
                            text_rows: txt_seq,
                            target_rows: declared_target,
                        },
                    )
                    .unwrap();
                    let case = format!(
                        "txt {txt_seq} target {target_seq} refs {ref_seq} cached {cached} {dtype:?}"
                    );
                    assert_eq!(retired.shape(), shared.shape(), "{case}");
                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                    assert!(
                        mlx_rs::ops::array_eq(&retired, &shared, false)
                            .unwrap()
                            .item::<bool>(),
                        "{case}"
                    );
                }
            }
        }

        crate::model_inference_device::record_model_inference_device();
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
        let layout = rows.nag_layout(4, 0).unwrap();
        assert_eq!(layout.target_rows(), 4);
        // Both branches see the 3 reference rows as keys; reference queries attend in the positive
        // branch only.
        assert_eq!(layout.branch_shapes(), [(10, 10), (6, 9)]);
        let text = Array::from_slice(&[0f32, 1., 2., 3., 4.], &[1, 5, 1]);
        let image = Array::from_slice(&(10..17).map(|i| i as f32).collect::<Vec<_>>(), &[1, 7, 1]);
        let joint = rows.pack(&text, &image, 1).unwrap();
        assert_eq!(
            joint.as_slice::<f32>(),
            &[0., 1., 2., 10., 11., 12., 13., 14., 15., 16., 3., 4.]
        );
        let (text_back, image_back) = rows.unpack(&joint, 1).unwrap();
        assert_eq!(max_diff(&text_back, &text), 0.0);
        assert_eq!(max_diff(&image_back, &image), 0.0);
        let plain = JointRows::plain(5, 7);
        let stock = concatenate_axis(&[&text, &image], 1).unwrap();
        assert_eq!(
            max_diff(&plain.pack(&text, &image, 1).unwrap(), &stock),
            0.0
        );
    }

    #[test]
    fn cached_reference_keys_keep_the_uncached_branch_domains() {
        use mlx_gen::gen_core::nag::NagBranch;
        // Uncached edit: `[positive 3 | target 4 | ref 3 | negative 2]` as queries and keys.
        let uncached = JointRows {
            positive: 3,
            image: 7,
            negative: 2,
        }
        .nag_layout(4, 0)
        .unwrap();
        // Cached step: the queries drop the references, the keys get them spliced back in front of
        // the negative caption.
        let rows = JointRows {
            positive: 3,
            image: 4,
            negative: 2,
        };
        let cached = rows.nag_layout(4, 3).unwrap();
        assert_eq!((cached.query_rows(), cached.key_rows()), (9, 12));
        assert_eq!(cached.target_rows(), 4);
        for branch in [NagBranch::Positive, NagBranch::Negative] {
            assert_eq!(cached.key_ranges(branch), uncached.key_ranges(branch));
        }
        assert_eq!(cached.query_ranges(NagBranch::Positive), vec![0..7]);
        assert_eq!(cached.query_ranges(NagBranch::Negative), vec![3..9]);
        // The guided target rows read the same domains in both: identical guided outputs.
        assert_eq!(cached.branch_shapes(), [(7, 10), (6, 9)]);
        // No splice is the joint layout.
        assert_eq!(
            rows.nag_layout(4, 0).unwrap(),
            NagLayout::joint([
                NagSpan::positive(3),
                NagSpan::target(4),
                NagSpan::negative(2)
            ])
            .unwrap()
        );
    }

    #[test]
    fn nag_attention_guides_only_target_rows_and_references_reach_both_branches() {
        let rows = JointRows {
            positive: 3,
            image: 6,
            negative: 2,
        };
        let target = 4;
        let (h, d) = (2i32, 8i32);
        let s = rows.positive + rows.image + rows.negative;
        let q = bhsd_values(h, s, d, 0.3);
        let k = bhsd_values(h, s, d, -0.9);
        let v = bhsd_values(h, s, d, 1.7);
        let plan = AttentionPlan::UNBOUNDED;
        let layout = rows.nag_layout(target, 0).unwrap();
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
        assert_eq!(guided.shape(), &[1, s, h * d]);
        let branch = |start: i32, len: i32| {
            let narrow = |t: &Array| slice_axis(t, 2, start, len).unwrap();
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
        let rows_of = |t: &Array, start: i32, len: i32| slice_axis(t, 1, start, len).unwrap();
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
        assert!(
            max_diff(
                &rows_of(&guided, rows.positive + rows.image, rows.negative),
                &rows_of(&negative, rows.image, rows.negative)
            ) < 1e-5
        );
        assert!(
            max_diff(
                &rows_of(&guided, rows.positive, target),
                &rows_of(&positive, rows.positive, target)
            ) > 1e-4
        );
    }

    #[test]
    fn block_stack_layout_declares_flux2_mmdit_groups() {
        let layout = Flux2Transformer::block_stack_layout_for(8, 48, true);
        layout.validate().expect("valid FLUX.2 MMDiT layout");
        assert_eq!(layout.architecture_id, "flux2");
        assert_eq!(layout.total_blocks(), 56);
        assert_eq!(layout.groups[0].group_id, "double_blocks");
        assert_eq!(layout.groups[0].count, 8);
        assert_eq!(layout.groups[1].group_id, "single_blocks");
        assert_eq!(layout.groups[1].count, 48);
        assert!(layout.is_streamable());
        assert_eq!(layout.locate(8).unwrap().group_id, "single_blocks");

        // Single-group fallback when either sibling group has count 0.
        let double_only = Flux2Transformer::block_stack_layout_for(4, 0, false);
        double_only.validate().expect("double-only fallback valid");
        assert_eq!(double_only.groups.len(), 1);
        assert_eq!(double_only.group_index("double_blocks"), Some(0));
        assert_eq!(double_only.group_index("single_blocks"), None);

        let single_only = Flux2Transformer::block_stack_layout_for(0, 6, false);
        single_only.validate().expect("single-only fallback valid");
        assert_eq!(single_only.groups.len(), 1);
        assert_eq!(single_only.group_index("double_blocks"), None);
        assert_eq!(single_only.group_index("single_blocks"), Some(0));
    }

    fn tiny_dev_config() -> Flux2Config {
        Flux2Config {
            num_double_layers: 2,
            num_single_layers: 2,
            num_heads: 2,
            head_dim: 32,
            in_channels: 64,
            out_channels: 64,
            joint_attention_dim: 64,
            mlp_ratio: 2.0,
            timestep_channels: 64,
            axes_dim: [8, 8, 8, 8],
            rope_theta: 2000.0,
            te_hidden_size: 64,
            te_intermediate_size: 128,
            te_out_layers: [1, 2, 3],
            max_sequence_length: 32,
            num_latent_channels: 16,
            vae_scale_factor: 8,
        }
    }

    fn det_tensor(shape: &[i32], seed: u32, scale: f32) -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(1_597_334_677));
                let unit = ((x >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect();
        Array::from_slice(&data, shape)
    }

    fn det_ones(shape: &[i32]) -> Array {
        mlx_rs::ops::ones::<f32>(shape).unwrap()
    }

    fn push_double_block_weights(
        tensors: &mut Vec<(String, Array)>,
        prefix: &str,
        inner: i32,
        head_dim: i32,
        mlp_in: i32,
        seed_base: u32,
    ) {
        let s = 0.04_f32;
        for (idx, name) in [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
        ]
        .iter()
        .enumerate()
        {
            tensors.push((
                format!("{prefix}.{name}.weight"),
                det_tensor(&[inner, inner], seed_base + idx as u32, s),
            ));
        }
        for name in [
            "attn.norm_q",
            "attn.norm_k",
            "attn.norm_added_q",
            "attn.norm_added_k",
        ] {
            tensors.push((format!("{prefix}.{name}.weight"), det_ones(&[head_dim])));
        }
        tensors.push((
            format!("{prefix}.ff.linear_in.weight"),
            det_tensor(&[mlp_in * 2, inner], seed_base + 20, s),
        ));
        tensors.push((
            format!("{prefix}.ff.linear_out.weight"),
            det_tensor(&[inner, mlp_in], seed_base + 21, s),
        ));
        tensors.push((
            format!("{prefix}.ff_context.linear_in.weight"),
            det_tensor(&[mlp_in * 2, inner], seed_base + 22, s),
        ));
        tensors.push((
            format!("{prefix}.ff_context.linear_out.weight"),
            det_tensor(&[inner, mlp_in], seed_base + 23, s),
        ));
    }

    fn write_tiny_dev_snapshot(root: &std::path::Path, cfg: &Flux2Config) {
        let inner = cfg.inner_dim() as i32;
        let head_dim = cfg.head_dim as i32;
        let mlp_in = (inner as f32 * cfg.mlp_ratio) as i32;
        let t_ch = cfg.timestep_channels as i32;
        let in_ch = cfg.in_channels as i32;
        let out_ch = cfg.out_channels as i32;
        let joint = cfg.joint_attention_dim as i32;
        let s = 0.04_f32;

        let mut tensors: Vec<(String, Array)> = vec![
            (
                "time_guidance_embed.linear_1.weight".into(),
                det_tensor(&[inner, t_ch], 1, s),
            ),
            (
                "time_guidance_embed.linear_2.weight".into(),
                det_tensor(&[inner, inner], 2, s),
            ),
            (
                "time_guidance_embed.guidance_embedder.linear_1.weight".into(),
                det_tensor(&[inner, t_ch], 3, s),
            ),
            (
                "time_guidance_embed.guidance_embedder.linear_2.weight".into(),
                det_tensor(&[inner, inner], 4, s),
            ),
            (
                "double_stream_modulation_img.linear.weight".into(),
                det_tensor(&[6 * inner, inner], 5, s),
            ),
            (
                "double_stream_modulation_txt.linear.weight".into(),
                det_tensor(&[6 * inner, inner], 6, s),
            ),
            (
                "single_stream_modulation.linear.weight".into(),
                det_tensor(&[3 * inner, inner], 7, s),
            ),
            (
                "x_embedder.weight".into(),
                det_tensor(&[inner, in_ch], 8, s),
            ),
            (
                "context_embedder.weight".into(),
                det_tensor(&[inner, joint], 9, s),
            ),
            (
                "norm_out.linear.weight".into(),
                det_tensor(&[2 * inner, inner], 10, s),
            ),
            (
                "proj_out.weight".into(),
                det_tensor(&[out_ch, inner], 11, s),
            ),
        ];

        for i in 0..cfg.num_double_layers {
            push_double_block_weights(
                &mut tensors,
                &format!("transformer_blocks.{i}"),
                inner,
                head_dim,
                mlp_in,
                100 + (i as u32) * 32,
            );
        }
        for i in 0..cfg.num_single_layers {
            let p = format!("single_transformer_blocks.{i}");
            let base = 500 + (i as u32) * 16;
            tensors.push((
                format!("{p}.attn.to_qkv_mlp_proj.weight"),
                det_tensor(&[3 * inner + 2 * mlp_in, inner], base, s),
            ));
            tensors.push((
                format!("{p}.attn.to_out.weight"),
                det_tensor(&[inner, inner + mlp_in], base + 1, s),
            ));
            tensors.push((format!("{p}.attn.norm_q.weight"), det_ones(&[head_dim])));
            tensors.push((format!("{p}.attn.norm_k.weight"), det_ones(&[head_dim])));
        }

        let dir = root.join("transformer");
        std::fs::create_dir_all(&dir).unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, dir.join("model.safetensors")).unwrap();
    }

    fn write_tiny_control_weights(path: &std::path::Path, cfg: &Flux2Config, control_in_ch: i32) {
        let inner = cfg.inner_dim() as i32;
        let head_dim = cfg.head_dim as i32;
        let mlp_in = (inner as f32 * cfg.mlp_ratio) as i32;
        let s = 0.04_f32;
        let places = cfg.control_layer_places();
        let mut tensors: Vec<(String, Array)> = vec![
            (
                "control_img_in.weight".into(),
                det_tensor(&[inner, control_in_ch], 900, s),
            ),
            ("control_img_in.bias".into(), det_tensor(&[inner], 901, s)),
        ];
        for (i, _) in places.iter().enumerate() {
            let p = format!("control_transformer_blocks.{i}");
            push_double_block_weights(
                &mut tensors,
                &p,
                inner,
                head_dim,
                mlp_in,
                1000 + (i as u32) * 32,
            );
            if i == 0 {
                tensors.push((
                    format!("{p}.before_proj.weight"),
                    det_tensor(&[inner, inner], 1200, s),
                ));
                tensors.push((
                    format!("{p}.before_proj.bias"),
                    det_tensor(&[inner], 1201, s),
                ));
            }
            tensors.push((
                format!("{p}.after_proj.weight"),
                det_tensor(&[inner, inner], 1210 + (i as u32) * 2, s),
            ));
            tensors.push((
                format!("{p}.after_proj.bias"),
                det_tensor(&[inner], 1211 + (i as u32) * 2, s),
            ));
        }
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, path).unwrap();
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        a.subtract(b)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
    }

    fn make_ids(seq: i32, t_val: i32) -> Array {
        let mut data = Vec::with_capacity((seq * 4) as usize);
        for i in 0..seq {
            data.extend_from_slice(&[t_val, i / 4, i % 4, 0]);
        }
        Array::from_slice(&data, &[seq, 4])
    }

    #[test]
    fn streamed_blocks_read_their_weights_before_dropping_the_window_view() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_dev_config();
        write_tiny_dev_snapshot(tmp.path(), &cfg);
        let stream = crate::residency::Flux2BlockStream::from_snapshot_dir(
            tmp.path().join("transformer"),
            cfg,
            None,
        );
        let mut view = stream.open().unwrap();
        let double_key = "transformer_blocks.0.attn.to_q.weight";
        let single_key = "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight";
        let unopened_key = "transformer_blocks.1.attn.to_q.weight";
        // `peek` observes the lazy handle without marking it as consumed by the block.
        let double_weight = view.peek(double_key).unwrap().clone();
        let single_weight = view.peek(single_key).unwrap().clone();
        let unopened_weight = view.peek(unopened_key).unwrap().clone();
        let is_available = |array: &Array| {
            let mut available = false;
            let status =
                unsafe { mlx_sys::_mlx_array_is_available(&mut available, array.as_ptr()) };
            assert_eq!(status, 0);
            available
        };
        assert!(!is_available(&double_weight));
        assert!(!is_available(&single_weight));
        assert!(!is_available(&unopened_weight));

        let cancel = mlx_gen::CancelFlag::default();
        let _double = stream.materialize_double(&mut view, 0, &cancel).unwrap();
        assert!(is_available(&double_weight));
        assert!(view.peek(double_key).is_none());
        assert!(!is_available(&single_weight));
        assert!(!is_available(&unopened_weight));

        let _single = stream.materialize_single(&mut view, 0, &cancel).unwrap();
        assert!(is_available(&single_weight));
        assert!(view.peek(single_key).is_none());
        assert!(!is_available(&unopened_weight));
        assert!(view.peek(unopened_key).is_some());
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn flux2_dev_t2i_and_edit_optimized_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_dev_config();
        write_tiny_dev_snapshot(tmp.path(), &cfg);

        let mut resident = crate::loader::load_transformer_with(tmp.path(), &cfg, false).unwrap();
        let mut streamed = crate::loader::load_transformer_with(tmp.path(), &cfg, true)
            .unwrap()
            .with_snapshot_block_stream(tmp.path().join("transformer"), cfg, None);
        streamed.finalize_block_stream().unwrap();
        assert!(!resident.has_block_stream());
        assert!(streamed.has_block_stream());
        assert!(!streamed.is_quantized());

        let cancel = mlx_gen::CancelFlag::default();
        let chunked = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(32, true),
        )
        .with_cancel(&cancel);

        // 1) T2I (embedded guidance = Some(4.0))
        let txt_seq = 6;
        let img_seq = 8;
        let hidden_t2i = det_tensor(&[1, img_seq, cfg.in_channels as i32], 41, 0.25);
        let txt_t2i = det_tensor(&[1, txt_seq, cfg.joint_attention_dim as i32], 42, 0.25);
        let img_ids_t2i = make_ids(img_seq, 0);
        let txt_ids_t2i = make_ids(txt_seq, 0);
        let inputs_t2i = Flux2ForwardInputs {
            hidden_states: &hidden_t2i,
            encoder_hidden_states: &txt_t2i,
            img_ids: &img_ids_t2i,
            txt_ids: &txt_ids_t2i,
            timestep: 500.0,
            guidance: Some(4.0),
        };
        let res_t2i = resident
            .forward_with_mem(
                &inputs_t2i,
                None,
                &MemoryConfig::OFF,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        let opt_t2i = streamed
            .forward_with_mem(
                &inputs_t2i,
                None,
                &MemoryConfig::OFF,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();
        // Calling with `block_window = None` on a streamed transformer must default to streaming
        // (never fail or materialize resident blocks) and match `Some((1, &cancel))`.
        let opt_t2i_default_win = streamed
            .forward_with_mem(&inputs_t2i, None, &MemoryConfig::OFF, chunked, None)
            .unwrap();
        let t2i_diff = max_abs_diff(&res_t2i, &opt_t2i);
        assert!(
            t2i_diff < 1e-4,
            "flux2_dev T2I resident vs optimized diverged: max|delta|={t2i_diff:.3e}"
        );
        assert_eq!(
            max_abs_diff(&opt_t2i, &opt_t2i_default_win),
            0.0,
            "streamed block_window=None must match explicit window=1"
        );

        // 2) Edit (concatenated target + reference tokens with non-zero reference t-axis)
        let edit_img_seq = 12;
        let hidden_edit = det_tensor(&[1, edit_img_seq, cfg.in_channels as i32], 51, 0.25);
        let target_ids = make_ids(8, 0);
        let ref_ids = make_ids(4, 10);
        let img_ids_edit = concatenate_axis(&[&target_ids, &ref_ids], 0).unwrap();
        let inputs_edit = Flux2ForwardInputs {
            hidden_states: &hidden_edit,
            encoder_hidden_states: &txt_t2i,
            img_ids: &img_ids_edit,
            txt_ids: &txt_ids_t2i,
            timestep: 350.0,
            guidance: Some(4.0),
        };
        let res_edit = resident
            .forward_with_mem(
                &inputs_edit,
                None,
                &MemoryConfig::OFF,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        let opt_edit = streamed
            .forward_with_mem(
                &inputs_edit,
                None,
                &MemoryConfig::OFF,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();
        let edit_diff = max_abs_diff(&res_edit, &opt_edit);
        assert!(
            edit_diff < 1e-4,
            "flux2_dev_edit resident vs optimized diverged: max|delta|={edit_diff:.3e}"
        );

        // 3) Quantized streamed parity & `is_quantized()` check (runtime Q8 over group_size=64)
        resident.quantize(8).unwrap();
        streamed.quantize(8).unwrap();
        assert!(resident.is_quantized());
        assert!(
            streamed.is_quantized(),
            "streamed Flux2Transformer must report is_quantized() after quantize(8)"
        );
        let res_q8 = resident
            .forward_with_mem(
                &inputs_t2i,
                None,
                &MemoryConfig::OFF,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        let opt_q8 = streamed
            .forward_with_mem(
                &inputs_t2i,
                None,
                &MemoryConfig::OFF,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();
        let q8_diff = max_abs_diff(&res_q8, &opt_q8);
        assert!(
            q8_diff < 1e-3,
            "flux2_dev Q8 resident vs optimized diverged: max|delta|={q8_diff:.3e}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::flux2_dev_t2i_and_edit_optimized_parity"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn flux2_dev_control_optimized_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_dev_config();
        let control_in_ch = 20;
        write_tiny_dev_snapshot(tmp.path(), &cfg);
        let ctrl_path = tmp.path().join("control.safetensors");
        write_tiny_control_weights(&ctrl_path, &cfg, control_in_ch);

        let base_res = crate::loader::load_transformer_with(tmp.path(), &cfg, false).unwrap();
        let mut base_str = crate::loader::load_transformer_with(tmp.path(), &cfg, true).unwrap();
        base_str.arm_snapshot_block_stream(tmp.path().join("transformer"), cfg, None);
        base_str.finalize_block_stream().unwrap();
        let ctrl_w_res = Weights::from_file(&ctrl_path).unwrap();
        let ctrl_w_str = Weights::from_file(&ctrl_path).unwrap();
        let branch_res = Flux2ControlBranch::from_weights(&ctrl_w_res, "", &cfg).unwrap();
        let branch_str = Flux2ControlBranch::from_weights(&ctrl_w_str, "", &cfg).unwrap();

        let mut resident = Flux2ControlTransformer::new(base_res, branch_res);
        let mut streamed = Flux2ControlTransformer::new(base_str, branch_str);
        assert!(!resident.has_block_stream());
        assert!(streamed.has_block_stream());
        assert!(!streamed.is_quantized());

        let cancel = mlx_gen::CancelFlag::default();
        let chunked = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(32, true),
        )
        .with_cancel(&cancel);

        let txt_seq = 6;
        let img_seq = 8;
        let hidden = det_tensor(&[1, img_seq, cfg.in_channels as i32], 61, 0.25);
        let txt = det_tensor(&[1, txt_seq, cfg.joint_attention_dim as i32], 62, 0.25);
        let control_ctx = det_tensor(&[1, img_seq, control_in_ch], 63, 0.25);
        let img_ids = make_ids(img_seq, 0);
        let txt_ids = make_ids(txt_seq, 0);

        let run_ctrl = |model: &Flux2ControlTransformer,
                        scale: f32,
                        attn: AttentionPlan<'_>,
                        win: Option<(usize, &mlx_gen::CancelFlag)>| {
            model
                .forward_with_mem_pag_options(
                    &hidden,
                    &txt,
                    &img_ids,
                    &txt_ids,
                    500.0,
                    Some(4.0),
                    &control_ctx,
                    scale,
                    &MemoryConfig::OFF,
                    attn,
                    win,
                    None,
                    None,
                )
                .unwrap()
        };

        let res_out = run_ctrl(&resident, 0.85, AttentionPlan::UNBOUNDED, None);
        let opt_out = run_ctrl(&streamed, 0.85, chunked, Some((1, &cancel)));
        let opt_default_win = run_ctrl(&streamed, 0.85, chunked, None);
        let zero_ctrl = run_ctrl(&streamed, 0.0, chunked, Some((1, &cancel)));

        let ctrl_diff = max_abs_diff(&res_out, &opt_out);
        assert!(
            ctrl_diff < 1e-4,
            "flux2_dev_control resident vs optimized diverged: max|delta|={ctrl_diff:.3e}"
        );
        assert_eq!(
            max_abs_diff(&opt_out, &opt_default_win),
            0.0,
            "streamed control block_window=None must match explicit window=1"
        );
        assert!(
            max_abs_diff(&opt_out, &zero_ctrl) > 1e-4,
            "control hints must be injected during streamed double blocks"
        );

        // Quantized control parity & `is_quantized()`
        resident.quantize(8).unwrap();
        streamed.quantize(8).unwrap();
        assert!(resident.is_quantized());
        assert!(
            streamed.is_quantized(),
            "streamed Flux2ControlTransformer must report is_quantized() after quantize(8)"
        );
        let res_q8 = run_ctrl(&resident, 0.85, AttentionPlan::UNBOUNDED, None);
        let opt_q8 = run_ctrl(&streamed, 0.85, chunked, Some((1, &cancel)));
        let q8_diff = max_abs_diff(&res_q8, &opt_q8);
        assert!(
            q8_diff < 1e-3,
            "flux2_dev_control Q8 resident vs optimized diverged: max|delta|={q8_diff:.3e}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::flux2_dev_control_optimized_parity"
        );
    }
}
