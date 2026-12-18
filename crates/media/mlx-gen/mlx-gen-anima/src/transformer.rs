//! Cosmos-Predict2 DiT — the Anima image transformer, transcribed from diffusers
//! `transformer_cosmos.py::CosmosTransformer3DModel` (+ the `Cosmos-2.0-Diffusion-2B-Text2Image`
//! config). Weight keys are the **original Cosmos** names (`{prefix}.blocks.N.*`,
//! `{prefix}.x_embedder.proj.1`, `{prefix}.t_embedder.1.*`, `{prefix}.final_layer.*`) — the single-file
//! bf16 checkpoint loads unchanged, no diffusers rename applied. `prefix` is detected per file (`net`
//! for the base cut, `model.diffusion_model` for turbo/aesthetic; see [`crate::loader`]).
//!
//! Ported pieces: `CosmosPatchEmbed`, `CosmosTimestepEmbedding`/`CosmosEmbedding`,
//! `CosmosAdaLayerNorm(Zero)`, `CosmosAttention` (q/k RMSNorm + half-split RoPE on self-attn),
//! `CosmosTransformerBlock`, final layer. **Skipped** (config-off for Anima): learnable pos-embed
//! (`extra_pos_embed_type=null`), cross-attn projection, ControlNet hooks, img-context.

#[cfg(feature = "training")]
use mlx_rs::error::{Exception, Result as MlxResult};
#[cfg(test)]
use mlx_rs::ops::multiply;
use mlx_rs::ops::{add, concatenate_axis, split, zeros_dtype};
#[cfg(feature = "training")]
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

#[cfg(feature = "training")]
use mlx_gen::adapters::Adapter;
use mlx_gen::adapters::{AdaptableHost, AdaptableLinear, LinearFacts};
use mlx_gen::attention::{AttentionOp, AttnMask};
use mlx_gen::mlp::{ActivationKind, FeedForward as SharedFeedForward};
use mlx_gen::nn::{modulate, silu, timestep_sincos};
use mlx_gen::norm::{layer_norm_no_affine, rms_norm};
use mlx_gen::patchify::{patchify_3d, PatchOrder};
use mlx_gen::qkv::{
    self, AttnPrepSpec, FusedQkvProjection, QkNormSpec, QkvPart, QkvSource, RopeSpec, RopeStyle,
    RopeTables,
};
#[cfg(feature = "training")]
use mlx_gen::train::lora::LoraParams;
use mlx_gen::weights::{join, Weights};
use mlx_gen::Result;

use crate::config::DitConfig;
use crate::rope::CosmosRopeCache;

/// q/k RMSNorm eps in diffusers `Attention` (`qk_norm="rms_norm"`, default `eps=1e-5`).
const ATTN_QK_NORM_EPS: f32 = 1e-5;
/// LayerNorm / time-embed-norm eps (`elementwise_affine=false, eps=1e-6`).
const NORM_EPS: f32 = 1e-6;
/// Sinusoidal timestep-embedding `max_period` (`Timesteps` default).
const TIME_MAX_PERIOD: f64 = 10000.0;

/// iOS execution-quantum labels (see [`mlx_gen::ios_quantum`]). A capture reads these off a typed
/// refusal, so they are stable identifiers rather than prose.
pub(crate) const DIT_EMBED_QUANTUM: &str = "Anima DiT patch/time embed";
pub(crate) const DIT_BLOCK_QUANTUM: &str = "Anima DiT block";
pub(crate) const DIT_OUTPUT_QUANTUM: &str = "Anima DiT output projection";

/// Counted live buffers of one DiT block quantum; see `Block::quantum_geometry` for each count.
pub(crate) const BLOCK_ATTN_HIDDEN_LIVE: u64 = 21;
pub(crate) const BLOCK_SELF_ATTN_LIVE: u64 = 18;
pub(crate) const BLOCK_CONTEXT_LIVE: u64 = 3;
pub(crate) const BLOCK_MLP_HIDDEN_LIVE: u64 = 6;
pub(crate) const BLOCK_FF_LIVE: u64 = 2;

// The backend, dtype width and SDPA score treatment every Anima attention (DiT, conditioner, Qwen3
// tower) is priced with are shared kernel accounting (`mlx_gen::ios_quantum`, sc-26433), re-exported
// so this crate's call sites keep their paths.
pub(crate) use mlx_gen::ios_quantum::{dtype_bytes, sdpa_scores, Backend};

/// The activation width a DiT block quantum runs at: the f32 RoPE tables promote the rotated q/k,
/// and from there the attention output, the residual stream and the MLP, to f32 whatever the
/// incoming hidden state's width (the first block takes the bf16 patch embedding and returns f32).
pub(crate) fn block_element_bytes(hidden: &Array, rope_table: &Array) -> u64 {
    hidden.item_size().max(rope_table.item_size()) as u64
}

/// Logical weight (and dense bias) elements of a DENSE projection; `0` for a packed one.
pub(crate) fn dense_weight_elements(facts: &LinearFacts) -> u64 {
    if facts.is_quantized {
        return 0;
    }
    let product = |shape: &[i32]| {
        shape
            .iter()
            .fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64))
    };
    product(&facts.base_shape).saturating_add(facts.bias_shape.as_deref().map_or(0, product))
}

/// Dense linear (no bias) — adapter-ready (`AdaptableLinear`); auto-detects a packed Q4/Q8 base.
fn lin(w: &Weights, name: &str) -> Result<AdaptableLinear> {
    mlx_gen::quant::lin(w, name, false, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

/// `x[:, :end]` along axis 1.
fn head_cols(x: &Array, end: i32) -> Result<Array> {
    mlx_gen::attention::slice_axis(x, 1, 0, end)
}

/// `CosmosEmbedding`: sinusoidal time_proj → `CosmosTimestepEmbedding` (`temb`, 3·hidden) +
/// `RMSNorm` (`embedded_timestep`, hidden).
struct TimeEmbed {
    linear_1: AdaptableLinear,
    linear_2: AdaptableLinear,
    norm: Array,
    hidden: usize,
}

impl TimeEmbed {
    fn from_weights(w: &Weights, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            linear_1: lin(w, &join(prefix, "t_embedder.1.linear_1"))?,
            linear_2: lin(w, &join(prefix, "t_embedder.1.linear_2"))?,
            norm: w.require(&join(prefix, "t_embedding_norm.weight"))?.clone(),
            hidden: cfg.hidden_size(),
        })
    }

    /// `sigma`: `[B]`. Returns `(temb [B, 3·hidden], embedded [B, hidden])` in `dtype`.
    fn forward(&self, sigma: &Array, dtype: Dtype) -> Result<(Array, Array)> {
        let proj = timestep_sincos(sigma, self.hidden, TIME_MAX_PERIOD, 0.0)?.as_dtype(dtype)?;
        let temb = self
            .linear_2
            .forward(&silu(&self.linear_1.forward(&proj)?)?)?;
        let embedded = rms_norm(&proj, &self.norm, NORM_EPS)?;
        Ok((temb, embedded))
    }
}

/// `CosmosAdaLayerNormZero` (norm1/2/3): LayerNorm(no affine) then `(1+scale)·norm + shift`, plus a
/// `gate`. `linear_2` emits `3·hidden` (shift|scale|gate), added to `temb`.
#[derive(Clone)]
struct AdaLayerNormZero {
    linear_1: AdaptableLinear,
    linear_2: AdaptableLinear,
}

impl AdaLayerNormZero {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        // e.g. prefix = "net.blocks.0.adaln_modulation_self_attn"
        Ok(Self {
            linear_1: lin(w, &join(prefix, "1"))?,
            linear_2: lin(w, &join(prefix, "2"))?,
        })
    }

    /// Returns `(modulated_norm [B,S,H], gate [B,1,H])`.
    fn forward(&self, hidden: &Array, embedded: &Array, temb: &Array) -> Result<(Array, Array)> {
        let e = self
            .linear_2
            .forward(&self.linear_1.forward(&silu(embedded)?)?)?;
        let e = add(&e, temb)?; // [B, 3H]
        let parts = split(&e, 3, 1)?; // shift, scale, gate
        let shift = parts[0].expand_dims(1)?;
        let scale = parts[1].expand_dims(1)?;
        let gate = parts[2].expand_dims(1)?;
        let normed = layer_norm_no_affine(hidden, NORM_EPS)?;
        Ok((modulate(&normed, &scale, &shift, true)?, gate))
    }
}

/// `CosmosAdaLayerNorm` (final `norm_out`): LayerNorm(no affine) then `(1+scale)·norm + shift`.
/// `linear_2` emits `2·hidden` (shift|scale), added to `temb[..., :2·hidden]`.
#[derive(Clone)]
struct AdaLayerNorm {
    linear_1: AdaptableLinear,
    linear_2: AdaptableLinear,
    hidden: i32,
}

impl AdaLayerNorm {
    fn from_weights(w: &Weights, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            linear_1: lin(w, &join(prefix, "1"))?,
            linear_2: lin(w, &join(prefix, "2"))?,
            hidden: cfg.hidden_size() as i32,
        })
    }

    fn forward(&self, hidden: &Array, embedded: &Array, temb: &Array) -> Result<Array> {
        let e = self
            .linear_2
            .forward(&self.linear_1.forward(&silu(embedded)?)?)?;
        let e = add(&e, &head_cols(temb, 2 * self.hidden)?)?; // + temb[:, :2H]
        let parts = split(&e, 2, 1)?; // shift, scale
        let shift = parts[0].expand_dims(1)?;
        let scale = parts[1].expand_dims(1)?;
        let normed = layer_norm_no_affine(hidden, NORM_EPS)?;
        modulate(&normed, &scale, &shift, true)
    }
}

/// **How one attention's q/k/v are represented** — the structural self-vs-cross split SC-18319 P4
/// needs, chosen once at construction.
///
/// [`FusedQkvProjection`] computes all three projections from **one** activation. That is exactly
/// right for a self-attention and catastrophic for a cross-attention, where `q` reads the query
/// stream and `k`/`v` read the encoder stream: packing a cross triple would compute the keys and
/// values from the query stream, producing a running model with garbage cross-attention and no
/// error anywhere.
///
/// The pack predicate cannot catch that. `try_pack` compares `in_features`, never provenance, and
/// the conditioner's `cross_attn` has `source_dim == model_dim == 1024`, so all three widths match,
/// every part shares `bits`/`group_size`, and 1024 = 64 · 16 is group-aligned on both axes. (The
/// DiT's `cross_attn` happens to be saved by `InputWidthMismatch` — q reads 2048, k/v read 1024 —
/// but that is an accident of Anima's geometry, not a guard.) So the refusal is encoded here, in
/// the type: a cross-attention has no fused representation to reach for.
#[derive(Clone)]
pub(crate) enum Qkv {
    /// Self-attention — all three read one activation, so they are packed.
    SelfFused(FusedQkvProjection),
    /// Cross-attention — `q` reads the query stream, `k`/`v` the encoder stream. Never packed.
    ///
    /// Boxed: three [`AdaptableLinear`]s inline make this variant 360 bytes against the packed
    /// arm's 152, and the enum is stored once per attention block (a `Qkv` is a construction-time
    /// fact, never a per-call one), so the extra indirection costs one allocation at load and keeps
    /// every `Qkv` move small.
    Cross(Box<CrossQkv>),
}

/// The three independent projections of a cross-attention (the payload of [`Qkv::Cross`]).
#[derive(Clone)]
pub(crate) struct CrossQkv {
    pub(crate) q: AdaptableLinear,
    pub(crate) k: AdaptableLinear,
    pub(crate) v: AdaptableLinear,
}

/// The projected q/k/v, owned so [`Projected::source`] can hand out a borrowing
/// [`QkvSource`].
pub(crate) enum Projected {
    Packed(Array),
    Separate(Array, Array, Array),
}

impl Projected {
    pub(crate) fn source(&self) -> QkvSource<'_> {
        match self {
            Projected::Packed(p) => QkvSource::Packed(p),
            Projected::Separate(q, k, v) => QkvSource::Separate { q, k, v },
        }
    }
}

impl Qkv {
    pub(crate) fn self_attn(q: AdaptableLinear, k: AdaptableLinear, v: AdaptableLinear) -> Self {
        Qkv::SelfFused(FusedQkvProjection::new(q, k, v))
    }

    pub(crate) fn cross_attn(q: AdaptableLinear, k: AdaptableLinear, v: AdaptableLinear) -> Self {
        Qkv::Cross(Box::new(CrossQkv { q, k, v }))
    }

    /// `true` for a self-attention, i.e. the representation that assumes ONE input stream. The
    /// forwards assert this against the presence of an `encoder` argument, so a mis-constructed
    /// attention fails loudly rather than silently reading k/v off the query stream.
    pub(crate) fn is_self(&self) -> bool {
        matches!(self, Qkv::SelfFused(_))
    }

    /// One matmul on the fused arm, three on the cross arm.
    pub(crate) fn project(&self, q_src: &Array, kv_src: &Array) -> Result<Projected> {
        match self {
            Qkv::SelfFused(p) => Ok(Projected::Packed(p.forward_packed(q_src)?)),
            Qkv::Cross(c) => Ok(Projected::Separate(
                c.q.forward(q_src)?,
                c.k.forward(kv_src)?,
                c.v.forward(kv_src)?,
            )),
        }
    }

    /// The MUTATION half of a host's q/k/v routing — unfuses first on the fused arm.
    pub(crate) fn part_mut(&mut self, part: QkvPart) -> Option<&mut AdaptableLinear> {
        match self {
            Qkv::SelfFused(p) => p.part_mut(part).ok(),
            Qkv::Cross(c) => Some(match part {
                QkvPart::Q => &mut c.q,
                QkvPart::K => &mut c.k,
                QkvPart::V => &mut c.v,
            }),
        }
    }

    /// The PROBE half — facts without unfusing.
    pub(crate) fn part_facts(&self, part: QkvPart) -> LinearFacts {
        match self {
            Qkv::SelfFused(p) => p.part_facts(part),
            Qkv::Cross(c) => LinearFacts::of(match part {
                QkvPart::Q => &c.q,
                QkvPart::K => &c.k,
                QkvPart::V => &c.v,
            }),
        }
    }
}

/// The NAG negative caption of a render: the conditioner output for the negative prompt,
/// `[1 or B, 512, text_embed_dim]`, and its resolved controls. Only the DiT text cross-attention
/// reads it; self-attention, the timestep/adaLN path and the conditioner never do. Mirrors
/// `candle-gen-anima`.
#[derive(Clone, Debug)]
pub struct AnimaNag {
    negative: Array,
    config: mlx_gen::gen_core::NagConfig,
}

impl AnimaNag {
    pub fn new(negative: Array, config: mlx_gen::gen_core::NagConfig) -> Self {
        Self { negative, config }
    }

    pub fn config(&self) -> &mlx_gen::gen_core::NagConfig {
        &self.config
    }

    /// The negative caption for a call of `batch` samples. One encoded prompt serves every sample.
    fn rows(&self, batch: i32) -> Result<Array> {
        let shape = self.negative.shape();
        match shape[0] {
            rows if rows == batch => Ok(self.negative.clone()),
            1 => Ok(mlx_rs::ops::broadcast_to(
                &self.negative,
                &[batch, shape[1], shape[2]],
            )?),
            rows => Err(mlx_gen::Error::Msg(format!(
                "anima NAG: {rows} negative caption rows for a batch of {batch}"
            ))),
        }
    }
}

/// `CosmosAttention` — self (attn1: q/k/v from hidden, RoPE) or cross (attn2: q from hidden, k/v from
/// text, no RoPE). Per-head q/k RMSNorm; heads == kv_heads (no GQA repeat for Anima).
#[derive(Clone)]
struct Attention {
    qkv: Qkv,
    to_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    heads: i32,
    head_dim: i32,
    scale: f32,
    /// sc-10576 — run the SDPA segment inside an `mlx::checkpoint` so its backward recomputes the
    /// attention instead of retaining the `[heads, sq, sk]` probability matrix. For the 1536² DiT
    /// (`sq ≈ 9216` image tokens) that retained self-attention array is the dominant training
    /// working-set term; MLX has no fused SDPA backward (the grad decomposes to naive attention), so
    /// wrapping it in `checkpoint` is numerically identical (same math, recomputed). Inference never
    /// sets it (default off, zero cost); the trainer enables it when whole-block checkpointing is OFF
    /// (LoKr / the dense path), and turns it off when whole-block checkpointing already covers the
    /// block (nesting would recompute attention twice for no memory win).
    ckpt_sdpa: bool,
}

impl Attention {
    /// `self_attention` selects the q/k/v representation (SC-18319 P4) — see [`Qkv`]. It is a
    /// construction-time fact, not a per-call one: `attn1` always reads one stream, `attn2` always
    /// reads two.
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &DitConfig,
        self_attention: bool,
    ) -> Result<Self> {
        let hd = cfg.attention_head_dim as i32;
        let (q, k, v) = (
            lin(w, &join(prefix, "q_proj"))?,
            lin(w, &join(prefix, "k_proj"))?,
            lin(w, &join(prefix, "v_proj"))?,
        );
        Ok(Self {
            qkv: if self_attention {
                Qkv::self_attn(q, k, v)
            } else {
                Qkv::cross_attn(q, k, v)
            },
            to_out: lin(w, &join(prefix, "output_proj"))?,
            norm_q: w.require(&join(prefix, "q_norm.weight"))?.clone(),
            norm_k: w.require(&join(prefix, "k_norm.weight"))?.clone(),
            heads: cfg.num_attention_heads as i32,
            head_dim: hd,
            scale: (hd as f32).powf(-0.5),
            ckpt_sdpa: false,
        })
    }

    /// Toggle SDPA-segment gradient checkpointing (sc-10576). Training-only knob — see `ckpt_sdpa`.
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.ckpt_sdpa = on;
    }

    /// `hidden`: `[B, Sq, H]`. `encoder`: `Some([B, Sk, Ctx])` for cross-attn (else self-attn on
    /// `hidden`). `rope`: `Some((cos,sin))` applies half-split RoPE (self-attn only).
    ///
    /// `plan` is ladder rung 3 (SC-15524). [`AttentionPlan::UNBOUNDED`] is exactly the historical
    /// single fused call; a bounded plan splits the QUERY rows into chunks that each attend over the
    /// COMPLETE k/v and concatenates the outputs back along the query axis. That is bit-exact — it
    /// changes when score rows are materialized, never what they contain — so precision, seed,
    /// schedule and conditioning are untouched. It applies to BOTH attentions: self-attn (`Sq = Sk =`
    /// the image token count, the quadratic one) and cross-attn into the conditioner's 512 tokens.
    fn forward(
        &self,
        hidden: &Array,
        encoder: Option<&Array>,
        rope: Option<(&Array, &Array)>,
        plan: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        let kv_src = encoder.unwrap_or(hidden);
        // SC-18319 P4 — the fused representation projects from ONE stream, so a self-attention that
        // was handed an encoder would silently read k/v off the query stream. Refuse loudly.
        if self.qkv.is_self() && encoder.is_some() {
            return Err(mlx_gen::Error::Msg(
                "anima: a self-attention (fused q/k/v) was given a cross-attention encoder stream"
                    .into(),
            ));
        }

        // SC-18319 — the shared prologue. The DiT attention is **knob 3's reference case**: the
        // SAME code path runs self-attention with RoPE and cross-attention with none, so "RoPE
        // optional" is a per-call knob rather than a per-family one. `RopeStyle::None` skips the
        // rotation outright (it is not an identity table, which would still cost two multiplies and
        // an add over the whole q/k stream in all 28 blocks). The rest: separate q/k/v (knob 9),
        // per-head RMSNorm over `head_dim` after the head split (knob 1), half-split `rotate_half`
        // rotation over full-width `[1, S, head_dim]` tables (knob 2 — `nn::apply_text_rope`
        // verbatim), token-major axes, one shared q/k table (knob 6 off — the conditioner is where
        // the tables differ).
        let spec = AttnPrepSpec::new(self.heads, self.head_dim)
            .with_qk_norm(QkNormSpec::per_head(
                &self.norm_q,
                &self.norm_k,
                ATTN_QK_NORM_EPS,
            ))
            .with_rope(match rope {
                Some((cos, sin)) => RopeSpec {
                    style: RopeStyle::RotateHalf,
                    q: Some(RopeTables::new(cos, sin)),
                    k: Some(RopeTables::new(cos, sin)),
                    ..RopeSpec::default()
                },
                None => RopeSpec::default(),
            });
        let projected = self.qkv.project(hidden, kv_src)?;
        let heads = qkv::prepare(projected.source(), &spec)?;
        let (q, k, v) = (heads.q, heads.k, heads.v);
        let o = if self.ckpt_sdpa {
            // sc-10576: checkpoint just the SDPA. q/k/v are the threaded inputs (grads to the QKV
            // projections — and their LoRA — flow back through them); only the f32 scale is captured.
            // The backward recomputes THIS layer's decomposed attention alone, so the seq² probability
            // matrix is a per-layer transient, never retained across the 28 blocks.
            AttentionOp::attend_checkpointed(&q, &k, &v, self.scale, AttnMask::None, true)?
        } else {
            mlx_gen::attention::sdpa_budgeted_bhsd(&q, &k, &v, self.scale, None, plan)?
        };
        self.to_out.forward(&qkv::merge_heads(&o)?)
    }

    /// The text cross-attention with Normalized Attention Guidance: the keys and values are the
    /// positive caption followed by the negative caption ([`AnimaNag`]), the queries are computed
    /// once, and the shared [`mlx_gen::nag::attend`] op guides the latent rows. Without `nag` this is
    /// [`Self::forward`].
    fn forward_cross_nag(
        &self,
        hidden: &Array,
        encoder: &Array,
        nag: Option<&AnimaNag>,
        plan: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        let Some(nag) = nag else {
            return self.forward(hidden, Some(encoder), None, plan);
        };
        if self.qkv.is_self() {
            return Err(mlx_gen::Error::Msg(
                "anima: NAG reached a self-attention; only the text cross-attention is guided"
                    .into(),
            ));
        }
        let negative = nag.rows(hidden.shape()[0])?.as_dtype(encoder.dtype())?;
        let text = concatenate_axis(&[encoder, &negative], 1)?;
        let spec = AttnPrepSpec::new(self.heads, self.head_dim).with_qk_norm(QkNormSpec::per_head(
            &self.norm_q,
            &self.norm_k,
            ATTN_QK_NORM_EPS,
        ));
        let projected = self.qkv.project(hidden, &text)?;
        let heads = qkv::prepare(projected.source(), &spec)?;
        let layout = mlx_gen::gen_core::nag::NagLayout::cross(
            hidden.shape()[1] as usize,
            encoder.shape()[1] as usize,
            negative.shape()[1] as usize,
        )?;
        let o = mlx_gen::nag::attend(
            mlx_gen::attention::AttnInputs::new(&heads.q, &heads.k, &heads.v).with_nag(
                mlx_gen::gen_core::nag::AttnNag {
                    layout: &layout,
                    config: &nag.config,
                },
            ),
            mlx_gen::attention::AttnPolicy::dense()
                .with_plan(plan)
                .with_scale(mlx_gen::gen_core::attention::AttnScale::Explicit(
                    self.scale,
                )),
        )?;
        self.to_out.forward(&qkv::merge_heads(&o)?)
    }
}

/// `FeedForward(mult=4, activation="gelu")` — `net.2(gelu_exact(net.0.proj(x)))`, no bias.
#[derive(Clone)]
struct FeedForward(SharedFeedForward);

impl FeedForward {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self(SharedFeedForward::new(
            lin(w, &join(prefix, "layer1"))?,
            lin(w, &join(prefix, "layer2"))?,
            ActivationKind::GeluExact,
        )))
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(x)
    }
}

/// `CosmosTransformerBlock`: gated self-attn → gated cross-attn → gated FF.
///
/// `pub(crate)` so ladder rung 4 ([`crate::residency`]) can rebuild one from the checkpoint with
/// the SAME constructor the resident stack used. A second, stream-local block constructor would be a
/// second way to build a block, which is the divergence hazard the shared ladder exists to remove.
#[derive(Clone)]
pub(crate) struct Block {
    norm1: AdaLayerNormZero,
    attn1: Attention,
    norm2: AdaLayerNormZero,
    attn2: Attention,
    norm3: AdaLayerNormZero,
    ff: FeedForward,
}

impl Block {
    pub(crate) fn from_weights(w: &Weights, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            norm1: AdaLayerNormZero::from_weights(w, &join(prefix, "adaln_modulation_self_attn"))?,
            attn1: Attention::from_weights(w, &join(prefix, "self_attn"), cfg, true)?,
            norm2: AdaLayerNormZero::from_weights(w, &join(prefix, "adaln_modulation_cross_attn"))?,
            attn2: Attention::from_weights(w, &join(prefix, "cross_attn"), cfg, false)?,
            norm3: AdaLayerNormZero::from_weights(w, &join(prefix, "adaln_modulation_mlp"))?,
            ff: FeedForward::from_weights(w, &join(prefix, "mlp"))?,
        })
    }

    /// Toggle SDPA-segment gradient checkpointing on both attentions (self + cross) — sc-10576.
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attn1.set_sdpa_checkpoint(on);
        self.attn2.set_sdpa_checkpoint(on);
    }

    /// The geometry of one forward of THIS block, read off its loaded tensors and the request:
    /// `tokens` image tokens, `context_tokens` conditioner tokens (the encoder's sequence axis),
    /// the query rows the attention plan actually scores at once (the larger of the self- and
    /// cross-attention chunks; `tokens` when unbounded), the activation width, and `read_bytes`,
    /// the stored bytes the quantum itself reads (`0` for a resident block, whose tensors are used
    /// in place; the block's stored bytes for a rung-4 streamed block, read inside its quantum).
    ///
    /// Both attentions call `mlx_rs::fast::scaled_dot_product_attention` (directly, or per query
    /// chunk through `sdpa_budgeted_bhsd`); their score treatment on `backend` is [`sdpa_scores`]
    /// of the loaded head dim (128 in the shipped DiT, which the fused Metal kernel serves: no score
    /// tensor materializes), the width and each attention's query chunking. q/k/v/out are counted
    /// among the live hidden buffers. The width is f32 (see [`block_element_bytes`]).
    ///
    /// Weight copies ([`Self::promoted_weight_bytes`]): a dense bf16 projection fed the f32 stream
    /// is promoted to an f32 copy for its matmul — the larger phase's copies are priced (a phase's
    /// copies are released with its matmuls, before the next phase's are made). A packed (q4/q8)
    /// projection is consumed in place by `quantized_matmul`: no copy.
    ///
    /// Counted live buffers (MLX holds an op's buffers until its stream catches up; elementwise
    /// outputs it donates into a consumed input are not counted; a LayerNorm/RMSNorm is counted
    /// with the temporaries of MLX's composed non-Metal fallback, so the CPU proof bounds the
    /// device's fused kernels from above):
    ///
    /// * attention phase, `[B, tokens, dim]` ([`BLOCK_ATTN_HIDDEN_LIVE`] = 21): the self-attention —
    ///   its LayerNorm with the fallback's temporaries and the modulation (3), q/k/v (3), the
    ///   per-head q/k RMSNorms (2), the RoPE rotate-half and product for q and for k (4), the scaled
    ///   q, the attention output, its head merge and `output_proj` (4), the gated residual and its
    ///   sum (2) = 18 — and, live with its tail, the cross-attention's LayerNorm/modulation and
    ///   q (3). Under a chunked self-attention plan every chunk is evaluated before the next is
    ///   built, which synchronizes the stream and releases the self-attention's buffers before the
    ///   cross-attention's exist: the phase then holds the self-attention's 18
    ///   ([`BLOCK_SELF_ATTN_LIVE`]);
    /// * cross-attention context, `[B, context_tokens, dim]` ([`BLOCK_CONTEXT_LIVE`] = 3): k, v and
    ///   the k RMSNorm;
    /// * MLP phase: the LayerNorm/modulation (3), `proj_out`, the gated residual and its sum = 6
    ///   hidden ([`BLOCK_MLP_HIDDEN_LIVE`]); `proj_in` and the compiled (fused) exact GELU (2
    ///   `[B, tokens, ff]`, [`BLOCK_FF_LIVE`]).
    ///
    /// Proven against MLX's measured peak, with f32 and with bf16 weights, in
    /// `quantum_tests::dit_formulas_track_the_measured_peak`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantum_geometry(
        &self,
        batch: i32,
        tokens: i32,
        context_tokens: i32,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        element_bytes: u64,
        read_bytes: u64,
        backend: Backend,
    ) -> mlx_gen::ios_quantum::AttentionBlockGeometry {
        let heads = self.attn1.heads;
        let self_rows = plan.budget.query_block(batch, heads, tokens, tokens);
        let cross_rows = plan
            .budget
            .query_block(batch, heads, tokens, context_tokens);
        let query_rows = self_rows.max(cross_rows).min(tokens);
        let u = |v: i32| v.max(0) as u64;
        let scores = sdpa_scores(
            backend,
            u(self.attn1.head_dim),
            element_bytes,
            &[
                (u(tokens), u(self_rows), u(tokens)),
                (u(tokens), u(cross_rows), u(context_tokens)),
            ],
        );
        // A chunked self-attention evaluates every chunk before building the next, which
        // synchronizes the stream: the self-attention's prefix is released before the
        // cross-attention's buffers exist, so the phase holds the larger attention, not both.
        let attn_hidden_live = if self_rows < tokens {
            BLOCK_SELF_ATTN_LIVE
        } else {
            BLOCK_ATTN_HIDDEN_LIVE
        };
        mlx_gen::ios_quantum::AttentionBlockGeometry {
            batch: batch.max(0) as u64,
            tokens: tokens.max(0) as u64,
            dim: self.attn1.to_out.base_shape()[0].max(0) as u64,
            heads: heads.max(0) as u64,
            context_tokens: context_tokens.max(0) as u64,
            ff_hidden: self.ff.0.linear1().base_shape()[0].max(0) as u64,
            query_rows: query_rows.max(0) as u64,
            element_bytes,
            weight_bytes: read_bytes.saturating_add(self.promoted_weight_bytes(element_bytes)),
            attn_hidden_live,
            context_live: BLOCK_CONTEXT_LIVE,
            scores,
            mlp_hidden_live: BLOCK_MLP_HIDDEN_LIVE,
            ff_live: BLOCK_FF_LIVE,
        }
    }

    /// iOS quantum scratch for one forward of THIS block ([`Self::quantum_geometry`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quantum_scratch(
        &self,
        batch: i32,
        tokens: i32,
        context_tokens: i32,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        element_bytes: u64,
        read_bytes: u64,
        backend: Backend,
    ) -> u64 {
        mlx_gen::ios_quantum::attention_block_bytes(self.quantum_geometry(
            batch,
            tokens,
            context_tokens,
            plan,
            element_bytes,
            read_bytes,
            backend,
        ))
    }

    /// The f32 copies a forward makes of this block's dense projection weights when the stream is
    /// wider than their storage (bf16 weights, f32 stream: `matmul` promotes the weight): the
    /// larger of the attention phase's projections (both attentions' q/k/v/out) and the MLP's.
    /// The adaLN projections read the bf16 time embedding, so they are not promoted. `0` for a
    /// packed (q4/q8) block, which `quantized_matmul` consumes in place.
    pub(crate) fn promoted_weight_bytes(&self, element_bytes: u64) -> u64 {
        let narrower = self
            .attn1
            .to_out
            .weight_dtype()
            .is_some_and(|dtype| dtype_bytes(dtype) < element_bytes);
        if !narrower {
            return 0;
        }
        let attention: u64 = [&self.attn1, &self.attn2]
            .iter()
            .map(|attn| {
                [QkvPart::Q, QkvPart::K, QkvPart::V]
                    .into_iter()
                    .map(|part| dense_weight_elements(&attn.qkv.part_facts(part)))
                    .sum::<u64>()
                    + dense_weight_elements(&LinearFacts::of(&attn.to_out))
            })
            .sum();
        let mlp = dense_weight_elements(&LinearFacts::of(self.ff.0.linear1()))
            + dense_weight_elements(&LinearFacts::of(self.ff.0.linear2()));
        attention.max(mlp).saturating_mul(element_bytes)
    }

    /// [`forward`](Self::forward) as one iOS execution quantum: the headroom check runs BEFORE the
    /// block's graph is constructed and the result is materialized before return. A pass-through
    /// (exactly `forward`) everywhere except a physical iOS device or the CPU diagnostic fixture.
    /// `read_bytes` is what this quantum reads from disk (a streamed block's stored bytes; `0`
    /// for a resident block).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_quantum(
        &self,
        hidden: &Array,
        encoder: &Array,
        embedded: &Array,
        temb: &Array,
        rope: (&Array, &Array),
        plan: mlx_gen::attention::AttentionPlan<'_>,
        tokens: i32,
        read_bytes: u64,
        nag: Option<&AnimaNag>,
    ) -> Result<Array> {
        // NAG widens the text cross-attention's key axis by the negative caption's tokens
        // (`[positive ‖ negative]`), so the quantum prices both.
        let context_tokens = encoder.shape()[1] + nag.map_or(0, |n| n.negative.shape()[1]);
        let scratch = self.quantum_scratch(
            hidden.shape()[0],
            tokens,
            context_tokens,
            plan,
            block_element_bytes(hidden, rope.0),
            read_bytes,
            Backend::current(),
        );
        mlx_gen::ios_quantum::run(DIT_BLOCK_QUANTUM, scratch, || {
            self.forward_nag(hidden, encoder, embedded, temb, rope, plan, nag)
        })
    }

    /// The block without NAG. Only the training graphs and tests call it; inference goes through
    /// [`Self::forward_quantum`], so a `training`-free library build (the iOS catalog) omits it.
    #[cfg(any(test, feature = "training"))]
    pub(crate) fn forward(
        &self,
        hidden: &Array,
        encoder: &Array,
        embedded: &Array,
        temb: &Array,
        rope: (&Array, &Array),
        plan: mlx_gen::attention::AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_nag(hidden, encoder, embedded, temb, rope, plan, None)
    }

    /// One block with the NAG negative caption bound on the text cross-attention only; `None` is
    /// the plain block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_nag(
        &self,
        hidden: &Array,
        encoder: &Array,
        embedded: &Array,
        temb: &Array,
        rope: (&Array, &Array),
        plan: mlx_gen::attention::AttentionPlan<'_>,
        nag: Option<&AnimaNag>,
    ) -> Result<Array> {
        // 1. self attention (RoPE)
        let (normed, gate) = self.norm1.forward(hidden, embedded, temb)?;
        let attn = self.attn1.forward(&normed, None, Some(rope), plan)?;
        let hidden = mlx_gen::nn::gated(hidden, &gate, &attn)?;
        // 2. cross attention (no RoPE). No attention mask over the conditioner's 512-token output: the
        // diffusers reference leaves the zero-padded positions UNMASKED too — `AnimaTextConditioner`
        // right-pads with zeros and returns a bare tensor (condition_embedder_anima.py:346, no mask),
        // and Cosmos cross-attn runs SDPA with `attn_mask=None` (transformer_cosmos.py:204). Padded keys
        // are zero vectors, not −inf, so they share logit 0; matching the reference means no mask here.
        // Do NOT "fix" this into a mask — that would introduce a conditioning divergence, not remove one.
        let (normed, gate) = self.norm2.forward(&hidden, embedded, temb)?;
        let attn = self.attn2.forward_cross_nag(&normed, encoder, nag, plan)?;
        let hidden = mlx_gen::nn::gated(&hidden, &gate, &attn)?;
        // 3. feed forward
        let (normed, gate) = self.norm3.forward(&hidden, embedded, temb)?;
        let ff = self.ff.forward(&normed)?;
        mlx_gen::nn::gated(&hidden, &gate, &ff)
    }
}

/// The full Cosmos-Predict2 DiT.
pub struct CosmosDiT {
    patch_embed: AdaptableLinear, // x_embedder.proj.1
    time_embed: TimeEmbed,
    blocks: Vec<Block>,
    /// Ladder rung 4 (SC-15524): how to rebuild the 28 `blocks` from the checkpoint one window at a
    /// time. `None` when the load did not select [`mlx_gen::LoadShape::DeferredMaterialization`], so
    /// a rung-4 request on an eagerly materialized generator is a typed rejection rather than a
    /// silent resident execution. See [`crate::residency`].
    block_stream: Option<crate::residency::AnimaBlockStream>,
    #[allow(dead_code)]
    dit_prefix: String,
    norm_out: AdaLayerNorm,
    proj_out: AdaptableLinear, // final_layer.linear
    cfg: DitConfig,
    rope: CosmosRopeCache,
}

impl CosmosDiT {
    /// `prefix` is the checkpoint's DiT root (`"net"`); keys are the original Cosmos names.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: DitConfig) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::from_weights(
                w,
                &join(prefix, &format!("blocks.{i}")),
                &cfg,
            )?);
        }
        Ok(Self {
            patch_embed: lin(w, &join(prefix, "x_embedder.proj.1"))?,
            time_embed: TimeEmbed::from_weights(w, prefix, &cfg)?,
            blocks,
            block_stream: None,
            dit_prefix: prefix.to_string(),
            norm_out: AdaLayerNorm::from_weights(
                w,
                &join(prefix, "final_layer.adaln_modulation"),
                &cfg,
            )?,
            proj_out: lin(w, &join(prefix, "final_layer.linear"))?,
            cfg,
            rope: CosmosRopeCache::default(),
        })
    }

    pub fn config(&self) -> &DitConfig {
        &self.cfg
    }

    /// The resident blocks (the CPU proofs run one block's quantum body directly; the iOS pricing
    /// prices each block's quantum).
    pub(crate) fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Arm ladder rung 4 (SC-15524) by recording where `blocks` can be re-read from.
    ///
    /// `source` must be the exact variant checkpoint the resident stack was built from and `prefix`
    /// the detected DiT root, so a streamed block reads the identical keys. Called by
    /// [`crate::loader::load_heavy_phase_streamable`]; deliberately not called for an eager load,
    /// whose blocks are already committed and would pay a second copy.
    pub(crate) fn with_block_stream(
        mut self,
        source: mlx_gen::WeightsSource,
        prefix: &str,
    ) -> Self {
        self.block_stream = Some(crate::residency::AnimaBlockStream::new(
            source, prefix, self.cfg,
        ));
        self
    }

    /// Whether rung 4 can execute on this DiT (a re-openable checkpoint was recorded).
    pub fn can_stream_blocks(&self) -> bool {
        self.block_stream.is_some()
    }

    /// Capture the adapters installed on `blocks` so a streamed block reproduces them. A no-op when
    /// rung 4 is not armed. Called by the heavy loader *after*
    /// [`crate::adapters::apply_anima_adapters`], so the resident and streamed paths cannot disagree
    /// about which adapters landed where.
    pub(crate) fn capture_block_adapters(&mut self) {
        if let Some(stream) = self.block_stream.as_mut() {
            stream.capture_adapters(&mut self.blocks);
        }
    }

    /// Turn a request's window size into the plan the windowed forward runs under, or `None` for the
    /// historical resident stack. Errors when a window is asked for but this DiT has no re-openable
    /// checkpoint, so a rung-4 request can never silently execute the resident path.
    pub(crate) fn block_window<'a>(
        &self,
        window_size: Option<usize>,
        cancel: &'a mlx_gen::CancelFlag,
    ) -> Result<Option<crate::residency::BlockWindow<'a>>> {
        let Some(size) = window_size else {
            return Ok(None);
        };
        if self.block_stream.is_none() {
            return Err(mlx_gen::Error::Unsupported(
                "anima: bounded transformer residency needs a deferred-materialization load with a \
                 re-openable checkpoint; this generator materialized its blocks eagerly"
                    .to_owned(),
            ));
        }
        Ok(Some(crate::residency::BlockWindow {
            plan: mlx_gen::block_residency::BlockPlan::new(self.blocks.len(), size)?,
            cancel,
        }))
    }

    /// Disarm rung 4 after an in-place mutation a re-materialized block could not reproduce.
    ///
    /// The stream's contract is that a materialized block is byte-identical to its resident twin,
    /// kept by replaying the captured adapters. The training-only SDPA-checkpoint flag is per-block
    /// state with NO on-disk representation, so a streamed forward after it would silently run a
    /// different backward. The rung is turned off instead: `block_window` then returns a typed error
    /// for a window request. Inference never calls the mutator, so this is inert on every render.
    fn disarm_block_stream(&mut self) {
        self.block_stream = None;
    }

    /// Patchify a `[B, C, 1, Hl, Wl]` latent (`C=17` after mask concat) to `[B, seq, C·ph·pw]`.
    fn patchify(&self, x: &Array) -> Result<Array> {
        Ok(patchify_3d(x, self.cfg.patch_size, PatchOrder::ChannelFirst)?.0)
    }

    /// Inverse of [`patchify`] on the `proj_out` output `[B, seq, ph·pw·pt·out_ch]` → `[B, out_ch, 1, Hl, Wl]`.
    fn unpatchify(&self, x: &Array, pe_t: i32, pe_h: i32, pe_w: i32) -> Result<Array> {
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pt, ph, pw) = (pt as i32, ph as i32, pw as i32);
        let oc = self.cfg.out_channels as i32;
        let b = x.shape()[0];
        // [B, seq, ph*pw*pt*oc] -> [B, pe_t, pe_h, pe_w, ph, pw, pt, oc]
        let x = x.reshape(&[b, pe_t, pe_h, pe_w, ph, pw, pt, oc])?;
        // permute (0,7,1,6,2,4,3,5) -> [B, oc, pe_t, pt, pe_h, ph, pe_w, pw]
        let x = x.transpose_axes(&[0, 7, 1, 6, 2, 4, 3, 5])?;
        // collapse the patch pairs -> [B, oc, pe_t*pt, pe_h*ph, pe_w*pw]
        Ok(x.reshape(&[b, oc, pe_t * pt, pe_h * ph, pe_w * pw])?)
    }

    /// The DiT entry quantum's body: concat the padding-mask channel, build this grid's RoPE,
    /// patchify + patch-embed, and the time embedding. Returns `(hidden, rope, temb, embedded)`.
    pub(crate) fn embed(
        &self,
        latents: &Array,
        sigma: &Array,
        dtype: Dtype,
    ) -> Result<(Array, crate::rope::CosmosRope, Array, Array)> {
        let latents = latents.as_dtype(dtype)?;
        let sh = latents.shape();
        let (b, _c, t, hl, wl) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (t / pt as i32, hl / ph as i32, wl / pw as i32);

        // 1. concat the (all-zeros, full-res-resized-to-latent) padding mask channel -> [B,17,1,Hl,Wl].
        let hidden = if self.cfg.concat_padding_mask {
            let pad = zeros_dtype(&[b, 1, t, hl, wl], dtype)?;
            concatenate_axis(&[&latents, &pad], 1)?
        } else {
            latents
        };

        // 2. RoPE for this latent grid (per-axis OOD-guarded).
        let rope = self
            .rope
            .tables(&self.cfg, (pe_t as usize, pe_h as usize, pe_w as usize))?;

        // 3. patchify + patch-embed -> [B, seq, hidden].
        let hidden = self.patch_embed.forward(&self.patchify(&hidden)?)?;

        // 4. time embedding.
        let (temb, embedded) = self.time_embed.forward(sigma, dtype)?;
        Ok((hidden, rope, temb, embedded))
    }

    /// Shared prep + transformer-block loop. Runs `num_blocks` blocks (`None` = all) over the patchified
    /// hidden state and returns `(hidden [B, seq, hidden], (pe_t, pe_h, pe_w), embedded, temb)`. The
    /// per-op math is identical to a full [`forward`]; only the number of blocks run is parameterized —
    /// so [`forward`] and the stage-4 golden hook [`forward_hidden`] share ONE copy of the block math.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn run_blocks(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        num_blocks: Option<usize>,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
        nag: Option<&AnimaNag>,
    ) -> Result<(Array, (i32, i32, i32), Array, Array)> {
        let sh = latents.shape();
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (sh[2] / pt as i32, sh[3] / ph as i32, sh[4] / pw as i32);
        let tokens = pe_t * pe_h * pe_w;
        // iOS: the entry quantum is checked before any graph below is constructed, priced at its own
        // counted body plus what materializes inside it: the previous step's CFG combine + sampler
        // update (lazy, latent-sized).
        mlx_gen::ios_quantum::before(
            DIT_EMBED_QUANTUM,
            self.embed_quantum_scratch(latents, dtype),
        )?;
        let (hidden, rope, temb, embedded) = self.embed(latents, sigma, dtype)?;
        mlx_gen::ios_quantum::finish(
            DIT_EMBED_QUANTUM,
            &[&hidden, &temb, &embedded, &rope.cos, &rope.sin],
        )?;

        // 5. transformer blocks (all, or the first `num_blocks` for the stage-4 localization golden).
        let take = num_blocks.unwrap_or(self.blocks.len());
        let hidden = match window {
            // Rung 4: rebuild the stack from the checkpoint one window at a time. The lifecycle —
            // one fresh lazy view per window, materialize before release, `clear_cache` after, and a
            // cancellation check at every window boundary — belongs entirely to
            // `mlx_gen::block_residency::run_windowed`; nothing here re-implements it.
            Some(window) => {
                if take != self.blocks.len() {
                    return Err(mlx_gen::Error::Unsupported(
                        "anima: the partial-stack golden hook cannot be windowed".to_owned(),
                    ));
                }
                self.run_windowed_blocks(
                    hidden, encoder, &embedded, &temb, &rope, plan, window, tokens, nag,
                )?
            }
            None => {
                let mut hidden = hidden;
                for block in self.blocks.iter().take(take) {
                    hidden = block.forward_quantum(
                        &hidden,
                        encoder,
                        &embedded,
                        &temb,
                        (&rope.cos, &rope.sin),
                        plan,
                        tokens,
                        0,
                        nag,
                    )?;
                }
                hidden
            }
        };
        Ok((hidden, (pe_t, pe_h, pe_w), embedded, temb))
    }

    /// Rung 4's block loop: walk the 28 blocks in windows, materializing each window's weights from
    /// the checkpoint and releasing them before the next window opens.
    ///
    /// The `materialize` callback is the MLX-specific trap SC-15750 measured and pinned: MLX is
    /// lazy, so the carried hidden state is an unevaluated graph node still referencing the window's
    /// weights, and dropping before forcing evaluation frees NOTHING (correct output either way —
    /// silent, not loud). Forcing the carried activation is what makes the window's release real.
    #[allow(clippy::too_many_arguments)]
    fn run_windowed_blocks(
        &self,
        hidden: Array,
        encoder: &Array,
        embedded: &Array,
        temb: &Array,
        rope: &crate::rope::CosmosRope,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: crate::residency::BlockWindow<'_>,
        tokens: i32,
        nag: Option<&AnimaNag>,
    ) -> Result<Array> {
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            mlx_gen::Error::Unsupported(
                "anima: a transformer window was planned without a re-openable checkpoint"
                    .to_owned(),
            )
        })?;
        if window.plan.n_blocks() != self.blocks.len() || stream.n_blocks() != self.blocks.len() {
            return Err(mlx_gen::Error::Msg(format!(
                "anima: block-window plan covers {} blocks and the stream {}, but the stack has {}",
                window.plan.n_blocks(),
                stream.n_blocks(),
                self.blocks.len()
            )));
        }
        let stack = mlx_gen::block_stack::MlxBlockStack::new(
            mlx_gen::block_stack::BlockStackLayout::single_group(
                "anima_dit",
                mlx_gen::block_stack::BlockGroupLayout::new(
                    "blocks",
                    "net.blocks.",
                    mlx_gen::block_stack::BlockGroupKind::CrossAttention,
                    self.blocks.len(),
                )
                .with_streamable(true),
            ),
        )?;
        let config = mlx_gen::block_stack::BlockStackConfig::windowed(window.plan.window());
        let (hidden, _diag) = stack.run_streamed(
            0,
            &config,
            window.cancel,
            hidden,
            &mut mlx_gen::block_stack::NoopBlockHooks,
            || stream.open(),
            // Materializing builds lazy weight handles only: the block's stored bytes are
            // read INSIDE its quantum, which is priced with them and checked before its
            // forward is built.
            |view, index| stream.materialize_counted(view, index),
            mlx_gen::exec_policy::materialize,
            |(block, weight_bytes), hidden, _kv, _ctx| {
                block.forward_quantum(
                    &hidden,
                    encoder,
                    embedded,
                    temb,
                    (&rope.cos, &rope.sin),
                    plan,
                    tokens,
                    *weight_bytes,
                    nag,
                )
            },
        )?;
        Ok(hidden)
    }

    /// Denoise forward. `latents`: `[B, 16, 1, Hl, Wl]` (any dtype — cast to `dtype`). `sigma`: `[B]`.
    /// `encoder`: `[B, 512, text_embed_dim]`. Returns the velocity `[B, 16, 1, Hl, Wl]` in `dtype`.
    pub fn forward(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
    ) -> Result<Array> {
        self.forward_bounded(
            latents,
            sigma,
            encoder,
            dtype,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
            None,
        )
    }

    /// [`forward`](Self::forward) under an explicit memory plan — ladder rungs 3 and 4 (SC-15524).
    ///
    /// `plan` bounds the attention scratch; `window` rebuilds the block stack from the checkpoint one
    /// window at a time instead of reading the resident `blocks`. Both are execution-shape choices
    /// only: the same arithmetic, in the same order, over the same weights. `UNBOUNDED` + `None` is
    /// exactly [`forward`](Self::forward).
    pub(crate) fn forward_bounded(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
    ) -> Result<Array> {
        self.forward_bounded_nag(latents, sigma, encoder, dtype, plan, window, None)
    }

    /// [`Self::forward_bounded`] with the NAG negative caption bound on every block's text
    /// cross-attention.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bounded_nag(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        plan: mlx_gen::attention::AttentionPlan<'_>,
        window: Option<crate::residency::BlockWindow<'_>>,
        nag: Option<&AnimaNag>,
    ) -> Result<Array> {
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let (hidden, (pe_t, pe_h, pe_w), embedded, temb) =
            self.run_blocks(latents, sigma, encoder, dtype, None, plan, window, nag)?;
        // 6. output norm + projection + unpatchify, priced at its own counted body.
        let scratch = self.output_quantum_scratch(
            hidden.shape()[0],
            hidden.shape()[1],
            hidden.item_size() as u64,
        );
        mlx_gen::ios_quantum::run(DIT_OUTPUT_QUANTUM, scratch, || {
            self.output(&hidden, &embedded, &temb, (pe_t, pe_h, pe_w))
        })
    }

    /// The DiT output quantum's body: `norm_out` + `proj_out` + unpatchify.
    pub(crate) fn output(
        &self,
        hidden: &Array,
        embedded: &Array,
        temb: &Array,
        (pe_t, pe_h, pe_w): (i32, i32, i32),
    ) -> Result<Array> {
        let hidden = self.norm_out.forward(hidden, embedded, temb)?;
        let hidden = self.proj_out.forward(&hidden)?;
        self.unpatchify(&hidden, pe_t, pe_h, pe_w)
    }

    /// The time-embedding / adaLN-vector work every entry and output quantum carries: the f32
    /// sinusoid, its cast, `linear_1`, SiLU, `linear_2` (3 wide) and the RMSNorm (entry), or the
    /// SiLU, `linear_2` (2 wide), the `temb` column take and the sum (output) — at most eight
    /// `[B, hidden]` f32 vectors. Negligible next to any token-sized buffer, but counted.
    fn time_vector_bytes(&self, batch: u64) -> u64 {
        mlx_gen::ios_quantum::tensor_bytes(4, &[batch, 8, self.cfg.hidden_size() as u64])
    }

    /// The DiT entry quantum's own counted body ([`Self::embed`]) for `latents` `[B, C, T, H, W]`
    /// at `element_bytes`: the latent's cast copy (1 latent), the zero padding-mask channel, the
    /// `C + 1`-channel concat and its patchified copy (2 x `[B, tokens, (C + 1)·pt·ph·pw]`), the
    /// patch-embedded hidden state (1 `[B, tokens, hidden]`), this grid's RoPE tables (the shared
    /// [`mlx_gen::ios_quantum::rope_table_bytes`] allowance), and the time vectors. Proven in
    /// `quantum_tests::dit_formulas_track_the_measured_peak`.
    pub(crate) fn embed_body_bytes(&self, latent_shape: &[i32], element_bytes: u64) -> u64 {
        let d = |i: usize| latent_shape.get(i).copied().unwrap_or(0).max(0) as u64;
        let (b, c, t, h, w) = (d(0), d(1), d(2), d(3), d(4));
        let (pt, ph, pw) = self.cfg.patch_size;
        let tokens = (t / pt as u64) * (h / ph as u64) * (w / pw as u64);
        let channels = if self.cfg.concat_padding_mask {
            c + 1
        } else {
            c
        };
        let eb = element_bytes;
        let tb = mlx_gen::ios_quantum::tensor_bytes;
        [
            tb(eb, &[b, c, t, h, w]),
            tb(eb, &[b, 1, t, h, w]),
            2 * tb(eb, &[b, channels, t, h, w]),
            tb(eb, &[b, tokens, self.cfg.hidden_size() as u64]),
            mlx_gen::ios_quantum::rope_table_bytes(tokens, self.cfg.attention_head_dim as u64),
            self.time_vector_bytes(b),
        ]
        .iter()
        .fold(0u64, |a, x| a.saturating_add(*x))
    }

    /// The DiT entry quantum: its own counted body ([`Self::embed_body_bytes`]) plus the
    /// sampler-step allowance for the previous step's lazy CFG combine + sampler update over the
    /// incoming latent, which materializes here.
    pub(crate) fn embed_quantum_scratch(&self, latents: &Array, dtype: Dtype) -> u64 {
        self.embed_quantum_scratch_for(latents.shape(), dtype)
    }

    /// [`Self::embed_quantum_scratch`] over a `latent_shape` latent.
    pub(crate) fn embed_quantum_scratch_for(&self, latent_shape: &[i32], dtype: Dtype) -> u64 {
        let elements = latent_shape
            .iter()
            .fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
        self.embed_body_bytes(latent_shape, dtype_bytes(dtype))
            .saturating_add(mlx_gen::ios_quantum::sampler_step_bytes(elements))
    }

    /// The DiT output quantum ([`Self::output`]) over `[B, tokens, hidden]` at `element_bytes`:
    /// the LayerNorm with its fallback's temporaries and the modulation (4 hidden), `proj_out` and
    /// its unpatchified copy (2 x `[B, tokens, pt·ph·pw·out_channels]`), the adaLN vectors, and
    /// `proj_out`'s f32 weight copy when it is dense and narrower than the stream (the adaLN
    /// projections read the bf16 time embedding: no copy). Proven in
    /// `quantum_tests::dit_formulas_track_the_measured_peak`.
    pub(crate) fn output_quantum_scratch(
        &self,
        batch: i32,
        tokens: i32,
        element_bytes: u64,
    ) -> u64 {
        let (b, t) = (batch.max(0) as u64, tokens.max(0) as u64);
        let (pt, ph, pw) = self.cfg.patch_size;
        let patch_out = (pt * ph * pw * self.cfg.out_channels) as u64;
        let tb = mlx_gen::ios_quantum::tensor_bytes;
        let promoted = if self
            .proj_out
            .weight_dtype()
            .is_some_and(|dtype| dtype_bytes(dtype) < element_bytes)
        {
            dense_weight_elements(&LinearFacts::of(&self.proj_out)).saturating_mul(element_bytes)
        } else {
            0
        };
        (4 * tb(element_bytes, &[b, t, self.cfg.hidden_size() as u64]))
            .saturating_add(2 * tb(element_bytes, &[b, t, patch_out]))
            .saturating_add(self.time_vector_bytes(b))
            .saturating_add(promoted)
    }

    /// Toggle SDPA-segment gradient checkpointing (sc-10576) on every DiT block's self- + cross-attn.
    /// Training-only: the trainer turns it ON when whole-block checkpointing is OFF (the dense / LoKr
    /// path) and OFF when `forward_with_main_checkpointed` is
    /// used (the block recompute already covers attention). Numerically identical to the retained
    /// backward; inference never calls it.
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        for b in &mut self.blocks {
            b.set_sdpa_checkpoint(on);
        }
        // The flag has no on-disk representation, so a re-materialized block could not reproduce it.
        // Disarm rung 4 rather than let a streamed forward run a silently different backward.
        self.disarm_block_stream();
    }

    /// Training forward with **per-block gradient checkpointing** (sc-10576). Numerically identical to
    /// [`forward`](Self::forward), but each of the 28 DiT blocks runs inside an `mlx::transforms::checkpoint`
    /// segment whose EXPLICIT inputs are `[hidden, encoder, a_0, b_0, …]` — the block hidden state, the
    /// conditioner output, and that block's trainable LoRA factors — so the reverse pass RECOMPUTES the
    /// block instead of retaining its (seq²) activations, while gradients still flow to the factors AND
    /// to `encoder`.
    ///
    /// **`encoder` is threaded, never captured (the sc-10522 correctness trap).** Anima cross-attends
    /// the conditioner output in EVERY block; if `encoder` were captured as a closure constant the
    /// backward would produce no cotangent for it, the 60 `llm_adapter` conditioner adapters would
    /// receive ZERO gradient (silently inert while target-count and DiT-loss checks still pass), and the
    /// conditioner would never train. Threading it as an explicit `checkpoint` input makes its gradient
    /// accumulate across the 28 segments and flow back through the (in-graph) conditioner forward.
    /// `embedded`/`temb`/`rope` come from the untrained time-embed and are captured (constants).
    ///
    /// The pre-block patch/time embed and the post-block `norm_out`/`proj_out`/unpatchify run normally
    /// (their LoRA, if any, is installed on `self` by the caller and trains through ordinary autograd);
    /// the block stack is where the activation memory concentrates, so that is what is checkpointed.
    /// `params` is the live trainable factor map; `block_local_targets[i]` lists the adapter-routable
    /// LOCAL paths (e.g. `"self_attn.q_proj"`, `"adaln_modulation_mlp.2"`) trained on block `i`, in the
    /// order their `lora_a`/`lora_b` are threaded. Blocks with no trained targets still run checkpointed
    /// (hidden+encoder inputs only), so the whole stack is uniformly recompute-on-backward.
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_main_checkpointed(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        params: &LoraParams,
        block_local_targets: &[Vec<String>],
        alpha: f32,
    ) -> Result<Array> {
        self.checkpointed_impl(
            latents,
            sigma,
            encoder,
            dtype,
            params,
            block_local_targets,
            alpha,
            true,
        )
    }

    /// The shared body behind `forward_with_main_checkpointed`.
    /// `thread_encoder` gates the sc-10522 trap: `true` threads `encoder` as an explicit checkpoint
    /// input (the production path); `false` CAPTURES it as a constant (the deliberately-wrong path the
    /// grad-parity mutation test drives to prove the conditioner grads collapse to zero when captured).
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    fn checkpointed_impl(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        params: &LoraParams,
        block_local_targets: &[Vec<String>],
        alpha: f32,
        thread_encoder: bool,
    ) -> Result<Array> {
        // --- prep: identical to `run_blocks` steps 1-4 (mask concat, RoPE, patch-embed, time-embed) ---
        let latents = latents.as_dtype(dtype)?;
        let sh = latents.shape();
        let (b, _c, t, hl, wl) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (t / pt as i32, hl / ph as i32, wl / pw as i32);

        let hidden = if self.cfg.concat_padding_mask {
            let pad = zeros_dtype(&[b, 1, t, hl, wl], dtype)?;
            concatenate_axis(&[&latents, &pad], 1)?
        } else {
            latents
        };
        let rope = self
            .rope
            .tables(&self.cfg, (pe_t as usize, pe_h as usize, pe_w as usize))?;
        let mut hidden = self.patch_embed.forward(&self.patchify(&hidden)?)?;
        let (temb, embedded) = self.time_embed.forward(sigma, dtype)?;

        // --- checkpointed block loop ---
        for (i, block) in self.blocks.iter().enumerate() {
            // Cheap clone (Arrays are refcounted): the closure must OWN its state — the backward
            // recompute runs after this frame is gone, so a borrow of `self` would dangle.
            let mut blk = block.clone();
            let locals = block_local_targets.get(i).cloned().unwrap_or_default();
            // Captured constants (from the untrained time-embed + RoPE): identical to the dense path.
            let emb_c = embedded.clone();
            let temb_c = temb.clone();
            let cos_c = rope.cos.clone();
            let sin_c = rope.sin.clone();
            let alpha_c = alpha;

            // Threaded inputs: [hidden, (encoder), a_0, b_0, a_1, b_1, …] (raw `[r,in]`/`[out,r]`).
            let mut inputs: Vec<Array> = Vec::with_capacity(2 + 2 * locals.len());
            inputs.push(hidden.clone());
            if thread_encoder {
                inputs.push(encoder.clone());
            }
            let enc_captured = (!thread_encoder).then(|| encoder.clone());
            let factor_base = if thread_encoder { 2 } else { 1 };
            for local in &locals {
                let ak = format!("blocks.{i}.{local}.lora_a");
                let bk = format!("blocks.{i}.{local}.lora_b");
                inputs.push(
                    params
                        .get(ak.as_str())
                        .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {ak}")))?
                        .clone(),
                );
                inputs.push(
                    params
                        .get(bk.as_str())
                        .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {bk}")))?
                        .clone(),
                );
            }

            let locals_c = locals.clone();
            let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                // Reinstall the explicit-input factors with the SAME `(transpose, alpha/rank fold,
                // scale=1)` `install_training_lora` applies, so the checkpointed block forward is
                // numerically identical to the installed-adapter path and grads route back to `inp`.
                // Dtype-following on the hidden state (bf16 training): the f32 factors join the bf16
                // stream or every adapted Linear would re-promote the block to f32.
                let dt = inp[0].dtype();
                for (j, local) in locals_c.iter().enumerate() {
                    let a = inp[factor_base + 2 * j].t().as_dtype(dt)?; // [r,in] -> [in,r]
                    let rank = a.shape()[1] as f32;
                    let bmat = inp[factor_base + 2 * j + 1]
                        .t() // [out,r] -> [r,out]
                        .multiply(Array::from_slice(&[alpha_c / rank], &[1]))?
                        .as_dtype(dt)?;
                    let segs: Vec<&str> = local.split('.').collect();
                    blk.adaptable_mut(&segs)
                        .ok_or_else(|| {
                            Exception::custom(format!("checkpoint LoRA target not found: {local}"))
                        })?
                        .set_training_adapters(vec![Adapter::Lora {
                            a,
                            b: bmat,
                            scale: 1.0,
                        }]);
                }
                let enc_ref: &Array = if thread_encoder {
                    &inp[1]
                } else {
                    enc_captured
                        .as_ref()
                        .expect("enc_captured is Some on the capture path")
                };
                let out = blk
                    .forward(
                        &inp[0],
                        enc_ref,
                        &emb_c,
                        &temb_c,
                        (&cos_c, &sin_c),
                        // Training never selects a bounded rung: `eval` is invalid inside an autograd
                        // trace, and `AttentionBudget::CONSTRAINED` sets `eval_per_chunk`.
                        mlx_gen::attention::AttentionPlan::UNBOUNDED,
                    )
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![out])
            });
            hidden = seg(&inputs)?.into_iter().next().ok_or_else(|| {
                mlx_gen::Error::Msg("anima: checkpoint block produced no output".into())
            })?;
        }

        // --- output tail: identical to `forward` (norm_out → proj_out → unpatchify) ---
        let hidden = self.norm_out.forward(&hidden, &embedded, &temb)?;
        let hidden = self.proj_out.forward(&hidden)?;
        self.unpatchify(&hidden, pe_t, pe_h, pe_w)
    }

    /// Approximate trunk + per-block weight bytes derived from `self.cfg` for `SW-7433` planning.
    #[cfg(feature = "training")]
    pub(crate) fn residency_weight_bytes(&self, dtype: Dtype) -> (u64, Vec<u64>) {
        let elem = match dtype {
            Dtype::Bfloat16 | Dtype::Float16 => 2u64,
            _ => 4u64,
        };
        let h = self.cfg.hidden_size() as u64;
        let hd = self.cfg.attention_head_dim as u64;
        let text = self.cfg.text_embed_dim as u64;
        let adaln = self.cfg.adaln_lora_dim as u64;
        let ff = (self.cfg.mlp_ratio * h as f32).round() as u64;
        let (pt, ph, pw) = self.cfg.patch_size;
        let patch_in = self.cfg.patch_in_channels() as u64 * (pt * ph * pw) as u64;
        let patch_out = (pt * ph * pw) as u64 * self.cfg.out_channels as u64;

        let trunk_elems = h * patch_in // patch_embed
            + h * h + 3 * h * h + h // time_embed
            + adaln * h + 2 * h * adaln // norm_out
            + patch_out * h; // proj_out
        let block_elems = 3 * (adaln * h + 3 * h * adaln) // norm1, norm2, norm3
            + 4 * h * h + 2 * hd // self_attn
            + (h * h + 2 * h * text + h * h) + 2 * hd // cross_attn
            + 2 * h * ff; // mlp
        (
            trunk_elems.saturating_mul(elem),
            vec![block_elems.saturating_mul(elem); self.cfg.num_layers],
        )
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn block_residency_plan(
        &self,
        cfg: &mlx_gen::TrainingConfig,
        dtype: Dtype,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        let (trunk, blocks) = self.residency_weight_bytes(dtype);
        mlx_gen::train::block_swap::plan_block_residency(
            cfg,
            trunk,
            blocks,
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Release resident DiT blocks for 1-block-window streamed training (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn release_resident_blocks(&mut self) -> usize {
        let count = self.blocks.len();
        self.blocks.clear();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Reload all DiT blocks from disk (e.g. before resident preview rendering).
    #[cfg(feature = "training")]
    pub(crate) fn restore_blocks_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
    ) -> Result<()> {
        let view = source.open_view()?;
        let mut blocks = Vec::with_capacity(self.cfg.num_layers);
        for i in 0..self.cfg.num_layers {
            blocks.push(Block::from_weights(
                &view,
                &join(&self.dit_prefix, &format!("blocks.{i}")),
                &self.cfg,
            )?);
        }
        self.blocks = blocks;
        Ok(())
    }

    /// Load a single DiT block from lazy disk weights (or clone resident block `index`).
    #[cfg(feature = "training")]
    pub(crate) fn load_train_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        index: usize,
    ) -> Result<Block> {
        if let Some(src) = source {
            let view = src.open_view()?;
            Block::from_weights(
                &view,
                &join(&self.dit_prefix, &format!("blocks.{index}")),
                &self.cfg,
            )
        } else {
            self.blocks.get(index).cloned().ok_or_else(|| {
                mlx_gen::Error::Msg(format!(
                    "anima: block {index} unavailable after resident blocks were released"
                ))
            })
        }
    }

    /// Pre-block trunk activations `(hidden0, temb, embedded, rope, (pe_t, pe_h, pe_w))` for
    /// 1-block-window streamed training (`SW-7433`).
    #[cfg(feature = "training")]
    #[allow(clippy::type_complexity)]
    pub(crate) fn train_pre_blocks(
        &self,
        latents: &Array,
        sigma: &Array,
        dtype: Dtype,
    ) -> Result<(
        Array,
        Array,
        Array,
        crate::rope::CosmosRope,
        (i32, i32, i32),
    )> {
        let latents = latents.as_dtype(dtype)?;
        let sh = latents.shape();
        let (b, _c, t, hl, wl) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (t / pt as i32, hl / ph as i32, wl / pw as i32);
        let hidden = if self.cfg.concat_padding_mask {
            let pad = zeros_dtype(&[b, 1, t, hl, wl], dtype)?;
            concatenate_axis(&[&latents, &pad], 1)?
        } else {
            latents
        };
        let rope = self
            .rope
            .tables(&self.cfg, (pe_t as usize, pe_h as usize, pe_w as usize))?;
        let hidden0 = self.patch_embed.forward(&self.patchify(&hidden)?)?;
        let (temb, embedded) = self.time_embed.forward(sigma, dtype)?;
        Ok((hidden0, temb, embedded, rope, (pe_t, pe_h, pe_w)))
    }

    /// Post-block trunk output (`norm_out -> proj_out -> unpatchify`), installing any tail-trunk
    /// (`final_layer.*`) LoRA factors on a lightweight cloned head (`SW-7433`).
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_post_blocks_with_params(
        &self,
        hidden: &Array,
        embedded: &Array,
        temb: &Array,
        pe: (i32, i32, i32),
        adapter: &mlx_gen::train::lora::TrainAdapter,
        tail_params: &LoraParams,
        alpha: f32,
        lora_dtype: Option<Dtype>,
    ) -> Result<Array> {
        let mut norm_out = self.norm_out.clone();
        let mut proj_out = self.proj_out.clone();
        if !tail_params.is_empty() {
            struct TailHost<'a> {
                norm_out: &'a mut AdaLayerNorm,
                proj_out: &'a mut AdaptableLinear,
            }
            impl AdaptableHost for TailHost<'_> {
                fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
                    match path {
                        ["final_layer", "adaln_modulation", "1"] => {
                            Some(&mut self.norm_out.linear_1)
                        }
                        ["final_layer", "adaln_modulation", "2"] => {
                            Some(&mut self.norm_out.linear_2)
                        }
                        ["final_layer", "linear"] => Some(self.proj_out),
                        _ => None,
                    }
                }
                fn adaptable_paths(&self) -> Vec<String> {
                    vec![
                        "final_layer.adaln_modulation.1".into(),
                        "final_layer.adaln_modulation.2".into(),
                        "final_layer.linear".into(),
                    ]
                }
            }
            let mut host = TailHost {
                norm_out: &mut norm_out,
                proj_out: &mut proj_out,
            };
            if let mlx_gen::train::lora::TrainAdapter::Lora { targets } = adapter {
                for target_spec in targets {
                    if target_spec.path.starts_with("final_layer.") {
                        mlx_gen::train::lora::install_training_lora_as(
                            &mut host,
                            tail_params,
                            std::slice::from_ref(target_spec),
                            alpha,
                            lora_dtype,
                        )?;
                    }
                }
            }
        }
        let hidden = norm_out.forward(hidden, embedded, temb)?;
        let hidden = proj_out.forward(&hidden)?;
        self.unpatchify(&hidden, pe.0, pe.1, pe.2)
    }

    /// Execute one streamed DiT block (`state = [hidden, encoder, embedded, temb]`), installing
    /// block-local LoRA factors and threading `encoder` for exact conditioner gradients (`SW-7433`).
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_train_block(
        index: usize,
        blk: &mut Block,
        state: &[Array],
        rope: (&Array, &Array),
        locals: &[String],
        block_params: &LoraParams,
        alpha: f32,
    ) -> Result<Vec<Array>> {
        let dt = state[0].dtype();
        for local in locals {
            let ak = format!("blocks.{index}.{local}.lora_a");
            let bk = format!("blocks.{index}.{local}.lora_b");
            let a = block_params
                .get(ak.as_str())
                .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {ak}")))?
                .t()
                .as_dtype(dt)?;
            let rank = a.shape()[1] as f32;
            let bmat = block_params
                .get(bk.as_str())
                .ok_or_else(|| mlx_gen::Error::Msg(format!("LoRA param missing: {bk}")))?
                .t()
                .multiply(Array::from_slice(&[alpha / rank], &[1]))?
                .as_dtype(dt)?;
            let segs: Vec<&str> = local.split('.').collect();
            blk.adaptable_mut(&segs)
                .ok_or_else(|| {
                    mlx_gen::Error::Msg(format!("streamed LoRA target not found: {local}"))
                })?
                .set_training_adapters(vec![Adapter::Lora {
                    a,
                    b: bmat,
                    scale: 1.0,
                }]);
        }
        let out = blk.forward(
            &state[0],
            &state[1],
            &state[2],
            &state[3],
            rope,
            mlx_gen::attention::AttentionPlan::UNBOUNDED,
        )?;
        Ok(vec![
            out,
            state[1].clone(),
            state[2].clone(),
            state[3].clone(),
        ])
    }

    /// Test-only sibling of `forward_with_main_checkpointed`
    /// that deliberately CAPTURES `encoder` instead of threading it — the sc-10522 inert-conditioner
    /// bug. Used only by the grad-parity mutation test to prove the conditioner factors receive zero
    /// gradient on the wrong path (so the correct path's non-zero conditioner grads are meaningful).
    #[cfg(all(test, feature = "training"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_main_checkpointed_encoder_captured(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        params: &LoraParams,
        block_local_targets: &[Vec<String>],
        alpha: f32,
    ) -> Result<Array> {
        self.checkpointed_impl(
            latents,
            sigma,
            encoder,
            dtype,
            params,
            block_local_targets,
            alpha,
            false,
        )
    }

    /// Test hook (sc-10524 stage-4 golden): the raw hidden state after `num_blocks` transformer blocks
    /// (**pre** `norm_out` / `proj_out` / unpatchify), shape `[B, seq, hidden]`. `None` runs all blocks.
    /// Lets the parity golden localize a drift to a single block vs. the full 28-block stack.
    #[doc(hidden)]
    pub fn forward_hidden(
        &self,
        latents: &Array,
        sigma: &Array,
        encoder: &Array,
        dtype: Dtype,
        num_blocks: Option<usize>,
    ) -> Result<Array> {
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        Ok(self
            .run_blocks(
                latents,
                sigma,
                encoder,
                dtype,
                num_blocks,
                mlx_gen::attention::AttentionPlan::UNBOUNDED,
                None,
                None,
            )?
            .0)
    }
}

// ---- LoRA/LoKr adapter surface (sc-10521) --------------------------------------------------------
//
// The official Anima LoRAs address DiT modules by their **original Cosmos** names (the same names the
// checkpoint uses — `self_attn`/`cross_attn`, `q_proj`/`k_proj`/`v_proj`/`output_proj`,
// `mlp.layer1`/`mlp.layer2`, and the three `adaln_modulation_{self_attn,cross_attn,mlp}.{1,2}` down/up
// pairs), under the ComfyUI `diffusion_model.` prefix (stripped by the loader). Every projection is an
// `AdaptableLinear`, so the host is just a dotted-path → `&mut AdaptableLinear` router. The three
// adaLN-modulation `.1`/`.2` pairs ARE LoRA targets (adaln_lora_dim 256) — easy to miss (16 of a
// block's targets, 6 of which are adaLN), so they are routed here explicitly.

impl AdaptableHost for Attention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["q_proj"] => self.qkv.part_mut(QkvPart::Q),
            ["k_proj"] => self.qkv.part_mut(QkvPart::K),
            ["v_proj"] => self.qkv.part_mut(QkvPart::V),
            ["output_proj"] => Some(&mut self.to_out),
            _ => None,
        }
    }

    /// The PROBE half (SC-18319) — q/k/v answer from [`Qkv::part_facts`], which reads the packed
    /// representation instead of dismantling it. `block_stream.rs`'s adapter capture walks EVERY
    /// path on EVERY resident block, so without this a load-time capture would unfuse the whole
    /// stack.
    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        match path {
            ["q_proj"] => Some(self.qkv.part_facts(QkvPart::Q)),
            ["k_proj"] => Some(self.qkv.part_facts(QkvPart::K)),
            ["v_proj"] => Some(self.qkv.part_facts(QkvPart::V)),
            _ => self.adaptable_mut(path).map(|l| LinearFacts::of(l)),
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["q_proj", "k_proj", "v_proj", "output_proj"]
            .into_iter()
            .map(String::from)
            .collect()
    }
}

impl AdaptableHost for FeedForward {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["layer1"] => Some(self.0.linear1_mut()),
            ["layer2"] => Some(self.0.linear2_mut()),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["layer1", "layer2"].into_iter().map(String::from).collect()
    }
}

/// The adaLN-modulation `SiLU → linear_1 → linear_2` down/up pair is addressed by the trained files as
/// `‹adaln_modulation_*›.1` / `.2` — both LoRA targets (the `.2` up-projection's out_features is
/// `adaln_lora_dim`·… , confirming these pairs really are adapted). Shared by [`AdaLayerNormZero`]
/// (blocks) and [`AdaLayerNorm`] (final layer) via their identical `linear_1`/`linear_2` fields.
impl AdaptableHost for AdaLayerNormZero {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["1"] => Some(&mut self.linear_1),
            ["2"] => Some(&mut self.linear_2),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["1", "2"].into_iter().map(String::from).collect()
    }
}

impl AdaptableHost for AdaLayerNorm {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["1"] => Some(&mut self.linear_1),
            ["2"] => Some(&mut self.linear_2),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["1", "2"].into_iter().map(String::from).collect()
    }
}

/// Pure names used by BOTH the real block host and configured-overlay header normalization.
pub(crate) fn adapter_block_paths() -> Vec<String> {
    let mut out = Vec::new();
    for attention in ["self_attn", "cross_attn"] {
        for projection in ["q_proj", "k_proj", "v_proj", "output_proj"] {
            out.push(format!("{attention}.{projection}"));
        }
    }
    for projection in ["layer1", "layer2"] {
        out.push(format!("mlp.{projection}"));
    }
    for norm in ["self_attn", "cross_attn", "mlp"] {
        for projection in [1, 2] {
            out.push(format!("adaln_modulation_{norm}.{projection}"));
        }
    }
    out
}

#[derive(Clone, Copy)]
enum GlobalAdapterTarget {
    Patch,
    Time1,
    Time2,
    Norm1,
    Norm2,
    Output,
}
const GLOBAL_ADAPTER_TARGETS: [(&str, GlobalAdapterTarget); 6] = [
    ("x_embedder.proj.1", GlobalAdapterTarget::Patch),
    ("t_embedder.1.linear_1", GlobalAdapterTarget::Time1),
    ("t_embedder.1.linear_2", GlobalAdapterTarget::Time2),
    ("final_layer.adaln_modulation.1", GlobalAdapterTarget::Norm1),
    ("final_layer.adaln_modulation.2", GlobalAdapterTarget::Norm2),
    ("final_layer.linear", GlobalAdapterTarget::Output),
];

pub(crate) fn adapter_target_paths(blocks: usize, include_globals: bool) -> Vec<String> {
    let mut out = Vec::new();
    for index in 0..blocks {
        out.extend(
            adapter_block_paths()
                .into_iter()
                .map(|path| format!("blocks.{index}.{path}")),
        );
    }
    if include_globals {
        out.extend(
            GLOBAL_ADAPTER_TARGETS
                .iter()
                .map(|(path, _)| (*path).to_owned()),
        );
    }
    out
}

impl AdaptableHost for Block {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["self_attn", rest @ ..] => self.attn1.adaptable_mut(rest),
            ["cross_attn", rest @ ..] => self.attn2.adaptable_mut(rest),
            ["mlp", rest @ ..] => self.ff.adaptable_mut(rest),
            ["adaln_modulation_self_attn", rest @ ..] => self.norm1.adaptable_mut(rest),
            ["adaln_modulation_cross_attn", rest @ ..] => self.norm2.adaptable_mut(rest),
            ["adaln_modulation_mlp", rest @ ..] => self.norm3.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        adapter_block_paths()
    }
}

/// The Cosmos DiT adapter host: `blocks.N.*` route into the per-block leaves (the 448 = 28×16 target
/// surface the official LoRAs address); the DiT globals (`x_embedder.proj.1`, `t_embedder.1.linear_*`,
/// `final_layer.*`) are routable too, though the shipped Anima LoRAs never target them. Only the
/// block targets are enumerated for the kohya table (matching Z-Image's convention — globals stay
/// reachable via the dotted diffusers/peft form, which is all the real files use).
impl AdaptableHost for CosmosDiT {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        if let ["blocks", n, rest @ ..] = path {
            return self
                .blocks
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest);
        }
        let name = path.join(".");
        let target = GLOBAL_ADAPTER_TARGETS
            .iter()
            .find(|(path, _)| *path == name)?
            .1;
        Some(match target {
            GlobalAdapterTarget::Patch => &mut self.patch_embed,
            GlobalAdapterTarget::Time1 => &mut self.time_embed.linear_1,
            GlobalAdapterTarget::Time2 => &mut self.time_embed.linear_2,
            GlobalAdapterTarget::Norm1 => &mut self.norm_out.linear_1,
            GlobalAdapterTarget::Norm2 => &mut self.norm_out.linear_2,
            GlobalAdapterTarget::Output => &mut self.proj_out,
        })
    }

    fn adaptable_paths(&self) -> Vec<String> {
        adapter_target_paths(self.blocks.len(), false)
    }
}

// -------------------------------------------------------------------------------------------------
// Test-only structural constructor
// -------------------------------------------------------------------------------------------------

/// Build the full DiT module tree with **placeholder** (1×1) weights so the target-enumeration guard
/// (sc-10522) can exercise the real [`AdaptableHost::adaptable_paths`] surface without the licensed
/// checkpoint or any Metal compute — enumeration only walks the module tree; no placeholder tensor is
/// ever evaluated.
#[cfg(all(test, feature = "training"))]
mod structural {
    use super::*;

    fn ph_lin() -> AdaptableLinear {
        AdaptableLinear::dense(Array::from_slice(&[0.0f32], &[1, 1]), None)
    }
    fn ph_norm() -> Array {
        Array::from_slice(&[1.0f32], &[1])
    }

    impl CosmosDiT {
        /// A weight-free DiT with `cfg.num_layers` structurally-complete blocks (28 for Anima),
        /// for the path-enumeration guard. Placeholder tensors only; nothing is evaluated.
        pub(crate) fn structural(cfg: DitConfig) -> Self {
            let heads = cfg.num_attention_heads as i32;
            let head_dim = cfg.attention_head_dim as i32;
            let attn = |self_attention: bool| Attention {
                qkv: if self_attention {
                    Qkv::self_attn(ph_lin(), ph_lin(), ph_lin())
                } else {
                    Qkv::cross_attn(ph_lin(), ph_lin(), ph_lin())
                },
                to_out: ph_lin(),
                norm_q: ph_norm(),
                norm_k: ph_norm(),
                heads,
                head_dim,
                scale: 1.0,
                ckpt_sdpa: false,
            };
            let adaln0 = || AdaLayerNormZero {
                linear_1: ph_lin(),
                linear_2: ph_lin(),
            };
            let blocks = (0..cfg.num_layers)
                .map(|_| Block {
                    norm1: adaln0(),
                    attn1: attn(true),
                    norm2: adaln0(),
                    attn2: attn(false),
                    norm3: adaln0(),
                    ff: FeedForward(SharedFeedForward::new(
                        ph_lin(),
                        ph_lin(),
                        ActivationKind::GeluExact,
                    )),
                })
                .collect();
            Self {
                patch_embed: ph_lin(),
                time_embed: TimeEmbed {
                    linear_1: ph_lin(),
                    linear_2: ph_lin(),
                    norm: ph_norm(),
                    hidden: cfg.hidden_size(),
                },
                blocks,
                block_stream: None,
                dit_prefix: "net".to_string(),
                norm_out: AdaLayerNorm {
                    linear_1: ph_lin(),
                    linear_2: ph_lin(),
                    hidden: cfg.hidden_size() as i32,
                },
                proj_out: ph_lin(),
                cfg,
                rope: CosmosRopeCache::default(),
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Test-only SYNTHETIC constructor — real (small) random weights, evaluable on Metal (sc-10576)
// -------------------------------------------------------------------------------------------------

/// Build a dimension-parametric DiT with real, small random weights so the grad-parity test
/// (sc-10576) can run a checkpointed vs. dense forward+backward on Metal without the licensed 2B
/// checkpoint. Every module shape is derived from `cfg`, so a tiny `cfg` (few heads, 2 blocks) yields
/// a cheap-but-structurally-faithful model whose block loop, cross-attention into `encoder`, and full
/// adapter surface (16 targets/block) match the real DiT exactly.
#[cfg(test)]
pub(crate) mod synthetic {
    use super::*;
    use mlx_rs::random;

    /// A deterministic per-tensor RNG: each `lin`/`norm` call advances the seed so every weight is
    /// distinct but reproducible. Weights are scaled down (0.05) so a 2-block forward stays finite.
    pub(crate) struct Rng(pub u64);

    impl Rng {
        fn lin(&mut self, out: i32, in_f: i32) -> AdaptableLinear {
            self.0 = self.0.wrapping_add(1);
            let key = random::key(self.0).unwrap();
            let w = random::normal::<f32>(&[out, in_f], None, None, Some(&key)).unwrap();
            let w = multiply(&w, Array::from_slice(&[0.05f32], &[1])).unwrap();
            AdaptableLinear::dense(w, None)
        }

        /// RMSNorm scale ≈ 1 (a fresh net's norm weights), so `rms_norm` doesn't zero the stream.
        fn norm(&mut self, d: i32) -> Array {
            Array::ones::<f32>(&[d]).unwrap()
        }

        fn attn(
            &mut self,
            heads: i32,
            head_dim: i32,
            q_in: i32,
            kv_in: i32,
            self_attention: bool,
        ) -> Attention {
            let inner = heads * head_dim;
            let (q, k, v) = (
                self.lin(inner, q_in),
                self.lin(inner, kv_in),
                self.lin(inner, kv_in),
            );
            Attention {
                qkv: if self_attention {
                    Qkv::self_attn(q, k, v)
                } else {
                    Qkv::cross_attn(q, k, v)
                },
                to_out: self.lin(q_in, inner),
                norm_q: self.norm(head_dim),
                norm_k: self.norm(head_dim),
                heads,
                head_dim,
                scale: (head_dim as f32).powf(-0.5),
                ckpt_sdpa: false,
            }
        }

        fn adaln0(&mut self, h: i32, adaln: i32) -> AdaLayerNormZero {
            AdaLayerNormZero {
                linear_1: self.lin(adaln, h),     // h -> adaln_inner
                linear_2: self.lin(3 * h, adaln), // adaln_inner -> 3·hidden (shift|scale|gate)
            }
        }
    }

    impl CosmosDiT {
        /// A synthetic DiT with real random weights (see module docs). `cfg` sets every dim; use a
        /// tiny `cfg` for a Metal-cheap grad-parity model.
        pub(crate) fn synthetic(cfg: DitConfig, seed: u64) -> Self {
            let h = cfg.hidden_size() as i32;
            let heads = cfg.num_attention_heads as i32;
            let head_dim = cfg.attention_head_dim as i32;
            let (pt, ph, pw) = cfg.patch_size;
            let (pt, ph, pw) = (pt as i32, ph as i32, pw as i32);
            let patch_in = cfg.patch_in_channels() as i32 * pt * ph * pw;
            let patch_out = pt * ph * pw * cfg.out_channels as i32;
            let text = cfg.text_embed_dim as i32;
            let adaln = cfg.adaln_lora_dim as i32;
            let ff = (cfg.mlp_ratio * h as f32).round() as i32;

            let mut r = Rng(seed);
            let blocks = (0..cfg.num_layers)
                .map(|_| Block {
                    norm1: r.adaln0(h, adaln),
                    attn1: r.attn(heads, head_dim, h, h, true), // self-attn: kv from hidden
                    norm2: r.adaln0(h, adaln),
                    // cross-attn: kv from encoder (text_dim)
                    attn2: r.attn(heads, head_dim, h, text, false),
                    norm3: r.adaln0(h, adaln),
                    ff: FeedForward(SharedFeedForward::new(
                        r.lin(ff, h),
                        r.lin(h, ff),
                        ActivationKind::GeluExact,
                    )),
                })
                .collect();
            Self {
                patch_embed: r.lin(h, patch_in),
                time_embed: TimeEmbed {
                    linear_1: r.lin(h, h),     // sincos[hidden] -> hidden
                    linear_2: r.lin(3 * h, h), // -> temb[3·hidden]
                    norm: r.norm(h),
                    hidden: cfg.hidden_size(),
                },
                blocks,
                block_stream: None,
                dit_prefix: "net".to_string(),
                norm_out: AdaLayerNorm {
                    linear_1: r.lin(adaln, h),
                    linear_2: r.lin(2 * h, adaln), // shift|scale (2·hidden)
                    hidden: h,
                },
                proj_out: r.lin(patch_out, h),
                cfg,
                rope: CosmosRopeCache::default(),
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Ladder rung 3 — bounded attention, weight-free (SC-15524)
// -------------------------------------------------------------------------------------------------

/// The MLX twin of `mlx_gen_z_image`'s `tests/attention_budget_dit.rs`, on the synthetic DiT so it
/// runs in ordinary CI rather than only on a Mac holding the licensed 4.18 GB checkpoint.
///
/// ## Why a tripped cancel flag is the assertion
///
/// An equivalence check alone — "chunked output == unbounded output" — is a **false green**: it
/// passes trivially if the plan never reaches an attention, or if the budget never chunks. Deleting
/// the whole rung leaves it green, and that is exactly the hole this module closes.
///
/// So each equivalence check is paired with a plan whose cancel flag is **already tripped**. Between
/// chunks, [`mlx_gen::attention::sdpa_budgeted_bhsd`] consults that flag and returns
/// [`mlx_gen::Error::Canceled`]; the unbounded fast path has no chunk boundary and never looks at
/// it. A forward that returns `Ok` under a tripped-cancel *chunking* plan therefore proves one of:
/// the plan was dropped somewhere in the call chain, or the budget did not chunk.
///
/// ## Why two budgets rather than one
///
/// Every Anima block runs **two** attentions — self-attn over the image tokens and cross-attn into
/// the conditioner output — and `Block::forward` hands the same plan to both. One tripped-cancel
/// case cannot distinguish "the plan reached both" from "the plan reached whichever one runs first".
/// The budget is a score-element cap, and the two attentions have different key lengths, so a budget
/// can be sized to chunk exactly one of them: with 2 heads, `Sq = 16` image tokens and an encoder of
/// `Sk` tokens, self-attn chunks iff `budget < 2·16·16 = 512` and cross-attn iff `budget < 2·16·Sk`.
/// A short encoder (`Sk = 4`) isolates the self-attn; a long one (`Sk = 64`) isolates the cross.
#[cfg(test)]
mod bounded_attention_tests {
    use super::*;
    use mlx_gen::attention::{AttentionBudget, AttentionPlan};
    use mlx_gen::testing::peak_rel_host;
    use mlx_gen::{CancelFlag, Error};
    use mlx_rs::random;

    /// 2 heads × 8 = hidden 16, 2 blocks. `max_size` is post-`patch_size` (1,2,2), so an 8×8 latent
    /// grid patchifies to 4×4 = **16 image tokens** — the `Sq` both attentions see.
    fn cfg() -> DitConfig {
        DitConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 8,
            num_layers: 2,
            mlp_ratio: 2.0,
            text_embed_dim: 16,
            adaln_lora_dim: 8,
            max_size: (4, 16, 16),
            patch_size: (1, 2, 2),
            rope_scale: (1.0, 4.0, 4.0),
            concat_padding_mask: true,
        }
    }

    const IMAGE_TOKENS: i32 = 16;
    const HEADS: u64 = 2;

    /// `[1, C, 1, 8, 8]` latents, a `[1]` sigma and a `[1, encoder_tokens, 16]` conditioner output.
    fn inputs(cfg: &DitConfig, encoder_tokens: i32) -> (Array, Array, Array) {
        let key = random::key(7).unwrap();
        let latents = random::normal::<f32>(
            &[1, cfg.in_channels as i32, 1, 8, 8][..],
            None,
            None,
            Some(&key),
        )
        .unwrap();
        let sigma = Array::from_slice(&[0.7f32], &[1]);
        let key = random::key(9).unwrap();
        let encoder = random::normal::<f32>(
            &[1, encoder_tokens, cfg.text_embed_dim as i32][..],
            None,
            None,
            Some(&key),
        )
        .unwrap();
        (latents, sigma, encoder)
    }

    /// The largest budget that still chunks a `[1, HEADS, IMAGE_TOKENS, D] × [.., sk, D]` call is
    /// `HEADS · sk · (IMAGE_TOKENS - 1)`; one element above `HEADS · sk · IMAGE_TOKENS` never does.
    /// Derived rather than hardcoded so a config change cannot silently turn a chunking case into a
    /// single-call one and leave the tripped-cancel assertion unreachable.
    fn chunks_at(sk: i32) -> u64 {
        HEADS * sk as u64 * (IMAGE_TOKENS as u64 - 1)
    }
    fn single_call_at(sk: i32) -> u64 {
        HEADS * sk as u64 * IMAGE_TOKENS as u64
    }

    /// Chunking changes the query GEMM's `M` dimension, so the two forwards are tolerance-equivalent
    /// rather than bit-identical (the same 1e-3 bound the sibling families use over a whole forward).
    const TOLERANCE: f32 = 1e-3;

    /// The plan reaches BOTH DiT attentions, and it really chunks at each of them.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_attention_plan_reaches_both_dit_attentions_and_chunks() {
        let cfg = cfg();
        let model = CosmosDiT::synthetic(cfg, 11);
        let cancel = CancelFlag::default();
        cancel.cancel();

        for (label, encoder_tokens, budget) in [
            // A short encoder: cross-attn already fits, so ONLY the self-attn can chunk. An abort
            // therefore proves the plan reached the self-attention.
            ("self-attn", 4, chunks_at(IMAGE_TOKENS)),
            // A long encoder: the budget is above the self-attn's whole score matrix, so only the
            // cross-attn chunks. An abort proves the plan reached the cross-attention.
            ("cross-attn", 64, single_call_at(IMAGE_TOKENS)),
        ] {
            let (latents, sigma, encoder) = inputs(&cfg, encoder_tokens);
            // The isolation this case claims, asserted rather than assumed: exactly one of the two
            // attentions is over its budget at this (budget, encoder) pair.
            let self_chunks = budget < single_call_at(IMAGE_TOKENS);
            let cross_chunks = budget < single_call_at(encoder_tokens);
            assert!(
                self_chunks ^ cross_chunks,
                "{label}: the budget must isolate ONE attention (self={self_chunks}, \
                 cross={cross_chunks}), else an abort cannot attribute the plan to it"
            );

            let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(budget, true))
                .with_cancel(&cancel);
            match model.forward_bounded(&latents, &sigma, &encoder, Dtype::Float32, plan, None) {
                Err(Error::Canceled) => {}
                other => panic!(
                    "{label}: a tripped cancel under a plan that chunks the {label} must abort the \
                     forward between chunks — got {:?}. Either the plan is not threaded to that \
                     attention, or the budget did not chunk there, which would make rung 3 \
                     unfalsifiable on this route.",
                    other.map(|v| v.shape().to_vec())
                ),
            }

            // ...and the unbounded fast path has no chunk boundary, so the same tripped flag cannot
            // affect it. This is what makes the abort above attributable to CHUNKING.
            let plan = AttentionPlan::UNBOUNDED.with_cancel(&cancel);
            assert!(
                model
                    .forward_bounded(&latents, &sigma, &encoder, Dtype::Float32, plan, None)
                    .is_ok(),
                "{label}: a tripped cancel must not affect the unbounded (default) forward"
            );
        }
        #[cfg(target_os = "macos")]
        crate::test_metal_guard::record_model_inference_device();
        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::bounded_attention_tests::the_attention_plan_reaches_both_dit_attentions_and_chunks");
    }

    /// Bounded attention is a memory-shape choice, not a numeric one: a plan that chunks BOTH
    /// attentions must reproduce the unbounded velocity, and the default `forward` must be
    /// **exactly** the explicitly-unbounded one.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_chunked_forward_matches_the_unbounded_forward() {
        let cfg = cfg();
        let model = CosmosDiT::synthetic(cfg, 11);
        let encoder_tokens = 16;
        let (latents, sigma, encoder) = inputs(&cfg, encoder_tokens);

        // Under the smaller of the two ceilings, both attentions chunk.
        let budget = chunks_at(IMAGE_TOKENS).min(chunks_at(encoder_tokens));
        assert!(budget < single_call_at(IMAGE_TOKENS) && budget < single_call_at(encoder_tokens));
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(budget, true));

        let unbounded = model
            .forward(&latents, &sigma, &encoder, Dtype::Float32)
            .unwrap();
        let chunked = model
            .forward_bounded(&latents, &sigma, &encoder, Dtype::Float32, plan, None)
            .unwrap();
        assert_eq!(chunked.shape(), unbounded.shape(), "output shape");
        let delta = peak_rel_host(&chunked, &unbounded, Some(1e-12));
        assert!(
            delta < TOLERANCE,
            "bounded attention changed the DiT velocity: peak-relative delta {delta:e}"
        );

        // The historical path is untouched: `forward` and an explicitly UNBOUNDED `forward_bounded`
        // agree EXACTLY, not within a tolerance.
        let explicit = model
            .forward_bounded(
                &latents,
                &sigma,
                &encoder,
                Dtype::Float32,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        assert_eq!(peak_rel_host(&unbounded, &explicit, Some(1e-12)), 0.0);
        #[cfg(target_os = "macos")]
        crate::test_metal_guard::record_model_inference_device();
        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::bounded_attention_tests::the_chunked_forward_matches_the_unbounded_forward");
    }
}
