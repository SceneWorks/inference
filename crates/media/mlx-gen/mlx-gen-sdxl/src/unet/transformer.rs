//! UNet spatial transformer: `Transformer2D` (GroupNorm → linear `proj_in` → N `TransformerBlock`s
//! → linear `proj_out`, residual) and its `TransformerBlock` (self-attn → cross-attn → GEGLU FFN).
//! Port of the vendored `unet.Transformer2D` / `TransformerBlock`. SDXL uses linear `proj_in/out`
//! (`use_linear_projection`), no attention masks, and exact `gelu` in the GEGLU. NHWC I/O.

use mlx_rs::fast::layer_norm;
use mlx_rs::ops::{add, multiply};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::array::scalar;
use mlx_gen::attention::{sdpa_budgeted_bhsd, AttentionOp, AttnMask};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::nn::{gelu_exact, group_norm};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::plan::SdxlForwardPlan;

// Test-only borrowed operand-argument log; no Array, payload, registry or owner retention.
#[cfg(test)]
type ProjectionOperandRecord = (String, Vec<i32>, Dtype, u64);
#[cfg(test)]
thread_local! {
    pub(super) static PROJECTION_OPERAND_LOG: std::cell::RefCell<Option<Vec<ProjectionOperandRecord>>> = const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
pub(crate) fn with_projection_operands_for_test<T>(
    body: impl FnOnce() -> T,
) -> (T, Vec<ProjectionOperandRecord>) {
    struct Restore(Option<Vec<ProjectionOperandRecord>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROJECTION_OPERAND_LOG.with(|log| {
                log.replace(self.0.take());
            });
        }
    }
    let restore = Restore(PROJECTION_OPERAND_LOG.with(|log| log.replace(Some(Vec::new()))));
    let result = body();
    let records = PROJECTION_OPERAND_LOG
        .with(|log| log.replace(None))
        .unwrap();
    drop(restore);
    (result, records)
}

const GN_GROUPS: i32 = 32;
const GN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

/// Multi-head attention as the vendored `nn.MultiHeadAttention`: q/k/v projections without bias,
/// output projection with bias, no mask. Used for both self-attention (context = `x`) and
/// cross-attention (context = the text `memory`).
#[derive(Clone)]
struct AttentionMHA {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    out: AdaptableLinear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    /// IP-Adapter decoupled cross-attention (sc-3059): extra bias-free K/V projections for the image
    /// tokens, installed only on the cross-attention (`attn2`) modules. When present and IP tokens
    /// are supplied, `o += scale · sdpa(q, to_k_ip(ip), to_v_ip(ip))` before the output projection
    /// (ref diffusers `IPAdapterAttnProcessor2_0`). The token source is the caller's (ViT-H→Resampler
    /// here; an ArcFace Resampler for InstantID sc-3113) — this is just the injection primitive.
    to_k_ip: Option<AdaptableLinear>,
    to_v_ip: Option<AdaptableLinear>,
    /// sc-4941 — run the SDPA segment inside an `mlx::checkpoint` so its backward recomputes the
    /// decomposed attention (MLX has no fused SDPA backward) instead of retaining the `[heads,s,s]`
    /// probability matrix. Training-only knob (opt-in via the U-Net's `set_sdpa_checkpoint`); for
    /// SDXL the seq² term is small (64²/32² grids), so this is gated behind `gradient_checkpointing`
    /// rather than always-on. Grads are bit-identical. Default off (inference unaffected).
    ckpt_sdpa: bool,
}

impl AttentionMHA {
    fn pricing_facts(&self) -> super::pricing::AttentionFacts {
        use crate::quantum::LinearWork;
        super::pricing::AttentionFacts {
            q: LinearWork::of(&self.q),
            k: LinearWork::of(&self.k),
            v: LinearWork::of(&self.v),
            out: LinearWork::of(&self.out),
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            to_k_ip: self.to_k_ip.as_ref().map(LinearWork::of),
            to_v_ip: self.to_v_ip.as_ref().map(LinearWork::of),
        }
    }

    fn from_weights(w: &Weights, prefix: &str, model_dims: i32, num_heads: i32) -> Result<Self> {
        // Packed-detect (sc-8746): q/k/v (bias-free) + to_out.0 (biased) are all quantized in
        // [`Self::quantize`], so `crate::quant::lin` loads their packed triple or the dense weight.
        let no_bias = |n: &str| crate::quant::lin(w, &format!("{prefix}.{n}"), false);
        let head_dim = model_dims / num_heads;
        Ok(Self {
            q: no_bias("to_q")?,
            k: no_bias("to_k")?,
            v: no_bias("to_v")?,
            out: crate::quant::lin(w, &format!("{prefix}.to_out.0"), true)?,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            to_k_ip: None,
            to_v_ip: None,
            ckpt_sdpa: false,
        })
    }

    /// Toggle SDPA-segment gradient checkpointing (sc-4941). Training-only — see `ckpt_sdpa`.
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.ckpt_sdpa = on;
    }

    /// Cast the attention projections (and any IP K/V) to `dtype` (sc-4941 bf16 training).
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for lin in [&mut self.q, &mut self.k, &mut self.v, &mut self.out] {
            lin.cast_weights(dtype)?;
        }
        for lin in [&mut self.to_k_ip, &mut self.to_v_ip].into_iter().flatten() {
            lin.cast_weights(dtype)?;
        }
        Ok(())
    }

    #[cfg(feature = "training")]
    fn weight_elems(&self) -> u64 {
        let mut total = [&self.q, &self.k, &self.v, &self.out]
            .into_iter()
            .map(super::linear_elems)
            .fold(0u64, u64::saturating_add);
        for lin in [&self.to_k_ip, &self.to_v_ip].into_iter().flatten() {
            total = total.saturating_add(super::linear_elems(lin));
        }
        total
    }

    fn quantize_using(
        &mut self,
        prefix: &str,
        bits: i32,
        visit: &mut crate::quant::QuantizeLinear<'_>,
    ) -> Result<()> {
        for (name, lin) in [
            ("to_q", &mut self.q),
            ("to_k", &mut self.k),
            ("to_v", &mut self.v),
            ("to_out.0", &mut self.out),
        ] {
            visit(&crate::quant::child_path(prefix, name), lin, bits)?;
        }
        for (name, lin) in [
            ("to_k_ip", &mut self.to_k_ip),
            ("to_v_ip", &mut self.to_v_ip),
        ] {
            if let Some(lin) = lin {
                visit(&crate::quant::child_path(prefix, name), lin, bits)?;
            }
        }
        Ok(())
    }

    fn materialize_weights(&self) -> Result<()> {
        for linear in [&self.q, &self.k, &self.v, &self.out] {
            linear.materialize_weights()?;
        }
        for linear in [&self.to_k_ip, &self.to_v_ip].into_iter().flatten() {
            linear.materialize_weights()?;
        }
        Ok(())
    }

    /// `x`: `[B, L, D]` (queries); `context`: `[B, S, Dctx]` (keys/values; == `x` for self-attn).
    /// Fused `scaled_dot_product_attention` (mathematically the reference's `nn.MultiHeadAttention`;
    /// an explicit softmax matmul was tried and gave no measurable parity gain at large e2e cost).
    /// The four LoRA-targetable attention projections, by diffusers leaf name (the `.to_out.0`
    /// dot is the GEGLU-style indexed leaf the kohya flattener turns into `to_out_0`).
    fn append_lora_target_paths(prefix: &str, out: &mut Vec<String>) {
        for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
            out.push(format!("{prefix}.{leaf}"));
        }
    }

    /// The single attention entry point. There is deliberately no un-planned wrapper: rung 3 must
    /// reach BOTH attentions of every block, and a convenience `forward` that dropped the plan is
    /// exactly how a bounded rung silently stops being bounded on one of its two call sites.
    ///
    /// Runs `sdpa(q, k, v)` and, when `ip = Some((tokens, scale))` and this module has IP
    /// projections installed, the decoupled branch
    /// `o += scale · sdpa(q, to_k_ip(tokens), to_v_ip(tokens))` sharing the query `q`, before the
    /// output projection.
    ///
    /// `plan` carries ladder rung 3 (SC-15525). Both attention calls route through
    /// [`sdpa_budgeted_bhsd`], which is **exactly** the previous single
    /// [`scaled_dot_product_attention`] call whenever the budget leaves the whole call in bounds —
    /// including for the default [`AttentionPlan::UNBOUNDED`](mlx_gen::attention::AttentionPlan::UNBOUNDED),
    /// where it takes a documented fast path. Precision, `scale`, dtypes and k/v are untouched, so
    /// the schedule, the seed and the output contract cannot move.
    ///
    /// The training SDPA-checkpoint branch is deliberately left on the raw kernel: rung 3's saving
    /// on MLX comes from `AttentionBudget::eval_per_chunk`, and `eval` is invalid inside an autograd
    /// trace. The two are mutually exclusive by construction rather than by a runtime guard, because
    /// the trainers never build a bounded plan.
    ///
    /// `nag` binds Normalized Attention Guidance to a TEXT cross-attention: the keys and values are
    /// the positive memory followed by the negative text, the query is computed once, and the shared
    /// [`mlx_gen::nag::attend`] op guides the latent rows. The IP-Adapter branch is added afterwards
    /// from the same query, unguided. Self-attention always passes `None`.
    fn forward_ip(
        &self,
        x: &Array,
        context: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
        nag: Option<crate::plan::SdxlNag<'_>>,
    ) -> Result<Array> {
        let (b, l) = (x.shape()[0], x.shape()[1]);
        let s = context.shape()[1];
        let to_heads = |a: Array, n: i32| -> Result<Array> {
            Ok(a.reshape(&[b, n, self.num_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = to_heads(self.q.forward(x)?, l)?;
        let mut o = if let Some(nag) = nag {
            if plan.cfg_row.is_some() {
                return Err(Error::Msg(
                    "sdxl NAG: the text cross-attention runs with CFG off, never on a CFG half"
                        .into(),
                ));
            }
            let negative = nag.negative_rows(b)?.as_dtype(context.dtype())?;
            let n = negative.shape()[1];
            let text = mlx_rs::ops::concatenate_axis(&[context, &negative], 1)?;
            let k = to_heads(self.k.forward(&text)?, s + n)?;
            let v = to_heads(self.v.forward(&text)?, s + n)?;
            let layout =
                mlx_gen::gen_core::nag::NagLayout::cross(l as usize, s as usize, n as usize)?;
            mlx_gen::nag::attend(
                mlx_gen::attention::AttnInputs::new(&q, &k, &v).with_nag(
                    mlx_gen::gen_core::nag::AttnNag {
                        layout: &layout,
                        config: nag.config,
                    },
                ),
                mlx_gen::attention::AttnPolicy::dense()
                    .with_plan(plan.attention)
                    .with_scale(mlx_gen::gen_core::attention::AttnScale::Explicit(
                        self.scale,
                    )),
            )?
        } else {
            self.attend_text(&q, context, plan, &to_heads)?
        };

        // IP-Adapter decoupled cross-attention (shares the query `q`).
        if let (Some(k_ip), Some(v_ip), Some((tokens, scale))) = (&self.to_k_ip, &self.to_v_ip, ip)
        {
            let n_ip = tokens.shape()[1];
            let k_i = to_heads(plan.select_cfg_row(k_ip.forward(tokens)?, b)?, n_ip)?;
            let v_i = to_heads(plan.select_cfg_row(v_ip.forward(tokens)?, b)?, n_ip)?;
            let o_ip = sdpa_budgeted_bhsd(&q, &k_i, &v_i, self.scale, None, plan.attention)?;
            o = add(
                &o,
                &multiply(&o_ip, &scalar(scale).as_dtype(o_ip.dtype())?)?,
            )?;
        }

        let o =
            o.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, l, self.num_heads * self.head_dim])?;
        self.out.forward(&o)
    }

    /// The ordinary attention of `q` over the projected `context` (the historical
    /// [`forward_ip`](Self::forward_ip) body).
    fn attend_text(
        &self,
        q: &Array,
        context: &Array,
        plan: SdxlForwardPlan<'_>,
        to_heads: &dyn Fn(Array, i32) -> Result<Array>,
    ) -> Result<Array> {
        let b = q.shape()[0];
        let s = context.shape()[1];
        // A sequential CFG half projects the text memory at the guided pair's batch and keeps its
        // own row (sc-26268); self-attention's context is `x` itself, so it never selects.
        let k = to_heads(plan.select_cfg_row(self.k.forward(context)?, b)?, s)?;
        let v = to_heads(plan.select_cfg_row(self.v.forward(context)?, b)?, s)?;
        // 6th arg is `sinks`; `None` = standard attention. sc-4941: optionally checkpoint just the
        // SDPA so its backward recomputes the decomposed attention (q/k/v threaded as inputs, scale
        // captured) rather than retaining the seq² probability matrix. Grads stay bit-identical.
        if self.ckpt_sdpa {
            AttentionOp::attend_checkpointed(q, &k, &v, self.scale, AttnMask::None, true)
        } else {
            sdpa_budgeted_bhsd(q, &k, &v, self.scale, None, plan.attention)
        }
    }
}

/// One spatial-transformer block: pre-norm self-attn, pre-norm cross-attn to the text memory, and a
/// pre-norm GEGLU FFN (`linear1(y) * gelu(linear2(y)) → linear3`). All residual.
///
/// `pub(crate)` for ladder rung 4 (SC-16355): [`crate::residency`] rebuilds one of these from the
/// snapshot with the **same** constructor the resident stack used. A second, stream-local block
/// constructor would be a divergence hazard — two ways to build a block that can silently drift
/// apart — which is exactly what the shared-ladder epic exists to remove.
#[derive(Clone)]
pub(crate) struct TransformerBlock {
    norm1_w: Array,
    norm1_b: Array,
    norm2_w: Array,
    norm2_b: Array,
    norm3_w: Array,
    norm3_b: Array,
    attn1: AttentionMHA,
    attn2: AttentionMHA,
    /// GEGLU value half (`ff.net.0.proj` rows `[0:hidden]`).
    linear1: AdaptableLinear,
    /// GEGLU gate half (`ff.net.0.proj` rows `[hidden:2*hidden]`).
    linear2: AdaptableLinear,
    /// FFN output (`ff.net.2`).
    linear3: AdaptableLinear,
}

impl TransformerBlock {
    fn pricing_facts(&self) -> super::pricing::TransformerBlockFacts {
        use crate::quantum::LinearWork;
        super::pricing::TransformerBlockFacts {
            norm1_w: crate::quantum::activation_facts(&self.norm1_w),
            norm1_b: crate::quantum::activation_facts(&self.norm1_b),
            norm2_w: crate::quantum::activation_facts(&self.norm2_w),
            norm2_b: crate::quantum::activation_facts(&self.norm2_b),
            norm3_w: crate::quantum::activation_facts(&self.norm3_w),
            norm3_b: crate::quantum::activation_facts(&self.norm3_b),
            attn1: self.attn1.pricing_facts(),
            attn2: self.attn2.pricing_facts(),
            linear1: LinearWork::of(&self.linear1),
            linear2: LinearWork::of(&self.linear2),
            linear3: LinearWork::of(&self.linear3),
        }
    }

    pub(crate) fn from_weights(
        w: &Weights,
        prefix: &str,
        model_dims: i32,
        num_heads: i32,
    ) -> Result<Self> {
        let ff_proj = format!("{prefix}.ff.net.0.proj");
        let (linear1, linear2) = crate::quant::geglu_pair(w, &ff_proj)?;
        // FFN output (`ff.net.2`) is a plain quantized Linear.
        let linear3 = crate::quant::lin(w, &format!("{prefix}.ff.net.2"), true)?;
        let g = |n: &str| w.require(&format!("{prefix}.{n}")).cloned();
        Ok(Self {
            norm1_w: g("norm1.weight")?,
            norm1_b: g("norm1.bias")?,
            norm2_w: g("norm2.weight")?,
            norm2_b: g("norm2.bias")?,
            norm3_w: g("norm3.weight")?,
            norm3_b: g("norm3.bias")?,
            attn1: AttentionMHA::from_weights(
                w,
                &format!("{prefix}.attn1"),
                model_dims,
                num_heads,
            )?,
            attn2: AttentionMHA::from_weights(
                w,
                &format!("{prefix}.attn2"),
                model_dims,
                num_heads,
            )?,
            linear1,
            linear2,
            linear3,
        })
    }

    pub(crate) fn quantize(&mut self, bits: i32) -> Result<()> {
        self.quantize_using("", bits, &mut |_, linear, bits| {
            crate::quant::quantize_linear(linear, bits)
        })
    }

    pub(crate) fn quantize_using(
        &mut self,
        prefix: &str,
        bits: i32,
        visit: &mut crate::quant::QuantizeLinear<'_>,
    ) -> Result<()> {
        self.attn1
            .quantize_using(&crate::quant::child_path(prefix, "attn1"), bits, visit)?;
        self.attn2
            .quantize_using(&crate::quant::child_path(prefix, "attn2"), bits, visit)?;
        visit(
            &crate::quant::child_path(prefix, "ff.linear1"),
            &mut self.linear1,
            bits,
        )?;
        visit(
            &crate::quant::child_path(prefix, "ff.linear2"),
            &mut self.linear2,
            bits,
        )?;
        visit(
            &crate::quant::child_path(prefix, "ff.linear3"),
            &mut self.linear3,
            bits,
        )?;
        Ok(())
    }

    /// Every dense leaf's dtype, keyed by block-local path: the three norms and every linear's
    /// dense bias (packed or not). The rung-4 stream test compares a streamed block against its
    /// resident twin through this, so a cast that only one path applies is observable.
    #[cfg(test)]
    pub(crate) fn dense_leaf_dtypes(&mut self) -> Vec<(String, Dtype)> {
        let mut out: Vec<(String, Dtype)> = [
            ("norm1.weight", &self.norm1_w),
            ("norm1.bias", &self.norm1_b),
            ("norm2.weight", &self.norm2_w),
            ("norm2.bias", &self.norm2_b),
            ("norm3.weight", &self.norm3_w),
            ("norm3.bias", &self.norm3_b),
        ]
        .into_iter()
        .map(|(k, a)| (k.to_owned(), a.dtype()))
        .collect();
        for path in BLOCK_ADAPTER_PATHS {
            let segs: Vec<&str> = path.split('.').collect();
            let linear = self.adaptable_mut(&segs).expect("listed path resolves");
            if let Some(bias) = linear.bias() {
                out.push((format!("{path}.bias"), bias.dtype()));
            }
        }
        out
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        MlxExecPolicy::new().materialize_all([
            &self.norm1_w,
            &self.norm1_b,
            &self.norm2_w,
            &self.norm2_b,
            &self.norm3_w,
            &self.norm3_b,
        ])?;
        self.attn1.materialize_weights()?;
        self.attn2.materialize_weights()?;
        self.linear1.materialize_weights()?;
        self.linear2.materialize_weights()?;
        self.linear3.materialize_weights()
    }

    /// The **already-built** IP-Adapter K/V projections on this block's cross-attention, for rung-4
    /// replay ([`crate::residency`]).
    ///
    /// This captures the `AdaptableLinear`s rather than the raw `[hidden, cross_attention_dim]`
    /// arrays deliberately. `install_ip_adapter` runs BEFORE `unet.quantize` in
    /// `model::load_heavy`, so on a quantized tier the resident block's IP projections are *packed*;
    /// re-installing the raw arrays would give a streamed block dense IP projections against a
    /// packed base — a wrong image with no error. Cloning the built module carries whatever the
    /// resident block actually ended up holding.
    pub(crate) fn ip_projections(&self) -> Option<(AdaptableLinear, AdaptableLinear)> {
        match (&self.attn2.to_k_ip, &self.attn2.to_v_ip) {
            (Some(k), Some(v)) => Some((k.clone(), v.clone())),
            _ => None,
        }
    }

    /// Re-install captured IP-Adapter projections on a freshly materialized block (rung 4).
    pub(crate) fn set_ip_projections(&mut self, k_ip: AdaptableLinear, v_ip: AdaptableLinear) {
        self.attn2.to_k_ip = Some(k_ip);
        self.attn2.to_v_ip = Some(v_ip);
    }

    /// Whether this block's cross-attention carries IP-Adapter projections. Used by the rung-4
    /// stream to prove a streamed block is not silently missing the pair its resident twin held.
    pub(crate) fn has_ip(&self) -> bool {
        self.attn2.to_k_ip.is_some() && self.attn2.to_v_ip.is_some()
    }

    /// Toggle SDPA-segment checkpointing on both attentions (sc-4941).
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attn1.set_sdpa_checkpoint(on);
        self.attn2.set_sdpa_checkpoint(on);
    }

    /// Cast all dtype-bearing leaves (norms, attentions, GEGLU FFN) to `dtype` (sc-4941 bf16).
    fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for a in [
            &mut self.norm1_w,
            &mut self.norm1_b,
            &mut self.norm2_w,
            &mut self.norm2_b,
            &mut self.norm3_w,
            &mut self.norm3_b,
        ] {
            super::cast_array(a, dtype)?;
        }
        self.attn1.cast_weights(dtype)?;
        self.attn2.cast_weights(dtype)?;
        self.linear1.cast_weights(dtype)?;
        self.linear2.cast_weights(dtype)?;
        self.linear3.cast_weights(dtype)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn weight_elems(&self) -> u64 {
        [
            &self.norm1_w,
            &self.norm1_b,
            &self.norm2_w,
            &self.norm2_b,
            &self.norm3_w,
            &self.norm3_b,
        ]
        .into_iter()
        .map(super::array_elems)
        .fold(0u64, u64::saturating_add)
        .saturating_add(self.attn1.weight_elems())
        .saturating_add(self.attn2.weight_elems())
        .saturating_add(super::linear_elems(&self.linear1))
        .saturating_add(super::linear_elems(&self.linear2))
        .saturating_add(super::linear_elems(&self.linear3))
    }

    /// iOS quantum scratch (sc-26270) for this block over `tokens` latent tokens at the forward's
    /// own latent `batch` (one row for a sequential CFG half, two for batched CFG), cross-attending
    /// to `context_tokens` keys (text memory plus any IP tokens) projected at `context_batch` rows (a
    /// sequential CFG half projects the pair's conditioning at the pair's batch, then keeps its row
    /// — only those k/v buffers are pair-sized). Width, heads and FFN width come from the loaded
    /// block, the activation width from `x`'s dtype as the block's projections promote it
    /// ([`Self::activation_bytes`]), `query_rows` from the request's attention plan, the
    /// score handling from the running backend ([`crate::quantum::transformer_block_bytes`]).
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn quantum_scratch(
        &self,
        batch: i32,
        context_batch: i32,
        tokens: i32,
        context_tokens: i32,
        ip: bool,
        x: Dtype,
        attention: mlx_gen::attention::AttentionPlan<'_>,
    ) -> u64 {
        self.quantum_scratch_from_facts(
            super::pricing::BlockGeometry {
                batch,
                context_batch,
                tokens,
                context_tokens,
            },
            ip,
            x,
            attention,
            self.activation_dtype(x),
            crate::quantum::linear_out(&self.linear1),
        )
    }

    fn quantum_scratch_from_facts(
        &self,
        geometry: super::pricing::BlockGeometry,
        ip: bool,
        x: Dtype,
        attention: mlx_gen::attention::AttentionPlan<'_>,
        activation: Dtype,
        ff_width: u64,
    ) -> u64 {
        self.pricing_facts()
            .quantum_scratch_from_facts(geometry, ip, x, attention, activation, ff_width)
    }

    /// The dtype this block's hidden state runs at for `x`-typed input: `x`'s, promoted by the
    /// projections it runs through (a packed snapshot's BF16 scales against f16 activations make
    /// every projection output, and so the residual stream, f32 —
    /// [`crate::quantum::linear_output_dtype`]).
    #[cfg(test)]
    pub(crate) fn activation_dtype(&self, x: Dtype) -> Dtype {
        [
            &self.attn1.q,
            &self.attn1.out,
            &self.attn2.q,
            &self.linear1,
            &self.linear3,
        ]
        .iter()
        .fold(x, |d, linear| {
            Dtype::from_promoting_types(d, crate::quantum::linear_output_dtype(linear, d))
        })
    }

    /// [`Self::activation_dtype`]'s bytes per element: the activation width the block is priced at.
    #[cfg(test)]
    pub(crate) fn activation_bytes(&self, x: Dtype) -> u64 {
        crate::quantum::dtype_bytes(self.activation_dtype(x))
    }

    /// Final per-projection operands over the actual three sublayers. The residual stream and
    /// each norm/projection retain their own dtype; the activation envelope is separate.
    fn projection_work(
        &self,
        geometry: super::pricing::BlockGeometry,
        widths: super::pricing::ProjectionWidths,
        x: Dtype,
        memory: Dtype,
        ip: Option<(i32, i32, Dtype)>,
        effects: &crate::quantum::EffectScope<'_>,
    ) -> Result<(Dtype, u64)> {
        self.pricing_facts()
            .projection_work(geometry, widths, x, memory, ip, effects)
    }

    /// The cross-attention key count this block sees for `memory` (+ IP tokens when this block
    /// carries IP projections and the request supplied tokens).
    pub(crate) fn context_tokens(&self, memory: &Array, ip: Option<(&Array, f32)>) -> i32 {
        let ip_tokens = match ip {
            Some((tokens, _)) if self.has_ip() => tokens.shape()[1],
            _ => 0,
        };
        memory.shape()[1] + ip_tokens
    }

    /// Run the block. The cross-attention (`attn2`) also injects the IP-Adapter branch when `ip` is
    /// supplied (sc-3059); self-attention never gets IP. (No no-IP wrapper — callers always thread
    /// the `Option`, passing `None` when there's no IP-Adapter.)
    pub(crate) fn forward_ip(
        &self,
        x: &Array,
        memory: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
    ) -> Result<Array> {
        // Self-attention. Rung 3 reaches this one too: it is the LARGER of the two by far — its key
        // axis is the latent grid against the text memory's fixed 77, so a bounded-attention rung
        // that skipped it would bound the smaller half and report a saving it did not make.
        //
        // At 1024² that axis tops out at **4096**, not at the 128·128 = 16384 the full-resolution
        // latent would suggest: SDXL's `down_block_types[0]` is a plain `DownBlock2D` with **no**
        // attention, so the shallowest sub-stack that owns a `TransformerBlock` already runs one
        // downsample in, at 64·64. (That the level-0 entry is inert is exactly the
        // `transformer_layers_per_block[0]`-is-never-read trap SC-16355 was filed over: the config
        // carries a `1` there that nothing reads. `memory_strategy::widest_transformer_stack`
        // filters on `down_block_types` for the same reason.)
        //
        // sc-26270: on iOS each sub-layer's result is materialized before the next is built. MLX
        // keeps every encoded op's inputs alive until its command buffer completes, so one lazy
        // block graph holds the self-attention, cross-attention and FFN intermediates together;
        // these barriers bound the block quantum's peak to its widest sub-layer
        // (`quantum::transformer_block_bytes`). An eval never changes a value, and off device the
        // graph is exactly the historical one.
        let barrier = |x: &Array| -> Result<()> {
            if mlx_gen::ios_quantum::enabled() {
                MlxExecPolicy::new().materialize(x)?;
            }
            Ok(())
        };
        let y = layer_norm(x, Some(&self.norm1_w), Some(&self.norm1_b), LN_EPS)?;
        let x = add(x, &self.attn1.forward_ip(&y, &y, None, plan, None)?)?;
        barrier(&x)?;
        // Cross-attention to the text memory (+ optional IP-Adapter branch).
        let y = layer_norm(&x, Some(&self.norm2_w), Some(&self.norm2_b), LN_EPS)?;
        let x = add(&x, &self.attn2.forward_ip(&y, memory, ip, plan, plan.nag)?)?;
        barrier(&x)?;
        // GEGLU FFN.
        let y = layer_norm(&x, Some(&self.norm3_w), Some(&self.norm3_b), LN_EPS)?;
        let y = multiply(
            &self.linear1.forward(&y)?,
            &gelu_exact(&self.linear2.forward(&y)?)?,
        )?;
        let y = self.linear3.forward(&y)?;
        Ok(add(&x, &y)?)
    }
}

/// A 2-D spatial transformer over NHWC features, cross-attending to the text `encoder_x`.
#[derive(Clone)]
pub struct Transformer2D {
    norm_w: Array,
    norm_b: Array,
    proj_in: AdaptableLinear,
    blocks: Vec<TransformerBlock>,
    proj_out: AdaptableLinear,
    /// The block shape this sub-stack was built at, recorded so ladder rung 4 can rebuild a block
    /// from the SAME derivation the resident stack used rather than a second spelling of it.
    model_dims: i32,
    num_heads: i32,
    /// Ladder rung 4 (SC-15525 / SC-16355): how to rebuild **this sub-stack's** blocks from the
    /// snapshot one window at a time. `None` when the load did not arm streaming, so a rung-4
    /// request on an eagerly materialized generator is a typed rejection rather than a silent
    /// resident execution. See [`crate::residency`].
    ///
    /// One stream per `Transformer2D` rather than one per model: the eleven sub-stacks have two
    /// different depths and eleven different key prefixes, and each one's window bounds only its own
    /// blocks. The conv/resnet trunk, the samplers, `norm`/`proj_in`/`proj_out` and the down→up skip
    /// stack are the resident remainder and are *not* bounded by this rung.
    block_stream: Option<crate::residency::SdxlBlockStream>,
}

impl Transformer2D {
    fn pricing_facts_without_stream(&self) -> super::pricing::TransformerFacts {
        use crate::quantum::LinearWork;
        super::pricing::TransformerFacts {
            norm_w: crate::quantum::activation_facts(&self.norm_w),
            norm_b: crate::quantum::activation_facts(&self.norm_b),
            proj_in: LinearWork::of(&self.proj_in),
            proj_out: LinearWork::of(&self.proj_out),
            blocks: self
                .blocks
                .iter()
                .map(TransformerBlock::pricing_facts)
                .collect(),
            block_stream: None,
        }
    }

    /// `prefix` addresses the `attentions.{i}` module. `num_layers` = transformer blocks.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        model_dims: i32,
        num_heads: i32,
        num_layers: i32,
    ) -> Result<Self> {
        let blocks = (0..num_layers)
            .map(|i| {
                TransformerBlock::from_weights(
                    w,
                    &format!("{prefix}.transformer_blocks.{i}"),
                    model_dims,
                    num_heads,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            norm_w: w.require(&format!("{prefix}.norm.weight"))?.clone(),
            norm_b: w.require(&format!("{prefix}.norm.bias"))?.clone(),
            // Packed-detect (sc-8746): SDXL uses linear `proj_in`/`proj_out`, both quantized.
            proj_in: crate::quant::lin(w, &format!("{prefix}.proj_in"), true)?,
            blocks,
            proj_out: crate::quant::lin(w, &format!("{prefix}.proj_out"), true)?,
            model_dims,
            num_heads,
            block_stream: None,
        })
    }

    /// Arm ladder rung 4 on this sub-stack by recording where its blocks can be re-read from.
    ///
    /// `source` must be the exact U-Net checkpoint the resident stack was built from and `prefix`
    /// the same `attentions.{i}` path, so a streamed block reads byte-identical keys. Called from
    /// [`UNet2DConditionModel::arm_block_streams`](crate::unet::UNet2DConditionModel) after the
    /// resident stack is fully built, quantized and adapted.
    pub(crate) fn arm_block_stream(
        &mut self,
        source: mlx_gen::WeightsSource,
        prefix: &str,
        dtype: mlx_rs::Dtype,
        quant_bits: Option<i32>,
    ) {
        let mut stream = crate::residency::SdxlBlockStream::new(
            source,
            prefix,
            self.model_dims,
            self.num_heads,
            self.blocks.len(),
            dtype,
            quant_bits,
        );
        stream.capture_from(&mut self.blocks);
        self.block_stream = Some(stream);
    }

    pub(crate) fn bind_source_inventory(&mut self, guard: &mlx_gen::gen_core::SourceInventory) {
        if let Some(stream) = &mut self.block_stream {
            stream.bind_source_inventory(guard.clone());
        }
    }

    /// Disarm rung 4 on this sub-stack. Used when an in-place mutation lands that a re-materialized
    /// block could not reproduce — see
    /// [`UNet2DConditionModel::set_sdpa_checkpoint`](crate::unet::UNet2DConditionModel).
    pub(crate) fn disarm_block_stream(&mut self) {
        self.block_stream = None;
    }

    /// Whether rung 4 can execute on this sub-stack.
    pub(crate) fn can_stream_blocks(&self) -> bool {
        self.block_stream.is_some()
    }

    /// How many `TransformerBlock`s this sub-stack holds — its own window domain.
    pub(crate) fn depth(&self) -> usize {
        self.blocks.len()
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.quantize_using("", bits, &mut |_, linear, bits| {
            crate::quant::quantize_linear(linear, bits)
        })
    }

    pub(crate) fn quantize_using(
        &mut self,
        prefix: &str,
        bits: i32,
        visit: &mut crate::quant::QuantizeLinear<'_>,
    ) -> Result<()> {
        // Preserve the actual pack order: BOTH projections precede the transformer blocks.
        visit(
            &crate::quant::child_path(prefix, "proj_in"),
            &mut self.proj_in,
            bits,
        )?;
        visit(
            &crate::quant::child_path(prefix, "proj_out"),
            &mut self.proj_out,
            bits,
        )?;
        for (index, b) in self.blocks.iter_mut().enumerate() {
            b.quantize_using(
                &crate::quant::child_path(prefix, &format!("transformer_blocks.{index}")),
                bits,
                visit,
            )?;
        }
        Ok(())
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        MlxExecPolicy::new().materialize_all([&self.norm_w, &self.norm_b])?;
        self.proj_in.materialize_weights()?;
        for block in &self.blocks {
            block.materialize_weights()?;
        }
        self.proj_out.materialize_weights()
    }

    /// Toggle SDPA-segment checkpointing across every transformer block (sc-4941).
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        for b in &mut self.blocks {
            b.set_sdpa_checkpoint(on);
        }
    }

    /// Cast the GroupNorm, `proj_in`/`proj_out`, and every block to `dtype` (sc-4941 bf16).
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        super::cast_array(&mut self.norm_w, dtype)?;
        super::cast_array(&mut self.norm_b, dtype)?;
        self.proj_in.cast_weights(dtype)?;
        self.proj_out.cast_weights(dtype)?;
        for b in &mut self.blocks {
            b.cast_weights(dtype)?;
        }
        Ok(())
    }

    #[cfg(feature = "training")]
    pub(crate) fn weight_elems(&self) -> u64 {
        let mut total = super::array_elems(&self.norm_w)
            .saturating_add(super::array_elems(&self.norm_b))
            .saturating_add(super::linear_elems(&self.proj_in))
            .saturating_add(super::linear_elems(&self.proj_out));
        for b in &self.blocks {
            total = total.saturating_add(b.weight_elems());
        }
        total
    }

    /// `x`: NHWC `[B, H, W, C]`; `encoder_x`: text memory `[B, S, Dctx]`.
    pub fn forward(&self, x: &Array, encoder_x: &Array) -> Result<Array> {
        self.forward_ip(x, encoder_x, None, SdxlForwardPlan::UNBOUNDED)
    }

    /// As [`forward`](Self::forward) but threads the IP-Adapter tokens + scale into each block's
    /// cross-attention (sc-3059), and the ladder's rung-3/rung-4 plan into the block loop.
    ///
    /// **This is the rung-4 seam** (SC-16355). The hidden `Array` between `proj_in` and `proj_out`
    /// is exactly the window driver's carried state, and the blocks in a range are exactly its
    /// `apply` — so `mlx_gen::block_residency::run_windowed` applies here unchanged, per
    /// `Transformer2D`. The U-Net's skip connections do **not** invalidate that: they live in
    /// `forward_core` as a `Vec<Array>` of *activations* spanning the down→up path, entirely outside
    /// this block window, which bounds *weights*. They bound how much the rung can be worth, not
    /// whether it is correct.
    pub fn forward_ip(
        &self,
        x: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
    ) -> Result<Array> {
        // sc-26270: GroupNorm + proj_in, each block, and proj_out + residual are guarded iOS
        // quanta (pass-throughs off device), each priced by the shared projection metadata budget.
        let (proj_in_scratch, proj_out_scratch, _, _, _) = self.projection_budgets_with_effects(
            x,
            encoder_x,
            ip,
            plan,
            &crate::quantum::EffectScope::native(),
        )?;
        let y = mlx_gen::ios_quantum::run(
            crate::quantum::TRANSFORMER_PROJ_IN,
            proj_in_scratch,
            || self.proj_in_body(x),
        )?;
        // An armed load keeps its resident `transformer_blocks.*` lazy (never read at load), so a
        // request that selected no window still runs through the stream, one window covering this
        // sub-stack — bit-identical, and no forward ever waits on an unread safetensors `Load`
        // (sc-24245).
        let full_cover_cancel = mlx_gen::CancelFlag::default();
        let window = plan.window.or_else(|| {
            self.block_stream
                .as_ref()
                .map(|_| crate::plan::SdxlBlockWindow {
                    size: self.blocks.len().max(1),
                    cancel: &full_cover_cancel,
                })
        });
        let y = match window {
            Some(window) => self.run_windowed_blocks(y, encoder_x, ip, plan, window)?,
            None => {
                let mut y = y;
                for (index, block) in self.blocks.iter().enumerate() {
                    let scratch = self.block_scratch(index, &y, encoder_x, ip, plan)?;
                    y = mlx_gen::ios_quantum::run(
                        crate::quantum::TRANSFORMER_BLOCK,
                        scratch,
                        || block.forward_ip(&y, encoder_x, ip, plan),
                    )?;
                }
                y
            }
        };
        mlx_gen::ios_quantum::run(
            crate::quantum::TRANSFORMER_PROJ_OUT,
            proj_out_scratch,
            || self.proj_out_body(&y, x),
        )
    }

    /// GroupNorm + `proj_in` over NHWC `x` → `[B, H·W, inner]`.
    pub(crate) fn proj_in_body(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, h, w_, c) = (sh[0], sh[1], sh[2], sh[3]);
        let y = group_norm(x, &self.norm_w, &self.norm_b, GN_GROUPS, GN_EPS)?;
        self.proj_in.forward(&y.reshape(&[b, h * w_, c])?)
    }

    /// `proj_out` over the block output `y` `[B, H·W, inner]`, back to NHWC, + the residual `x`.
    pub(crate) fn proj_out_body(&self, y: &Array, x: &Array) -> Result<Array> {
        let y = self.proj_out.forward(y)?.reshape(x.shape())?;
        Ok(add(&y, x)?)
    }

    /// iOS scratch (sc-26270) of the `(proj_in, proj_out)` quanta over NHWC `x`, counted as new
    /// buffers under `quantum::conv_sum`'s retention model at the block grid, `x`'s width and the
    /// loaded projection widths. proj_in: the composed GroupNorm
    /// (`quantum::group_norm_buffers`, input width) and the projection's output; proj_out: the
    /// projection's output (the reshape is a view, the residual sum donates). Projections run on
    /// the resident weights in place (no weight copy).
    #[cfg(test)]
    pub(crate) fn projection_scratch(&self, x: &Array) -> (u64, u64) {
        let sh = x.shape();
        let act = crate::quantum::element_bytes(x);
        let plane = |width: u64, c: u64| {
            mlx_gen::ios_quantum::tensor_bytes(
                width,
                &[sh[0] as u64, sh[1] as u64, sh[2] as u64, c],
            )
        };
        let c = sh[3] as u64;
        let groups = crate::quantum::group_norm_buffers(crate::quantum::backend(), act);
        // proj_in's output, and the hidden state proj_out reads, at their promoted dtypes.
        let entered = crate::quantum::linear_output_dtype(&self.proj_in, x.dtype());
        let hidden = self
            .blocks
            .iter()
            .fold(entered, |d, block| block.activation_dtype(d));
        let projected = crate::quantum::linear_output_dtype(&self.proj_out, hidden);
        let summed = Dtype::from_promoting_types(projected, x.dtype());
        let (entered, projected, summed) = (
            crate::quantum::dtype_bytes(entered),
            crate::quantum::dtype_bytes(projected),
            crate::quantum::dtype_bytes(summed),
        );
        let proj_in = plane(act, c)
            .saturating_mul(groups)
            .saturating_add(plane(entered, crate::quantum::linear_out(&self.proj_in)))
            .saturating_add(crate::quantum::page_slack(groups + 1));
        // The projection's output (the reshape is a view); the residual sum donates it unless the
        // sum is wider (an f32 residual over a narrower projection).
        let out = crate::quantum::linear_out(&self.proj_out);
        let widened = u64::from(summed > projected);
        let proj_out = plane(projected, out)
            .saturating_add(crate::quantum::linear_operand_bytes(
                &self.proj_out,
                &[sh[0], sh[1] * sh[2], self.proj_out.base_shape()[1]],
                hidden,
            ))
            .saturating_add(plane(summed, out).saturating_mul(widened))
            .saturating_add(crate::quantum::page_slack(1 + widened));
        (proj_in, proj_out)
    }

    /// iOS quantum scratch for block `index` over the hidden tokens `y` `[B, N, C]` (sc-26270); 0
    /// off device.
    fn block_scratch(
        &self,
        index: usize,
        y: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
    ) -> Result<u64> {
        if !mlx_gen::ios_quantum::enabled() {
            return Ok(0);
        }
        self.block_price(index, y, encoder_x, ip, plan)
    }

    /// The counted price of block `index`'s quantum over the hidden tokens `y` `[B, N, C]`: its
    /// activations ([`TransformerBlock::quantum_scratch`]) and — on a sub-stack armed for rung 4,
    /// where the block is read from the snapshot INSIDE its quantum — the block's streamed weight
    /// bytes ([`crate::residency::SdxlBlockStream::streamed_bytes`]). A resident block's weights
    /// are already resident. Shared by the guard and header-only pricing.
    pub(crate) fn block_price(
        &self,
        index: usize,
        y: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
    ) -> Result<u64> {
        self.block_price_with_effects(
            index,
            y,
            encoder_x,
            ip,
            plan,
            &crate::quantum::EffectScope::native(),
        )
    }

    pub(crate) fn block_price_with_effects(
        &self,
        index: usize,
        y: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
        effects: &crate::quantum::EffectScope<'_>,
    ) -> Result<u64> {
        let block = &self.blocks[index];
        let scope = effects.child(&format!("transformer_blocks.{index}"));
        let context_batch = plan
            .conditioning_batch(y.shape()[0])
            .max(encoder_x.shape()[0]);
        let (activation, operands) = block.projection_work(
            super::pricing::BlockGeometry {
                batch: y.shape()[0],
                context_batch,
                tokens: y.shape()[1],
                context_tokens: encoder_x.shape()[1],
            },
            super::pricing::ProjectionWidths {
                hidden: y.shape()[2],
                memory: encoder_x.shape()[2],
            },
            y.dtype(),
            encoder_x.dtype(),
            ip.map(|(a, _)| (a.shape()[1], a.shape()[2], a.dtype())),
            &scope,
        )?;
        let activations = block.quantum_scratch_from_facts(
            super::pricing::BlockGeometry {
                batch: y.shape()[0],
                context_batch,
                tokens: y.shape()[1],
                // A NAG cross-attention attends the positive and the negative text rows.
                context_tokens: block.context_tokens(encoder_x, ip)
                    + plan.nag.map_or(0, |nag| nag.negative.shape()[1]),
            },
            ip.is_some(),
            y.dtype(),
            plan.attention,
            activation,
            scope.linear("ff.linear1", &block.linear1)?.output_width(),
        );
        let weights = match &self.block_stream {
            Some(stream) => stream.streamed_bytes(index)?,
            None => 0,
        };
        Ok(activations.saturating_add(operands).saturating_add(weights))
    }

    /// Block `index`'s streamed bytes (epic 16774 proof tests).
    #[cfg(test)]
    pub(crate) fn stream_bytes_for_test(&self, index: usize) -> Result<u64> {
        self.block_stream
            .as_ref()
            .ok_or_else(|| Error::Msg("no block stream".into()))?
            .streamed_bytes(index)
    }

    /// Block `index`'s streamed quantum body as `run_windowed_blocks` runs it: read the block from
    /// a fresh view of the snapshot, then its forward (epic 16774 proof tests).
    #[cfg(test)]
    pub(crate) fn streamed_block_for_test(
        &self,
        index: usize,
        y: &Array,
        encoder_x: &Array,
        plan: SdxlForwardPlan<'_>,
    ) -> Result<Array> {
        let stream = self
            .block_stream
            .as_ref()
            .ok_or_else(|| Error::Msg("no block stream".into()))?;
        let mut view = stream.open()?;
        let block = stream.materialize(&mut view, index)?;
        block.forward_ip(y, encoder_x, None, plan)
    }

    fn projection_budgets_with_effects(
        &self,
        x: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
        effects: &crate::quantum::EffectScope<'_>,
    ) -> Result<(u64, u64, i32, Dtype, Dtype)> {
        self.pricing_facts_without_stream()
            .projection_budgets_with_effects(
                &crate::quantum::activation_facts(x),
                &crate::quantum::activation_facts(encoder_x),
                ip.map(|(tokens, scale)| (crate::quantum::activation_facts(tokens), scale))
                    .as_ref()
                    .map(|(tokens, scale)| (tokens, *scale)),
                plan,
                effects,
            )
    }

    #[cfg(test)]
    pub(crate) fn price_forward_with_effects(
        &self,
        x: &Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
        out: &mut crate::quantum::Quanta,
        effects: &crate::quantum::EffectScope<'_>,
    ) -> Result<Array> {
        let (proj_in, proj_out, inner, mut hidden, summed) =
            self.projection_budgets_with_effects(x, encoder_x, ip, plan, effects)?;
        out.push((crate::quantum::TRANSFORMER_PROJ_IN, proj_in));
        let s = x.shape();
        let inner_plan = plan.with_window(None);
        for (index, block) in self.blocks.iter().enumerate() {
            let y = crate::quantum::shaped(&[s[0], s[1] * s[2], inner], hidden)?;
            out.push((
                crate::quantum::TRANSFORMER_BLOCK,
                self.block_price_with_effects(index, &y, encoder_x, ip, inner_plan, effects)?,
            ));
            hidden = block
                .projection_work(
                    super::pricing::BlockGeometry {
                        batch: s[0],
                        context_batch: plan.conditioning_batch(s[0]).max(encoder_x.shape()[0]),
                        tokens: s[1] * s[2],
                        context_tokens: encoder_x.shape()[1],
                    },
                    super::pricing::ProjectionWidths {
                        hidden: inner,
                        memory: encoder_x.shape()[2],
                    },
                    hidden,
                    encoder_x.dtype(),
                    ip.map(|(a, _)| (a.shape()[1], a.shape()[2], a.dtype())),
                    &effects.child(&format!("transformer_blocks.{index}")),
                )?
                .0;
        }
        out.push((crate::quantum::TRANSFORMER_PROJ_OUT, proj_out));
        crate::quantum::shaped(s, summed)
    }

    /// Rung 4's block loop for this sub-stack: walk its blocks in windows, materializing each
    /// window's weights from the snapshot and releasing them before the next window opens.
    ///
    /// The lifecycle — one fresh lazy view per window, **materialize before release**, `clear_cache`
    /// after, and a cancellation check at every window boundary — belongs entirely to
    /// [`mlx_gen::block_residency::run_windowed`]; nothing here re-implements it. The `materialize`
    /// callback is the MLX trap SC-15750 measured: MLX is lazy, so the carried hidden state is an
    /// unevaluated graph node still referencing the window's weights, and dropping before forcing
    /// evaluation frees **nothing** — with correct output either way. Silent, not loud.
    fn run_windowed_blocks(
        &self,
        y: Array,
        encoder_x: &Array,
        ip: Option<(&Array, f32)>,
        plan: SdxlForwardPlan<'_>,
        window: crate::plan::SdxlBlockWindow<'_>,
    ) -> Result<Array> {
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "sdxl: a transformer window was planned for a Transformer2D with no re-openable \
                 block stream; bounded transformer residency needs a DeferredMaterialization load \
                 over a snapshot directory"
                    .to_owned(),
            )
        })?;
        if stream.n_blocks() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "sdxl: block stream covers {} blocks but the sub-stack holds {}",
                stream.n_blocks(),
                self.blocks.len()
            )));
        }
        // The plan is built HERE, against this sub-stack's own depth — SC-16355's "a plan per
        // Transformer2D, not one per model". `BlockPlan::new` clamps the window to the depth, so the
        // 2-deep sub-stacks degrade to fully-resident at a cadence wider than 2 rather than erroring.
        let block_plan = mlx_gen::block_residency::BlockPlan::new(self.blocks.len(), window.size)?;
        // The inner blocks keep the request's own attention plan (rung 4 must not smuggle rung 3 in
        // with it, nor drop it), but never the window — a materialized block is a leaf.
        let inner = plan.with_window(None);
        let stack = mlx_gen::block_stack::MlxBlockStack::new(
            mlx_gen::block_stack::BlockStackLayout::single_group(
                "sdxl_transformer_2d",
                mlx_gen::block_stack::BlockGroupLayout::new(
                    "transformer_blocks",
                    "transformer_blocks.",
                    mlx_gen::block_stack::BlockGroupKind::CrossAttention,
                    self.blocks.len(),
                )
                .with_streamable(true),
            ),
        )?;
        let config = mlx_gen::block_stack::BlockStackConfig::windowed(block_plan.window());
        let (y, _diag) = stack.run_streamed(
            0,
            &config,
            window.cancel,
            y,
            &mut mlx_gen::block_stack::NoopBlockHooks,
            || Ok(std::rc::Rc::new(std::cell::RefCell::new(stream.open()?))),
            |view, index| Ok((index, std::rc::Rc::clone(view))),
            |y| MlxExecPolicy::new().materialize(y),
            |(index, view), y, _kv, _ctx| {
                // sc-26270: the check precedes the block's materialization from the snapshot
                // and its graph. Geometry comes from the resident twin's (lazy, unread)
                // tensors, which carry the same shapes the streamed block is rebuilt with.
                let scratch = self.block_scratch(*index, &y, encoder_x, ip, inner)?;
                mlx_gen::ios_quantum::run(crate::quantum::TRANSFORMER_BLOCK, scratch, || {
                    let block = stream.materialize(&mut view.borrow_mut(), *index)?;
                    block.forward_ip(&y, encoder_x, ip, inner)
                })
            },
        )?;
        Ok(y)
    }

    /// Install IP-Adapter K/V projections into each block's cross-attention, consuming one
    /// `(to_k_ip, to_v_ip)` pair per block from `pairs` (sc-3059). Pairs are consumed in block order.
    pub fn install_ip<P: Into<AdaptableLinear>>(
        &mut self,
        pairs: &mut impl Iterator<Item = (P, P)>,
    ) -> Result<()> {
        for block in &mut self.blocks {
            let (k_ip, v_ip) = pairs
                .next()
                .ok_or_else(|| mlx_gen::Error::Msg("ip_adapter: not enough K/V pairs".into()))?;
            block.set_ip_projections(k_ip.into(), v_ip.into());
        }
        Ok(())
    }

    /// LoRA-targetable Linears under this `attentions.{i}` module, by diffusers path: `proj_in`,
    /// `proj_out`, and each transformer block's attention projections. The GEGLU FF (`linear1/2/3`)
    /// is intentionally excluded — the vendored `lora.py` can't reach it (mlx-examples renames it),
    /// so faithfully porting that path omits it too (sc-2671 adds it).
    pub fn lora_target_paths(&self, prefix: &str, out: &mut Vec<String>) {
        Self::append_lora_target_paths(prefix, self.blocks.len(), out);
    }

    /// Same pure path producer for a constructed transformer or its header-only topology.
    pub(crate) fn append_lora_target_paths(prefix: &str, blocks: usize, out: &mut Vec<String>) {
        out.push(format!("{prefix}.proj_in"));
        out.push(format!("{prefix}.proj_out"));
        for k in 0..blocks {
            for attention in ["attn1", "attn2"] {
                AttentionMHA::append_lora_target_paths(
                    &format!("{prefix}.transformer_blocks.{k}.{attention}"),
                    out,
                );
            }
        }
    }

    /// The GEGLU feed-forward LoRA targets (diffusers naming) under this `attentions.{i}` module:
    /// each block's `ff.net.0.proj` (the fused value+gate proj, row-split across `linear1`/`linear2`
    /// at merge) and `ff.net.2`. Kept separate from [`Transformer2D::lora_target_paths`] because the
    /// vendored `lora.py` can't reach the FF (mlx-examples renames it) — complete coverage (sc-2671)
    /// adds it on top of the faithful surface.
    pub fn lora_target_paths_ff(&self, prefix: &str, out: &mut Vec<String>) {
        Self::append_lora_target_paths_ff(prefix, self.blocks.len(), out);
    }

    pub(crate) fn append_lora_target_paths_ff(prefix: &str, blocks: usize, out: &mut Vec<String>) {
        for k in 0..blocks {
            out.push(format!("{prefix}.transformer_blocks.{k}.ff.net.0.proj"));
            out.push(format!("{prefix}.transformer_blocks.{k}.ff.net.2"));
        }
    }
}

// LoRA key→module routing (sc-2639). Diffusers leaf naming; the GEGLU FF and (for the U-Net)
// mid_block are intentionally unreachable here to mirror the vendored `lora.py` surface.
impl AdaptableHost for AttentionMHA {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["to_q"] => Some(&mut self.q),
            ["to_k"] => Some(&mut self.k),
            ["to_v"] => Some(&mut self.v),
            ["to_out", "0"] => Some(&mut self.out),
            _ => None,
        }
    }
}

/// Every adapter target reachable inside ONE `TransformerBlock`, as block-local dotted paths.
///
/// This is the complete surface of [`AdaptableHost::adaptable_mut`] below, and it exists because
/// ladder rung 4 needs to *enumerate* a block's installed adapters in order to replay them onto a
/// re-materialized block ([`crate::residency::SdxlBlockStream::capture_from`]). Before SC-15525
/// nothing enumerated at this level — SDXL's kohya surface is built at the U-Net level by
/// `lora_target_paths`, which returns absolute paths — so the trait's `adaptable_paths` defaulted to
/// empty here and a capture would have silently found nothing.
///
/// `block_adapter_paths_all_resolve` pins the list against the match arms, so the two cannot drift.
pub(crate) const BLOCK_ADAPTER_PATHS: &[&str] = &[
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ff.linear1",
    "ff.linear2",
    "ff.linear3",
];

impl AdaptableHost for TransformerBlock {
    fn adaptable_paths(&self) -> Vec<String> {
        BLOCK_ADAPTER_PATHS
            .iter()
            .map(|p| (*p).to_owned())
            .collect()
    }

    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn1", rest @ ..] => self.attn1.adaptable_mut(rest),
            ["attn2", rest @ ..] => self.attn2.adaptable_mut(rest),
            // GEGLU FF (sc-2671 complete coverage). The diffusers `ff.net.0.proj` is row-split into
            // `linear1` (value) + `linear2` (gate) and `ff.net.2` is `linear3`; the SDXL adapter
            // merge translates those diffusers FF keys into these internal `ff.linearN` names (and
            // row-splits a `ff.net.0.proj` delta across linear1/linear2). Unreachable under the
            // vendored coverage (the merge gates FF keys out there).
            ["ff", "linear1"] => Some(&mut self.linear1),
            ["ff", "linear2"] => Some(&mut self.linear2),
            ["ff", "linear3"] => Some(&mut self.linear3),
            _ => None,
        }
    }
}

impl AdaptableHost for Transformer2D {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["proj_in"] => Some(&mut self.proj_in),
            ["proj_out"] => Some(&mut self.proj_out),
            ["transformer_blocks", k, rest @ ..] => self
                .blocks
                .get_mut(k.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            _ => None,
        }
    }
}
