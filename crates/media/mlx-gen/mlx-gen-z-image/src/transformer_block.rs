//! Z-Image DiT block: adaLN modulation → modulated attention residual → modulated SwiGLU
//! FFN residual. Port of the Python fork's `transformer_block.py`, dimension-parametric.
//! Whole-block fp32 parity vs the Python reference is covered by `tests/z_image_block.rs`.

use mlx_rs::{
    error::Exception,
    fast::rms_norm,
    ops::{add, multiply, split, tanh},
    transforms::compile::{compile, compile_retained},
    Array,
};

use crate::attention::ZImageAttention;
use crate::feed_forward::FeedForward;
use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::array::scalar;
use mlx_gen::attention::AttentionPlan;
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

const SITE_GATED: &str = "z_image::transformer_block::gated";

fn gated_impl(
    (x, gate, normed): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(x, &multiply(gate, normed)?)
}

thread_local! {
    static RETAINED_GATED: std::cell::RefCell<Option<mlx_gen::nn::RetainedTernary>> =
        const { std::cell::RefCell::new(None) };
}

fn retained_gated(args: (&Array, &Array, &Array)) -> std::result::Result<Array, Exception> {
    mlx_gen::nn::prepare_retained_compilation_thread();
    RETAINED_GATED.with(|slot| {
        slot.borrow_mut()
            .get_or_insert_with(|| {
                mlx_gen::nn::RetainedTernary::new(compile_retained(gated_impl, true))
            })
            .call(SITE_GATED, args)
    })
}

/// Exercise this module's production retained handle once for the release memory audit.
#[doc(hidden)]
pub fn exercise_retained_compile_inventory(input: &Array) -> Result<()> {
    let output = retained_gated((input, input, input))?;
    MlxExecPolicy::new().materialize(&output)?;
    drop(output);
    Ok(())
}

/// Gated residual `x + gate·normed` — one fused kernel (multiply + add) when the sc-2963 glue toggle
/// is on; the `mx.fast` RMSNorm that produces `normed` stays eager. Dtype-preserving, bit-identical
/// to the eager form (the mixed-precision flow, sc-2720, is untouched: the compiled closure casts
/// nothing).
fn gated(x: &Array, gate: &Array, normed: &Array) -> Result<Array> {
    if crate::compile_glue() {
        if mlx_gen::nn::retained_compilation_requested() {
            Ok(retained_gated((x, gate, normed))?)
        } else {
            mlx_gen::diagnostics::record_compile(
                SITE_GATED,
                mlx_gen::diagnostics::CompileDisposition::OneShot,
            );
            Ok(compile(gated_impl, true)((x, gate, normed))?)
        }
    } else {
        mlx_gen::diagnostics::record_fallback(SITE_GATED, "compiled_glue_disabled");
        Ok(gated_impl((x, gate, normed))?)
    }
}

/// Shape of one Z-Image transformer block.
#[derive(Debug, Clone, Copy)]
pub struct ZImageBlockConfig {
    pub dim: i32,
    pub n_heads: i32,
    pub norm_eps: f32,
}

#[derive(Clone)]
pub struct ZImageTransformerBlock {
    pub attention: ZImageAttention,
    pub feed_forward: FeedForward,
    attention_norm1: Array,
    attention_norm2: Array,
    ffn_norm1: Array,
    ffn_norm2: Array,
    ada_ln: AdaptableLinear,
    eps: f32,
}

impl ZImageTransformerBlock {
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn endpoint_storage_witness(&self) -> &Array {
        &self.attention_norm1
    }

    /// Load a block from weights under `prefix` (e.g. `"transformer.layers.0"`, or `"w"` for
    /// the standalone parity fixture). Keys mirror the Python `tree_flatten` layout.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: ZImageBlockConfig) -> Result<Self> {
        // Packed-detect (sc-8670): the adaLN modulation Linear loads packed from a pre-quantized
        // snapshot or dense otherwise. Its bias is optional (present iff the checkpoint carries it,
        // and stays dense on the packed path), so probe it before routing through the loader.
        let ada_has_bias = w
            .get(&format!("{prefix}.adaLN_modulation.0.bias"))
            .is_some();
        Ok(Self {
            attention: ZImageAttention::from_weights(
                w,
                &format!("{prefix}.attention"),
                cfg.dim,
                cfg.n_heads,
                cfg.norm_eps,
            )?,
            feed_forward: FeedForward::from_weights(w, &format!("{prefix}.feed_forward"))?,
            attention_norm1: w
                .require(&format!("{prefix}.attention_norm1.weight"))?
                .clone(),
            attention_norm2: w
                .require(&format!("{prefix}.attention_norm2.weight"))?
                .clone(),
            ffn_norm1: w.require(&format!("{prefix}.ffn_norm1.weight"))?.clone(),
            ffn_norm2: w.require(&format!("{prefix}.ffn_norm2.weight"))?.clone(),
            ada_ln: crate::quant::lin(w, &format!("{prefix}.adaLN_modulation.0"), ada_has_bias)?,
            eps: cfg.norm_eps,
        })
    }

    /// Quantize every Linear in the block to Q4/Q8 (group_size 64): attention QKV/out, the
    /// SwiGLU FFN, and the adaLN modulation projection — the fork's `nn.quantize` set.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attention.quantize(bits)?;
        self.feed_forward.quantize(bits)?;
        self.ada_ln.quantize(bits, None)?;
        Ok(())
    }

    /// Toggle SDPA-segment gradient checkpointing on the block's attention (sc-4886).
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attention.set_sdpa_checkpoint(on);
    }

    /// Cast every weight in the block to `dtype` (sc-4887 bf16 training): attention, FFN, adaLN,
    /// and the four RMSNorm scales.
    pub fn cast_weights(&mut self, dtype: mlx_rs::Dtype) -> Result<()> {
        self.attention.cast_weights(dtype)?;
        self.feed_forward.cast_weights(dtype)?;
        self.ada_ln.cast_weights(dtype)?;
        for norm in [
            &mut self.attention_norm1,
            &mut self.attention_norm2,
            &mut self.ffn_norm1,
            &mut self.ffn_norm2,
        ] {
            if norm.dtype() != dtype {
                *norm = norm.as_dtype(dtype)?;
            }
        }
        Ok(())
    }

    /// Every projection the block forward runs (attention q/k/v/out, the SwiGLU FFN, the adaLN
    /// modulation), for the iOS quantum's weight-copy and adapter accounting.
    pub(crate) fn projections(&self) -> [&AdaptableLinear; 8] {
        let a = &self.attention;
        let f = &self.feed_forward;
        [
            &a.to_q,
            &a.to_k,
            &a.to_v,
            &a.to_out,
            &f.w1,
            &f.w2,
            &f.w3,
            &self.ada_ln,
        ]
    }

    /// The block's counted iOS quantum price over `x` (`[B, T, D]`) with RoPE table `freqs_cis`
    /// under `plan` ([`crate::quantum::dit_block_bytes`] + the dense weights' stream-width copies +
    /// live adapter residuals), on `backend`.
    pub(crate) fn quantum_scratch(
        &self,
        x: &Array,
        freqs_cis: &Array,
        plan: AttentionPlan<'_>,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        dit_block_scratch(
            &self.attention,
            &self.feed_forward,
            Some(&self.ada_ln),
            x,
            freqs_cis,
            plan,
            backend,
        )
    }

    /// [`Self::forward_budgeted`] as one iOS execution quantum: the headroom check runs BEFORE the
    /// block's graph is constructed and the result is materialized before return (a pass-through
    /// everywhere except a physical iOS device or the CPU diagnostic fixture). `extra_bytes` is what
    /// the caller's quantum adds around the forward (a streamed block's read, a control hint).
    pub(crate) fn forward_quantum(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
        extra_bytes: u64,
        then: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        self.forward_quantum_with_pag(x, freqs_cis, t_emb, plan, None, extra_bytes, then)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_quantum_with_pag(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
        pag_x_len: Option<i32>,
        extra_bytes: u64,
        then: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        self.forward_quantum_guided(
            x,
            freqs_cis,
            t_emb,
            plan,
            pag_x_len,
            None,
            extra_bytes,
            then,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_quantum_guided(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
        pag_x_len: Option<i32>,
        nag: Option<crate::attention::NagInputs<'_>>,
        extra_bytes: u64,
        then: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        let scratch = if mlx_gen::ios_quantum::enabled() {
            let base =
                self.quantum_scratch(x, freqs_cis, plan, mlx_gen::ios_quantum::Backend::current());
            let branch = nag.map_or(0, |inputs| {
                use crate::quantum::{ab, u};
                let layout = inputs.nag.layout;
                let b = u(x.shape()[0]);
                let width = u(x.shape()[2]);
                let [_, (_, negative)] = layout.branch_shapes();
                let target = layout.target_rows();
                let strip = target.min(mlx_gen::gen_core::NAG_COMBINE_ROWS);
                // Keys and values with the repeated image-pad rows.
                let packed = if inputs.distinct_pad.is_some() {
                    2 * ab(4, &[b, layout.key_rows() as u64, width])
                } else {
                    0
                };
                // Complete negative K/V domains and retained guided-target chunks, plus the
                // bounded pair of attention results and FP32 normalization graph temporaries.
                packed
                    + 2 * ab(4, &[b, negative as u64, width])
                    + 2 * ab(4, &[b, target as u64, width])
                    + 8 * ab(4, &[b, strip as u64, width])
            });
            base.saturating_add(branch)
        } else {
            0
        };
        mlx_gen::ios_quantum::run(
            crate::quantum::DIT_BLOCK,
            scratch.saturating_add(extra_bytes),
            || then(self.forward_guided(x, freqs_cis, t_emb, plan, pag_x_len, nag)?),
        )
    }

    /// The unbounded block forward — byte-identical to the pre-SC-15615 path.
    pub fn forward(&self, x: &Array, freqs_cis: &Array, t_emb: &Array) -> Result<Array> {
        self.forward_budgeted(x, freqs_cis, t_emb, AttentionPlan::UNBOUNDED)
    }

    /// [`Self::forward`] with an explicit attention-score budget (SC-15615). Only the block's
    /// attention consumes it; the adaLN modulation, RMSNorms, gated residuals and SwiGLU FFN are
    /// per-token and unchanged.
    pub fn forward_budgeted(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_budgeted_with_pag(x, freqs_cis, t_emb, plan, None)
    }

    /// [`Self::forward_budgeted`] with optional Perturbed-Attention Guidance (PAG) applied to the
    /// leading `pag_x_len` image tokens while preserving caption attention.
    pub fn forward_budgeted_with_pag(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
        pag_x_len: Option<i32>,
    ) -> Result<Array> {
        self.forward_guided(x, freqs_cis, t_emb, plan, pag_x_len, None)
    }

    fn forward_guided(
        &self,
        x: &Array,
        freqs_cis: &Array,
        t_emb: &Array,
        plan: AttentionPlan<'_>,
        pag_x_len: Option<i32>,
        nag: Option<crate::attention::NagInputs<'_>>,
    ) -> Result<Array> {
        // adaLN modulation: (1, 4*dim) -> (1, 1, 4*dim) -> 4 × (1, 1, dim)
        let modulation = self.ada_ln.forward(t_emb)?.expand_dims(1)?;
        // Dtype-following `1`: a hard f32 scalar would promote the whole modulated stream back to
        // f32 under the bf16 training cast (sc-4887). No-op (bit-identical) when the path is f32.
        let one = scalar(1.0).as_dtype(modulation.dtype())?;
        let p = split(&modulation, 4, 2)?;
        let scale_msa = add(&p[0], &one)?;
        let gate_msa = tanh(&p[1])?;
        let scale_mlp = add(&p[2], &one)?;
        let gate_mlp = tanh(&p[3])?;

        // Modulated attention residual.
        let s1 = multiply(&rms_norm(x, &self.attention_norm1, self.eps)?, &scale_msa)?;
        let attn_out = self
            .attention
            .forward_guided(&s1, freqs_cis, plan, pag_x_len, nag)?;
        let attn_normed = rms_norm(&attn_out, &self.attention_norm2, self.eps)?;
        let x1 = gated(x, &gate_msa, &attn_normed)?;
        // iOS: the attention half is materialized before the MLP half is built, so the block's
        // quantum holds the larger half, not both (a no-op off device).
        crate::quantum::barrier(&[&x1, &scale_mlp, &gate_mlp])?;

        // Modulated SwiGLU FFN residual.
        let s2 = multiply(&rms_norm(&x1, &self.ffn_norm1, self.eps)?, &scale_mlp)?;
        let ffn_out = self.feed_forward.forward(&s2)?;
        let ffn_normed = rms_norm(&ffn_out, &self.ffn_norm2, self.eps)?;
        gated(&x1, &gate_mlp, &ffn_normed)
    }
}

/// The shared block pricing of an adaLN block and a context block (they share attention and FFN):
/// [`crate::quantum::dit_block_bytes`] with each half's projections' largest stream-width weight copy
/// and adapter residual chain (`modulation`: the adaLN projection, run with the attention half).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dit_block_scratch(
    attention: &crate::attention::ZImageAttention,
    feed_forward: &FeedForward,
    modulation: Option<&AdaptableLinear>,
    x: &Array,
    freqs_cis: &Array,
    plan: AttentionPlan<'_>,
    backend: mlx_gen::ios_quantum::Backend,
) -> u64 {
    let sh = x.shape();
    let (b, t) = (sh[0], sh[1]);
    let (heads, head_dim) = attention.head_geometry();
    let element_bytes = (x.item_size().max(freqs_cis.item_size())) as u64;
    let u = crate::quantum::u;
    let rows = plan.budget.query_block(b, heads, t, t).min(t);
    let shape = crate::quantum::DitBlockShape {
        batch: u(b),
        tokens: u(t),
        dim: attention.to_out.base_shape().first().map_or(0, |&d| u(d)),
        heads: u(heads),
        head_dim: u(head_dim),
        ff: feed_forward.w1.base_shape().first().map_or(0, |&d| u(d)),
        query_rows: u(rows),
        element_bytes,
        adaln: modulation.is_some(),
    };
    let token_rows = u(b).saturating_mul(u(t));
    let extra = |lins: &[&AdaptableLinear]| {
        crate::quantum::promoted_weight_bytes(lins, element_bytes).saturating_add(
            crate::quantum::adapter_bytes(lins, token_rows, element_bytes),
        )
    };
    let mut attention_lins = vec![
        &attention.to_q,
        &attention.to_k,
        &attention.to_v,
        &attention.to_out,
    ];
    attention_lins.extend(modulation);
    crate::quantum::dit_block_bytes(
        shape,
        backend,
        crate::compile_glue(),
        extra(&attention_lins),
        extra(&[&feed_forward.w1, &feed_forward.w2, &feed_forward.w3]),
    )
}

pub(crate) fn adapter_target_paths() -> Vec<String> {
    let mut out = Vec::new();
    out.push("adaLN_modulation.0".to_owned());
    out.extend(
        crate::attention::ADAPTER_TARGET_PATHS
            .iter()
            .map(|path| format!("attention.{path}")),
    );
    out.extend(
        crate::feed_forward::ADAPTER_TARGET_PATHS
            .iter()
            .map(|path| format!("feed_forward.{path}")),
    );
    out
}

impl AdaptableHost for ZImageTransformerBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attention", rest @ ..] => self.attention.adaptable_mut(rest),
            ["feed_forward", rest @ ..] => self.feed_forward.adaptable_mut(rest),
            ["adaLN_modulation", "0"] => Some(&mut self.ada_ln),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        adapter_target_paths()
    }
}
