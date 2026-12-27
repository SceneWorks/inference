//! Wan DiT — port of `models/wan/{model.py,transformer.py,attention.py}` (`WanModel`,
//! `WanAttentionBlock`, `WanSelfAttention`, `WanCrossAttention`, `Head`).
//!
//! The backbone is dimension-parametric; this slice targets the dense 5B (dim 3072, 30 layers,
//! 24 heads, head_dim 128, in/out 48). A latent `[C, F, H, W]` is 3-D patchified + linearly embedded,
//! refined by `num_layers` blocks (self-attn with qk-RMSNorm + 3-axis RoPE, cross-attn over the text
//! context, adaLN-6vec modulation, gated-GELU FFN), then projected by the modulated `Head` and
//! unpatchified back to `[out_dim, F, H, W]`.
//!
//! ## Dtype regime — mirrors the reference exactly (the parity contract)
//! Weights load **as stored** (bf16; modulation tables upcast to f32, equivalently). Every
//! projection / attention matmul runs **bf16** (the reference's `x.astype(_linear_dtype)` before
//! each), but the **residual stream and modulation are f32**: the modulation tables + the time
//! embedding `e` are f32, so `norm(x)·(1+e_scale)+e_shift` and `x + gate·y` promote the stream to f32
//! from the first block on (the reference's `autocast(float32)` residual). qk-RMSNorm runs on the
//! bf16 q/k; RoPE applies in f32 on **bf16-precision** cos/sin (the reference's `prepare_rope` builds
//! them in the weight dtype) then casts back to bf16. The patch embedding and the head run
//! f32-promoted matmuls (bf16 weight × f32 activation), as the reference does (no `.astype` there).
//!
//! The NAX 16-bit GEMM + SDPA are correct on the pinned build (sc-2772 fixed the metal compile
//! target to macOS 26.2, where the `mpp::tensor_ops::matmul2d` matrix-unit kernels are valid — see
//! [[pmetal-mlx-bf16-matmul-bug]]). An earlier f32-activation version was a workaround for the
//! then-broken bf16 SDPA; it's obsolete. The pinned build is MLX **0.31.1**; the production reference
//! is **0.31.2** (which reworked the NAX bf16 kernels), so bf16 parity is exact only up to that
//! cross-version kernel difference (f32 is bit-exact across the two) until the pin moves to 0.31.2.

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear, Adapter, DiffPatchPart};
use mlx_gen::array::scalar;
use mlx_gen::attention::{
    AttentionBudget, AttentionOp, AttentionPlan, AttnInputs, AttnMask, AttnPolicy, AttnScale,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::nag::AttnNag;
use mlx_gen::nn::silu;
use mlx_gen::timestep::{timestep_sincos_with_spec, SinusoidSpec};
use mlx_gen::train::lora::LoraParams;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, multiply, split};
use mlx_rs::transforms::checkpoint;
use mlx_rs::{Array, Dtype};

use crate::config::{WanModelConfig, WanQuant};
use crate::patchify::{patchify, unpatchify};
use crate::rope::RopeTable;
use crate::text_encoder::gelu_tanh;

/// Optional experimental owner of cached causal-attention reads.  The standard path passes no
/// backend and remains byte-for-byte on MLX fused SDPA.  A provider can instead receive q plus this
/// layer's post-RoPE/current K/V and dispatch an owned packed-cache kernel without exposing Wan's
/// private attention blocks or materializing a dense historical window.
pub trait CausalPackedAttention {
    fn attend(
        &mut self,
        layer: usize,
        q: &Array,
        current_k: &Array,
        current_v: &Array,
        mask: Option<&Array>,
        scale: f32,
    ) -> Result<Option<Array>>;
}

// sc-2957: when on, the Wan DiT's fusable elementwise *glue* (adaLN affine, gated residual,
// gated-GELU FFN activation, RoPE rotation) runs through `mx.compile` so MLX fuses each chain into a
// single kernel (vs one Metal kernel per primitive op when eager) — **bit-exact** and **+14.1% /
// step** at production geometry. **Enabled by the production denoise loops** ([`denoise`](
// crate::pipeline::denoise) / [`denoise_moe`](crate::pipeline::denoise_moe)); left **off by default**
// so the tiny reference-parity gates run the eager form and `compile_parity.rs` can A/B both.
//
// The toggle + its RAII [`CompileGlueGuard`] are hoisted into core (F-104); re-export core's so the
// request/thread-local setting is shared with the FLUX family. The glue dispatch (and the RoPE
// rotation) are core's (`mlx_gen::nn::DitGlue` / `rope_rotate`, sc-27339 / sc-27453), which read
// the toggle directly.
pub use mlx_gen::nn::{set_compile_glue, CompileGlueGuard};

use mlx_gen::nn::{DitCompileGlue, DitGlue};

const SITE_MODULATE: &str = "wan::transformer::modulate";
const SITE_GATED: &str = "wan::transformer::gated";
const SITE_GELU_FFN: &str = "wan::transformer::gelu_ffn";

thread_local! {
    static RETAINED_COMPILE_GLUE: std::cell::RefCell<Option<DitCompileGlue>> =
        const { std::cell::RefCell::new(None) };
}

/// The Wan DiT's compiled glue — adaLN affine `m·(1+e_scale)+e_shift`, gated residual `x + y·gate`
/// and the gated-GELU FFN activation — through the shared retained/one-shot/eager dispatch
/// (sc-27339). Each is one fused kernel when compiled, else the eager ops; the `mx.compile` graph is
/// bit-exact to the eager form (proven `max|Δ|=0`, `tests/compile_micro.rs`). The gelu body mirrors
/// [`mlx_gen::nn::gelu_tanh`] exactly; when compiled it is the single biggest per-step glue cost
/// fused (~600 MB bf16 tensor × 40 layers, sc-2957).
///
/// The modulate body is the shared [`mlx_gen::nn::modulate_f32_one_impl`] (SW-6140): a strong f32
/// `1`, the same three-op graph this crate's private copy traced.
static GLUE: DitGlue = DitGlue::new(
    [SITE_MODULATE, SITE_GATED, SITE_GELU_FFN],
    mlx_gen::nn::modulate_f32_one_impl,
    &RETAINED_COMPILE_GLUE,
);

/// Exercise every retained handle owned by the Wan transformer once for the release memory audit.
#[doc(hidden)]
pub fn exercise_retained_compile_inventory(input: &Array) -> Result<()> {
    GLUE.exercise_retained_compile_inventory(input)
}

fn modulate(m: &Array, e_scale: &Array, e_shift: &Array) -> Result<Array> {
    GLUE.modulate(m, e_scale, e_shift)
}

fn gated(x: &Array, y: &Array, gate: &Array) -> Result<Array> {
    GLUE.gated(x, y, gate)
}

fn gelu_ffn(x: &Array) -> Result<Array> {
    GLUE.gelu_ffn(x)
}

/// Zero-pad one prompt's trimmed T5 embedding `[L_text, text_dim]` to `[text_len, text_dim]` — the
/// reference text context: the original Wan `WanModel` and diffusers' Wan pipelines
/// (`_get_t5_prompt_embeds`: `u[:seq_len]` then `torch.cat([u, u.new_zeros(max_sequence_length -
/// len, dim)])`, `max_sequence_length = 512`) pad with zeros, and the transformer then projects and
/// attends over all `text_len` tokens with no mask. Shared by base Wan's [`WanTransformer::embed_text`]
/// and the VACE pipelines, so both build the context the reference way. A prompt already at or past
/// `text_len` (the tokenizer truncates to it) is returned unchanged.
pub fn pad_text_context(t5_embed: &Array, text_len: usize) -> Result<Array> {
    let text_len = text_len as i32;
    let l = t5_embed.shape()[0];
    let dim_text = t5_embed.shape()[1];
    Ok(if l < text_len {
        let pad = Array::zeros::<f32>(&[text_len - l, dim_text])?.as_dtype(t5_embed.dtype())?;
        concatenate_axis(&[t5_embed, &pad], 0)?
    } else {
        t5_embed.clone()
    })
}

#[cfg(test)]
mod retained_compile_tests {
    use super::*;
    use mlx_gen::diagnostics::{
        self, CompileDisposition, DiagnosticCounter, ToggleDisposition, RETAINED_COMPILATION,
    };
    use mlx_rs::ops::array_eq;

    fn same(lhs: &Array, rhs: &Array) -> bool {
        array_eq(lhs, rhs, None).unwrap().item::<bool>()
    }

    #[test]
    fn retained_transformer_glue_reuses_every_site_across_requests() {
        RETAINED_COMPILE_GLUE.with(|slot| *slot.borrow_mut() = None);
        let x = Array::from_slice(&[1.0f32, -2.0, 3.0, 0.5], &[1, 1, 4]);
        let scale = Array::from_slice(&[0.5f32, 0.25, -0.5, 2.0], &[1, 1, 4]);
        let shift = Array::from_slice(&[2.0f32, 2.0, 2.0, 2.0], &[1, 1, 4]);

        set_compile_glue(false);
        let eager_modulate = modulate(&x, &scale, &shift).unwrap();
        let eager_gated = gated(&x, &shift, &scale).unwrap();
        let eager_gelu = gelu_ffn(&x).unwrap();

        set_compile_glue(true);
        let scope = diagnostics::begin_request_with_toggles(
            "wan-retained-glue",
            "wan",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        for (first, second, eager) in [
            (
                modulate(&x, &scale, &shift).unwrap(),
                modulate(&x, &scale, &shift).unwrap(),
                &eager_modulate,
            ),
            (
                gated(&x, &shift, &scale).unwrap(),
                gated(&x, &shift, &scale).unwrap(),
                &eager_gated,
            ),
            (gelu_ffn(&x).unwrap(), gelu_ffn(&x).unwrap(), &eager_gelu),
        ] {
            assert!(same(&first, eager));
            assert!(same(&second, eager));
        }
        let report = scope.finish();
        for site in [SITE_MODULATE, SITE_GATED, SITE_GELU_FFN] {
            for disposition in [
                CompileDisposition::RetainedMiss,
                CompileDisposition::RetainedHit,
            ] {
                assert!(report.counters.iter().any(|counter| matches!(
                    counter,
                    DiagnosticCounter::Compile {
                        site: recorded_site,
                        disposition: recorded_disposition,
                        count: 1,
                    } if *recorded_site == site && *recorded_disposition == disposition
                )));
            }
        }
        assert!(report.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                count: 6,
            }
        )));

        let next = diagnostics::begin_request_with_toggles(
            "wan-retained-glue-next",
            "wan",
            &[RETAINED_COMPILATION],
        )
        .unwrap();
        assert!(same(&gated(&x, &shift, &scale).unwrap(), &eager_gated));
        let next = next.finish();
        assert!(next.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Compile {
                site: SITE_GATED,
                disposition: CompileDisposition::RetainedHit,
                count: 1,
            }
        )));

        let baseline = diagnostics::begin_request("wan-oneshot-glue", "wan").unwrap();
        assert!(same(
            &modulate(&x, &scale, &shift).unwrap(),
            &eager_modulate
        ));
        assert!(same(&gated(&x, &shift, &scale).unwrap(), &eager_gated));
        assert!(same(&gelu_ffn(&x).unwrap(), &eager_gelu));
        let baseline = baseline.finish();
        for site in [SITE_MODULATE, SITE_GATED, SITE_GELU_FFN] {
            assert!(baseline.counters.iter().any(|counter| matches!(
                counter,
                DiagnosticCounter::Compile {
                    site: recorded_site,
                    disposition: CompileDisposition::OneShot,
                    count: 1,
                } if *recorded_site == site
            )));
        }
        assert!(!baseline.counters.iter().any(|counter| matches!(
            counter,
            DiagnosticCounter::Toggle {
                toggle: RETAINED_COMPILATION,
                disposition: ToggleDisposition::Applied,
                ..
            }
        )));

        set_compile_glue(false);
        RETAINED_COMPILE_GLUE.with(|slot| *slot.borrow_mut() = None);
    }
}

/// Load a biased `[out, in]` Linear as a core [`AdaptableLinear`] (every Wan DiT `nn.Linear` is
/// biased). The dense base mirrors MLX's `nn.Linear` exactly — a **fused** `addmm(bias, x, Wᵀ)`
/// (accumulate `x·Wᵀ`, add bias, round once) — so it is bit-for-bit identical to the previous
/// hand-rolled `Linear::forward` on every existing path (a separate `matmul`+`add` double-rounds in
/// bf16, ~1.4e-3/layer, the gap that once localized to `q_proj`; the fusion is a no-op under f32
/// activations). Using `AdaptableLinear` makes the base **quantizable in place** ([`quantize`](
/// AdaptableLinear::quantize), sc-2682) and adapter-ready (sc-2683 / sc-2393) without changing the
/// dense numerics. `forward` is dtype-agnostic: the result dtype follows `x`.
///
/// When `quant` is `Some` (a **pre-quantized snapshot** — the `config.json` `quantization` block) and
/// this Linear carries packed weights on disk (`.scales` present), build the base **quantized
/// directly** from the on-disk parts (the `loading.py` consume path) instead of loading dense bf16.
/// `.scales` presence is the per-Linear signal (only the `_quantize_predicate` Linears are packed;
/// embeddings/norms/head stay dense), exactly mirroring the reference's predicate.
fn load_linear(w: &Weights, prefix: &str, quant: Option<WanQuant>) -> Result<AdaptableLinear> {
    if let (Some(q), Some(scales)) = (quant, w.get(&format!("{prefix}.scales"))) {
        return Ok(AdaptableLinear::from_quantized_parts(
            w.require(&format!("{prefix}.weight"))?.clone(),
            scales.clone(),
            w.require(&format!("{prefix}.biases"))?.clone(),
            w.get(&format!("{prefix}.bias")).cloned(),
            q.group_size,
            q.bits,
        ));
    }
    mlx_gen::quant::lin(w, prefix, true, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

fn f32(x: &Array) -> Result<Array> {
    Ok(x.as_dtype(Dtype::Float32)?)
}

fn bf16(x: &Array) -> Result<Array> {
    Ok(x.as_dtype(Dtype::Bfloat16)?)
}

/// `WanLayerNorm` with `elementwise_affine=False` — `mx.fast.layer_norm(x, None, None, eps)`.
fn ln(x: &Array, eps: f32) -> Result<Array> {
    Ok(layer_norm(x, None, None, eps)?)
}

/// Push a linear's quantized packs (`wq`/`scales`/`biases` + optional bias) into `out` for the
/// eval-to-free pass (sc-5360); a dense linear contributes nothing.
fn push_quant_arrays<'a>(lin: &'a AdaptableLinear, out: &mut Vec<&'a Array>) {
    if let Some((wq, scales, biases, bias, _, _)) = lin.quantized_params() {
        out.push(wq);
        out.push(scales);
        out.push(biases);
        if let Some(bias) = bias {
            out.push(bias);
        }
    }
}

#[derive(Clone)]
struct SelfAttention {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    norm_q: Array, // qk-RMSNorm over the full dim
    norm_k: Array,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    eps: f32,
    /// sc-4942 — run the SDPA segment inside an `mlx::checkpoint` so its backward recomputes the
    /// decomposed attention (MLX has no fused SDPA backward) instead of retaining the per-layer seq²
    /// probability matrix. Training-only; `false` on the inference path (byte-identical).
    ckpt_sdpa: bool,
    /// Ladder rung 3 (sc-15528). [`AttentionBudget::UNBOUNDED`] is the load default and takes the
    /// bare `scaled_dot_product_attention` line, so every pre-rung-3 caller is byte-identical.
    attn_budget: AttentionBudget,
}

impl SelfAttention {
    fn load(w: &Weights, prefix: &str, cfg: &WanModelConfig) -> Result<Self> {
        let head_dim = cfg.dim / cfg.num_heads;
        let q = cfg.quantization;
        Ok(Self {
            q: load_linear(w, &format!("{prefix}.q"), q)?,
            k: load_linear(w, &format!("{prefix}.k"), q)?,
            v: load_linear(w, &format!("{prefix}.v"), q)?,
            o: load_linear(w, &format!("{prefix}.o"), q)?,
            norm_q: w.require(&format!("{prefix}.norm_q.weight"))?.clone(),
            norm_k: w.require(&format!("{prefix}.norm_k.weight"))?.clone(),
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.eps as f32,
            ckpt_sdpa: false,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    /// Quantize the four projections to Q4/Q8 in place (`_quantize_predicate`'s `.self_attn.{q,k,v,o}`).
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.q.quantize(bits, group)?;
        self.k.quantize(bits, group)?;
        self.v.quantize(bits, group)?;
        self.o.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this attention's quantized packs (sc-5360 eval-to-free).
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for lin in [&self.q, &self.k, &self.v, &self.o] {
            push_quant_arrays(lin, out);
        }
    }

    /// Route a LoRA-training target (`q`/`k`/`v`/`o`) to its [`AdaptableLinear`] (sc-3046).
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["q"] => Some(&mut self.q),
            ["k"] => Some(&mut self.k),
            ["v"] => Some(&mut self.v),
            ["o"] => Some(&mut self.o),
            _ => None,
        }
    }

    /// Route a ComfyUI/lightx2v diff-patch target to this attention's qk-RMSNorm gain (sc-15326).
    /// RMSNorm here is weight-only, so a `.diff_b` on `norm_q`/`norm_k` resolves to nothing and is
    /// surfaced as a skip rather than inventing an offset the reference module does not have. These
    /// gains are dense on **every** quant tier (`_quantize_predicate` packs only the attn/FFN Linears),
    /// which is what makes a fold through this surface tier-independent.
    fn norm_param_mut(&mut self, path: &[&str], part: DiffPatchPart) -> Option<&mut Array> {
        match (path, part) {
            (["norm_q"], DiffPatchPart::Weight) => Some(&mut self.norm_q),
            (["norm_k"], DiffPatchPart::Weight) => Some(&mut self.norm_k),
            _ => None,
        }
    }

    /// sc-15326 — test-only **field-level** view of this attention's qk-RMSNorm gains, in the
    /// [`WAN_BLOCK_NORM_DIFF_PATCH_TARGETS`] order (`norm_q`, then `norm_k`). Names the two fields
    /// **directly** rather than routing through [`norm_param_mut`](Self::norm_param_mut), which is
    /// exactly the point: a routing test that both writes and reads through the accessor passes under
    /// any consistent bijection (including a `norm_q`↔`norm_k` or weight↔bias swap), so the read-back
    /// side has to name the fields.
    #[cfg(test)]
    pub(crate) fn norm_diff_patch_fields(&self) -> [&Array; 2] {
        [&self.norm_q, &self.norm_k]
    }

    /// `x_mod`: `[B, L, dim]` (f32). `cos`/`sin`: `[L, 1, half_d]` (bf16). Returns `[B, L, dim]` bf16.
    /// Batched over `B` (the CFG cond/uncond branches) — attention never mixes batch elements, so the
    /// `B=2` result is bit-identical to two `B=1` calls (the cos/sin broadcast across batch + heads).
    fn forward(&self, x_mod: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        self.forward_split(x_mod, cos, sin, x_mod, cos, sin)
    }

    /// Self-attention with the **query side and the key/value side supplied separately** — the seam
    /// sc-18322's token pruning needs.
    ///
    /// [`forward`](Self::forward) is `forward_split(x, cos, sin, x, cos, sin)`, and the
    /// **single-cast** guard below is what makes that delegation free rather than a hidden regression:
    /// when the query and key/value inputs are the same tensor, the bf16 cast runs **once** and the
    /// result is shared, exactly as the pre-sc-18322 body's one `xw` did. Two casts would have added a
    /// duplicate full `[B, L, dim]` bf16 transient per block per step — ~227 MiB at the dense 5B's
    /// production geometry — to the production path of every Wan MLX provider, in the one lane where
    /// memory is the binding constraint. The values would have agreed, so no parity test would have
    /// caught it.
    ///
    /// Pruning passes a gathered `[B, L', dim]` query stream (with its RoPE tables gathered to the same
    /// `L'`) against the **full** `[B, L, dim]` key/value stream, so every surviving query still attends
    /// over every token — see [`crate::token_pruning`] for why that bound matters. The fused MLX SDPA
    /// already runs with `Sq != Sk` on the rung-3 query-chunking path, and each query row's softmax is
    /// over all keys and independent of the other rows, so a *subset* of query rows is as sound as a
    /// contiguous *block* of them. Returns `[B, L', dim]` — the caller restores full length.
    fn forward_split(
        &self,
        x_q: &Array,
        cos_q: &Array,
        sin_q: &Array,
        x_kv: &Array,
        cos_kv: &Array,
        sin_kv: &Array,
    ) -> Result<Array> {
        // Matmuls run bf16 (the reference's `x.astype(w_dtype)`); the f32 residual is restored by the
        // block's modulation. q/k get full-dim bf16 RMSNorm before the head split; RoPE applies in
        // f32 on bf16 cos/sin then casts back to bf16 for the bf16 SDPA.
        //
        let (xq, xkv, _casts) = split_attention_casts(x_q, x_kv)?;
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x_q.shape()[0];
        let sq = x_q.shape()[1];
        let skv = x_kv.shape()[1];

        // A bounded budget evaluates inside the attention call, so any full-sequence input still bound
        // here would stay resident through it. Keep none: no `q`/`k` shadowing, and drop the casts.
        let q = bf16(&crate::rope::rope_apply(
            &f32(&rms_norm(&self.q.forward(&xq)?, &self.norm_q, self.eps)?
                .reshape(&[b, sq, n, d])?)?,
            cos_q,
            sin_q,
        )?)?
        .transpose_axes(&[0, 2, 1, 3])?;
        let k = bf16(&crate::rope::rope_apply(
            &f32(&rms_norm(&self.k.forward(&xkv)?, &self.norm_k, self.eps)?
                .reshape(&[b, skv, n, d])?)?,
            cos_kv,
            sin_kv,
        )?)?
        .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&xkv)?
            .reshape(&[b, skv, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        drop((xq, xkv));

        let out = sdpa_maybe_checkpoint(&q, &k, &v, self.scale, self.ckpt_sdpa, self.attn_budget)?;
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, sq, n * d])?;
        self.o.forward(&out)
    }

    /// **Causal cached** self-attention — the Krea Realtime autoregressive delta (sc-8436, S3). Mirrors
    /// `causal_model.py::CausalWanSelfAttention.forward` (the cached `else` branch): q/k/v are projected
    /// and qk-RMSNorm'd exactly as [`forward`](Self::forward), the caller-supplied **offset** RoPE
    /// `cos`/`sin` are applied to q and k (so this chunk's keys carry their global temporal position),
    /// and this chunk's queries `[B, n, S, d]` attend over `[prev_k ‖ new_k]` / `[prev_v ‖ new_v]` under
    /// the caller-built block-causal additive `mask` (`0` allowed, `-inf` masked; `None` = every key
    /// allowed, the single-block AR step).
    ///
    /// `prev_k`/`prev_v` are the **already-windowed** cached post-RoPE keys / raw values
    /// `[B, n, S_prev, d]` from earlier chunks (or `None` for the first chunk) — the cache append/read /
    /// windowing policy is the caller's (`mlx_gen_krea_realtime`), so the reused Wan attention only
    /// concatenates + scores. Returns `(out [B, S, dim] bf16, new_k [B, n, S, d] bf16,
    /// new_v [B, n, S, d] bf16)`: `new_k`/`new_v` are **this chunk's** post-RoPE k / raw v for the
    /// caller to append to its running cache. Inference-only (no SDPA checkpointing).
    #[allow(clippy::too_many_arguments)]
    fn forward_causal(
        &self,
        x_mod: &Array,
        cos: &Array,
        sin: &Array,
        prev_k: Option<&Array>,
        prev_v: Option<&Array>,
        mask: Option<&Array>,
        packed_attention: Option<(&mut dyn CausalPackedAttention, usize)>,
    ) -> Result<(Array, Array, Array)> {
        // q/k/v projection + qk-RMSNorm + offset-RoPE + head split — byte-identical to `forward`.
        let xw = bf16(x_mod)?;
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x_mod.shape()[0];
        let s = x_mod.shape()[1];

        let q = rms_norm(&self.q.forward(&xw)?, &self.norm_q, self.eps)?;
        let k = rms_norm(&self.k.forward(&xw)?, &self.norm_k, self.eps)?;
        let q = bf16(&crate::rope::rope_apply(
            &f32(&q.reshape(&[b, s, n, d])?)?,
            cos,
            sin,
        )?)?
        .transpose_axes(&[0, 2, 1, 3])?;
        let k = bf16(&crate::rope::rope_apply(
            &f32(&k.reshape(&[b, s, n, d])?)?,
            cos,
            sin,
        )?)?
        .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&xw)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;

        // Prepend the cached window along the key/value time axis (axis 2) for the SDPA read; the
        // returned k/v are THIS chunk's only, so the caller owns the running cache growth.
        let (k_read, v_read) = match (prev_k, prev_v) {
            (Some(pk), Some(pv)) => (
                concatenate_axis(&[pk, &k], 2)?,
                concatenate_axis(&[pv, &v], 2)?,
            ),
            _ => (k.clone(), v.clone()),
        };

        let out = match packed_attention {
            Some((backend, layer)) => backend.attend(layer, &q, &k, &v, mask, self.scale)?,
            None => None,
        };
        let out = match out {
            Some(out) => out,
            None => AttentionOp::attend_bhsd(
                &q,
                &k_read,
                &v_read,
                self.scale,
                mask.map_or(AttnMask::None, AttnMask::Additive),
                AttnPolicy::dense().with_plan(AttentionPlan::budgeted(self.attn_budget)),
            )?,
        };
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        Ok((self.o.forward(&out)?, k, v))
    }

    /// Toggle SDPA-segment checkpointing (sc-4942). Training-only — see `ckpt_sdpa`.
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.ckpt_sdpa = on;
    }
}

/// Run `scaled_dot_product_attention`, optionally inside an `mlx::checkpoint` segment (sc-4942). When
/// `ckpt` is on, q/k/v are the threaded inputs (grads to the QKV projections — and their LoRA — flow
/// through them) and only the f32 `scale` is captured; the backward recomputes the decomposed
/// attention for this layer alone, so the seq² probability matrix is a per-layer transient rather than
/// retained across all blocks. `ckpt = false` is byte-identical to the bare call (inference).
///
/// The `ckpt` arm is taken FIRST and always runs unbounded: `eval` inside an autograd trace is
/// invalid, so gradient checkpointing and a rung-3 budget are mutually exclusive by construction
/// rather than by convention. A training forward therefore stays `UNBOUNDED` whatever is declared.
fn sdpa_maybe_checkpoint(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    ckpt: bool,
    budget: AttentionBudget,
) -> Result<Array> {
    if !ckpt {
        // Ladder rung 3 (sc-15528). On MLX the saving is NOT a bounded score tensor — `fast::sdpa` is
        // a fused Metal kernel that already streams them — it is the per-chunk `eval` cutting the lazy
        // graph. See `mlx_gen::attention`'s module docs, and do not carry the Candle figure across.
        return AttentionOp::attend_bhsd(
            q,
            k,
            v,
            scale,
            AttnMask::None,
            AttnPolicy::dense().with_plan(AttentionPlan::budgeted(budget)),
        );
    }
    AttentionOp::attend_checkpointed(q, k, v, scale, AttnMask::None, true)
}

/// SC-20686 operation name of one Wan cross-attention read over its cached text K/V (Metal lane).
pub(crate) const SC20686_CROSS_KV_READ: &str = "CrossAttention::forward(cached-text-kv)";

#[derive(Clone)]
struct CrossAttention {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    eps: f32,
    /// sc-4942 — SDPA-segment checkpointing (training-only). See [`SelfAttention::ckpt_sdpa`].
    ckpt_sdpa: bool,
    /// Ladder rung 3 (sc-15528). See [`SelfAttention::attn_budget`].
    attn_budget: AttentionBudget,
}

impl CrossAttention {
    fn load(w: &Weights, prefix: &str, cfg: &WanModelConfig) -> Result<Self> {
        let head_dim = cfg.dim / cfg.num_heads;
        let q = cfg.quantization;
        Ok(Self {
            q: load_linear(w, &format!("{prefix}.q"), q)?,
            k: load_linear(w, &format!("{prefix}.k"), q)?,
            v: load_linear(w, &format!("{prefix}.v"), q)?,
            o: load_linear(w, &format!("{prefix}.o"), q)?,
            norm_q: w.require(&format!("{prefix}.norm_q.weight"))?.clone(),
            norm_k: w.require(&format!("{prefix}.norm_k.weight"))?.clone(),
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.eps as f32,
            ckpt_sdpa: false,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    /// Toggle SDPA-segment checkpointing (sc-4942). Training-only — see [`SelfAttention::ckpt_sdpa`].
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.ckpt_sdpa = on;
    }

    /// Quantize the four projections to Q4/Q8 in place (`_quantize_predicate`'s `.cross_attn.{q,k,v,o}`).
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.q.quantize(bits, group)?;
        self.k.quantize(bits, group)?;
        self.v.quantize(bits, group)?;
        self.o.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this attention's quantized packs (sc-5360 eval-to-free).
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for lin in [&self.q, &self.k, &self.v, &self.o] {
            push_quant_arrays(lin, out);
        }
    }

    /// Route a LoRA-training target (`q`/`k`/`v`/`o`) to its [`AdaptableLinear`] (sc-3046).
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["q"] => Some(&mut self.q),
            ["k"] => Some(&mut self.k),
            ["v"] => Some(&mut self.v),
            ["o"] => Some(&mut self.o),
            _ => None,
        }
    }

    /// Route a ComfyUI/lightx2v diff-patch target to this attention's qk-RMSNorm gain (sc-15326).
    /// RMSNorm here is weight-only, so a `.diff_b` on `norm_q`/`norm_k` resolves to nothing and is
    /// surfaced as a skip rather than inventing an offset the reference module does not have. These
    /// gains are dense on **every** quant tier (`_quantize_predicate` packs only the attn/FFN Linears),
    /// which is what makes a fold through this surface tier-independent.
    fn norm_param_mut(&mut self, path: &[&str], part: DiffPatchPart) -> Option<&mut Array> {
        match (path, part) {
            (["norm_q"], DiffPatchPart::Weight) => Some(&mut self.norm_q),
            (["norm_k"], DiffPatchPart::Weight) => Some(&mut self.norm_k),
            _ => None,
        }
    }

    /// sc-15326 — test-only **field-level** view of this attention's qk-RMSNorm gains, in the
    /// [`WAN_BLOCK_NORM_DIFF_PATCH_TARGETS`] order (`norm_q`, then `norm_k`). Names the two fields
    /// **directly** rather than routing through [`norm_param_mut`](Self::norm_param_mut), which is
    /// exactly the point: a routing test that both writes and reads through the accessor passes under
    /// any consistent bijection (including a `norm_q`↔`norm_k` or weight↔bias swap), so the read-back
    /// side has to name the fields.
    #[cfg(test)]
    pub(crate) fn norm_diff_patch_fields(&self) -> [&Array; 2] {
        [&self.norm_q, &self.norm_k]
    }

    /// Cached K/V from the (bf16) text context `[B, L_ctx, dim]` — computed once, reused per step.
    /// `B` is the forward batch (2 for CFG cond+uncond, 1 otherwise); returns `(k, v)` each
    /// `[B, n, L_ctx, d]`.
    fn prepare_kv(&self, context: &Array) -> Result<(Array, Array)> {
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = context.shape()[0];
        let ctx = bf16(context)?;
        let k = rms_norm(&self.k.forward(&ctx)?, &self.norm_k, self.eps)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&ctx)?
            .reshape(&[b, -1, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        Ok((k, v))
    }

    /// `x`: `[B, L, dim]` (f32). `(k, v)`: cached `[B, n, L_ctx, d]` (bf16). Returns `[B, L, dim]` bf16.
    fn forward(&self, x: &Array, kv: &(Array, Array)) -> Result<Array> {
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x.shape()[0];
        let s = x.shape()[1];
        let q = rms_norm(&self.q.forward(&bf16(x)?)?, &self.norm_q, self.eps)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        // SC-20686 Metal lane: a read window only for a registered campaign cache (`None` — no
        // evaluation, no allocation — for every ordinary render and every non-campaign caller).
        let sc20686 = mlx_gen::sc20686::begin_read(
            mlx_gen::sc20686::cross_kv_cache_id(kv).map(mlx_gen::sc20686::ReadTarget::Cache),
            &[&q, &kv.0, &kv.1],
        )?;
        let out = sdpa_maybe_checkpoint(
            &q,
            &kv.0,
            &kv.1,
            self.scale,
            self.ckpt_sdpa,
            self.attn_budget,
        )?;
        mlx_gen::sc20686::finish_read(sc20686, &out, SC20686_CROSS_KV_READ, true)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        self.o.forward(&out)
    }

    /// [`forward`](Self::forward) with Normalized Attention Guidance: `kv` holds the cached text K/V
    /// of both prompts on the row axis and `nag` declares their rows (see [`gen_core::nag`]). The
    /// queries are computed once; the shared [`mlx_gen::nag::attend`] op guides them. Inference
    /// only, so a checkpointed (training) attention refuses.
    ///
    /// [`gen_core::nag`]: mlx_gen::gen_core::nag
    fn forward_nag(&self, x: &Array, kv: &(Array, Array), nag: AttnNag<'_>) -> Result<Array> {
        if self.ckpt_sdpa {
            return Err(Error::Unsupported(
                "wan: NAG is inference-only and cannot run under SDPA checkpointing".into(),
            ));
        }
        let (n, d) = (self.num_heads as i32, self.head_dim as i32);
        let b = x.shape()[0];
        let s = x.shape()[1];
        let q = rms_norm(&self.q.forward(&bf16(x)?)?, &self.norm_q, self.eps)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let out = mlx_gen::nag::attend(
            AttnInputs::new(&q, &kv.0, &kv.1).with_nag(nag),
            AttnPolicy::dense()
                .with_plan(AttentionPlan::budgeted(self.attn_budget))
                .with_scale(AttnScale::Explicit(self.scale)),
        )?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
        self.o.forward(&out)
    }

    /// [`forward_nag`](Self::forward_nag) for a per-request [`WanCrossNag`] block binding: `kv` is the
    /// positive text cache alone and the binding's negative K/V is appended on the row axis.
    fn forward_bound_nag(
        &self,
        x: &Array,
        kv: &(Array, Array),
        nag: BlockNag<'_>,
    ) -> Result<Array> {
        self.forward_nag(x, &nag.pack(kv)?, nag.attn())
    }
}

/// Normalized Attention Guidance on the Wan text cross-attention of one request (SW-7522): every
/// block's negative-prompt K/V (prepared once, like the positive cache, through the transformer that
/// runs), the declared query rows and the resolved controls. Only the generated video rows are
/// guided; conditioning rows ([`mlx_gen::gen_core::nag::NagSpan::shared`]) keep the positive result.
/// Self-attention, the FFN and the time modulation never read the negative prompt.
pub struct WanCrossNag {
    negative_kv: Vec<(Array, Array)>,
    layout: mlx_gen::gen_core::nag::NagLayout,
    config: mlx_gen::gen_core::NagConfig,
}

/// One block's NAG operands.
#[derive(Clone, Copy)]
pub(crate) struct BlockNag<'a> {
    kv: &'a (Array, Array),
    layout: &'a mlx_gen::gen_core::nag::NagLayout,
    config: &'a mlx_gen::gen_core::NagConfig,
}

impl WanCrossNag {
    /// Bind NAG for `transformer`: `negative` is the negative prompt's projected context
    /// ([`WanTransformer::embed_text`] of the same transformer), `positive_rows` the positive
    /// caption's rows and `queries` the video token rows.
    pub fn new(
        transformer: &WanTransformer,
        negative: &Array,
        positive_rows: usize,
        queries: &[mlx_gen::gen_core::nag::NagSpan],
        config: mlx_gen::gen_core::NagConfig,
    ) -> Result<Self> {
        let layout = gen_core_family::wan_nag::cross_layout(
            queries,
            positive_rows,
            negative.shape()[1] as usize,
        )?;
        let negative_kv = transformer.prepare_cross_kv(negative)?;
        Ok(Self {
            negative_kv,
            layout,
            config,
        })
    }

    /// Bind NAG from a negative K/V the caller already prepared per block (one `(K, V)` per block,
    /// each `[B, heads, rows, head_dim]`), e.g. through a block stream's windowed preparation
    /// (SW-7522). `positive_rows` and `queries` as in [`Self::new`].
    pub fn from_prepared(
        negative_kv: Vec<(Array, Array)>,
        positive_rows: usize,
        queries: &[mlx_gen::gen_core::nag::NagSpan],
        config: mlx_gen::gen_core::NagConfig,
    ) -> Result<Self> {
        let negative_rows = negative_kv
            .first()
            .map(|(k, _)| k.shape()[2] as usize)
            .ok_or_else(|| Error::Msg("wan NAG: no prepared negative K/V".into()))?;
        let layout = gen_core_family::wan_nag::cross_layout(queries, positive_rows, negative_rows)?;
        Ok(Self {
            negative_kv,
            layout,
            config,
        })
    }

    /// Every array this binding holds, for one evaluation with the request caches.
    pub fn arrays(&self) -> Vec<&Array> {
        self.negative_kv.iter().flat_map(|(k, v)| [k, v]).collect()
    }

    /// The resolved controls.
    pub fn config(&self) -> &mlx_gen::gen_core::NagConfig {
        &self.config
    }

    /// The declared rows.
    pub fn layout(&self) -> &mlx_gen::gen_core::nag::NagLayout {
        &self.layout
    }

    pub(crate) fn block(&self, index: usize) -> Result<BlockNag<'_>> {
        let kv = self
            .negative_kv
            .get(index)
            .ok_or_else(|| Error::Msg(format!("wan NAG: no negative K/V for block {index}")))?;
        Ok(BlockNag {
            kv,
            layout: &self.layout,
            config: &self.config,
        })
    }
}

impl<'a> BlockNag<'a> {
    /// The text K/V of both prompts on the row axis, positive first, as the layout declares.
    fn pack(&self, positive: &(Array, Array)) -> Result<(Array, Array)> {
        let k = concatenate_axis(&[&positive.0, &self.kv.0.as_dtype(positive.0.dtype())?], 2)?;
        let v = concatenate_axis(&[&positive.1, &self.kv.1.as_dtype(positive.1.dtype())?], 2)?;
        Ok((k, v))
    }

    /// The declaration the shared op reads.
    fn attn(&self) -> AttnNag<'a> {
        AttnNag {
            layout: self.layout,
            config: self.config,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Block {
    modulation: Array, // [1, 6, dim]
    self_attn: SelfAttention,
    cross_attn: CrossAttention,
    norm3_w: Array, // cross-attn norm (affine LayerNorm)
    norm3_b: Array,
    ffn_fc1: AdaptableLinear,
    ffn_fc2: AdaptableLinear,
    eps: f32,
}

impl Block {
    pub(crate) fn load(w: &Weights, i: usize, cfg: &WanModelConfig) -> Result<Self> {
        let p = format!("blocks.{i}");
        Ok(Self {
            modulation: f32(w.require(&format!("{p}.modulation"))?)?,
            self_attn: SelfAttention::load(w, &format!("{p}.self_attn"), cfg)?,
            cross_attn: CrossAttention::load(w, &format!("{p}.cross_attn"), cfg)?,
            norm3_w: f32(w.require(&format!("{p}.norm3.weight"))?)?,
            norm3_b: f32(w.require(&format!("{p}.norm3.bias"))?)?,
            ffn_fc1: load_linear(w, &format!("{p}.ffn.fc1"), cfg.quantization)?,
            ffn_fc2: load_linear(w, &format!("{p}.ffn.fc2"), cfg.quantization)?,
            eps: cfg.eps as f32,
        })
    }

    /// Quantize this block's `_quantize_predicate` surface (self/cross attn `q/k/v/o` + `ffn.fc1/fc2`)
    /// to Q4/Q8 in place. The modulation table, `norm3`, and the qk-RMSNorm weights stay dense.
    pub(crate) fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.self_attn.quantize(bits, group)?;
        self.cross_attn.quantize(bits, group)?;
        self.ffn_fc1.quantize(bits, group)?;
        self.ffn_fc2.quantize(bits, group)?;
        Ok(())
    }

    /// Apply ladder rung 3's attention budget to both of this block's SDPA seams (sc-15528).
    pub(crate) fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.self_attn.attn_budget = budget;
        self.cross_attn.attn_budget = budget;
    }

    /// Collect this block's quantized packs (sc-5360 eval-to-free).
    pub(crate) fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.self_attn.push_quant_arrays(out);
        self.cross_attn.push_quant_arrays(out);
        push_quant_arrays(&self.ffn_fc1, out);
        push_quant_arrays(&self.ffn_fc2, out);
    }

    /// Route a LoRA-training target into this block's `self_attn`/`cross_attn` projections or its
    /// `ffn.fc1`/`ffn.fc2` (sc-3046) — the per-block adaptable surface.
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["self_attn", rest @ ..] => self.self_attn.adaptable_mut(rest),
            ["cross_attn", rest @ ..] => self.cross_attn.adaptable_mut(rest),
            ["ffn", "fc1"] => Some(&mut self.ffn_fc1),
            ["ffn", "fc2"] => Some(&mut self.ffn_fc2),
            _ => None,
        }
    }

    /// Route a diff-patch target to this block's dense norm parameters (sc-15326): the two attentions'
    /// qk-RMSNorm gains, and the affine cross-attention LayerNorm `norm3` (both halves). Every one of
    /// them stays dense at Q4/Q8, so a lightx2v step-distill file's 200 `.diff` + 40 `norm3.diff_b`
    /// deltas fold identically on every tier.
    fn norm_param_mut(&mut self, path: &[&str], part: DiffPatchPart) -> Option<&mut Array> {
        match (path, part) {
            (["self_attn", rest @ ..], _) => self.self_attn.norm_param_mut(rest, part),
            (["cross_attn", rest @ ..], _) => self.cross_attn.norm_param_mut(rest, part),
            (["norm3"], DiffPatchPart::Weight) => Some(&mut self.norm3_w),
            (["norm3"], DiffPatchPart::Bias) => Some(&mut self.norm3_b),
            _ => None,
        }
    }

    /// sc-15326 — test-only **field-level** view of this block's six diff-patch norm parameters, in
    /// the exact order of [`WAN_BLOCK_NORM_DIFF_PATCH_TARGETS`]. Every entry names its struct field
    /// directly (`norm3_w` is the LayerNorm **gain**, `norm3_b` its **bias** — the γ/β passed to
    /// `layer_norm` in both [`forward`](Self::forward) and [`forward_causal`](Self::forward_causal)),
    /// so the routing test can assert that a marker stamped through `norm_param_mut` landed on the
    /// parameter the forward actually reads. Round-tripping through the accessor cannot do that: a
    /// weight↔bias swap in the match arms above is self-consistent and would read back clean while
    /// corrupting the render on all 40 blocks.
    #[cfg(test)]
    pub(crate) fn norm_diff_patch_fields(&self) -> [&Array; 6] {
        let [sq, sk] = self.self_attn.norm_diff_patch_fields();
        let [cq, ck] = self.cross_attn.norm_diff_patch_fields();
        [sq, sk, cq, ck, &self.norm3_w, &self.norm3_b]
    }

    pub(crate) fn prepare_kv(&self, context: &Array) -> Result<(Array, Array)> {
        self.cross_attn.prepare_kv(context)
    }

    /// Toggle SDPA-segment checkpointing on both attentions (sc-4942).
    fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.self_attn.set_sdpa_checkpoint(on);
        self.cross_attn.set_sdpa_checkpoint(on);
    }

    /// `x`: `[B, L, dim]` (f32, `B` = CFG batch). `e`: `[1, L_e, 6, dim]` f32 time modulation —
    /// `L_e = 1` for the **scalar** timestep (T2V; broadcasts over both tokens and the CFG batch),
    /// `L_e = L` for the **per-token** timestep (TI2V mask-blend `t_tokens`, sc-2680; broadcasts over
    /// the CFG batch only). Every modulation/residual op below is broadcast over `B`; only the
    /// self/cross attention reshapes to `B`.
    pub(crate) fn forward(
        &self,
        x: &Array,
        e: &Array,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        self.forward_nag(x, e, kv, None, cos, sin)
    }

    /// [`Self::forward`] with the request's NAG on the text cross-attention (SW-7522). `None` is
    /// exactly [`Self::forward`].
    pub(crate) fn forward_nag(
        &self,
        x: &Array,
        e: &Array,
        kv: &(Array, Array),
        nag: Option<BlockNag<'_>>,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        // adaLN-6vec modulation, f32 (promotes the residual stream). [1,6,dim] + [1,L_e,6,dim] →
        // [1,L_e,6,dim], split into 6 × [1,L_e,dim] (shift/scale/gate for self-attn, then FFN).
        let dim = self.self_attn.num_heads as i32 * self.self_attn.head_dim as i32;
        let m = add(&self.modulation, e)?; // [1, L_e, 6, dim] f32
        let l_e = m.shape()[1];
        let p = split(&m, 6, 2)?;
        let v = |i: usize| -> Result<Array> { Ok(p[i].reshape(&[1, l_e, dim])?) };
        let (e0, e1, e2) = (v(0)?, v(1)?, v(2)?);
        let (e3, e4, e5) = (v(3)?, v(4)?, v(5)?);

        // Self-attention.
        let x_mod = modulate(&ln(x, self.eps)?, &e1, &e0)?;
        let y = self.self_attn.forward(&x_mod, cos, sin)?;
        let x = gated(x, &y, &e2)?;

        // Cross-attention (affine LayerNorm on context-side query, no modulation).
        let x_cross = layer_norm(&x, Some(&self.norm3_w), Some(&self.norm3_b), self.eps)?;
        let cross = match nag {
            None => self.cross_attn.forward(&x_cross, kv)?,
            Some(nag) => self.cross_attn.forward_bound_nag(&x_cross, kv, nag)?,
        };
        let x = add(&x, &cross)?;

        // Gated-GELU FFN (bf16 matmuls; the reference's `x.astype(w_dtype)`).
        let x_mod = modulate(&ln(&x, self.eps)?, &e4, &e3)?;
        let y = gelu_ffn(&self.ffn_fc1.forward(&bf16(&x_mod)?)?)?;
        let y = self.ffn_fc2.forward(&y)?;
        gated(&x, &y, &e5)
    }

    /// [`forward`](Self::forward) with **token pruning** (sc-18322): each of the block's three sublayer
    /// contributions is computed only for the tokens `keep` selects, and the dropped tokens pass through
    /// **bit-exactly**.
    ///
    /// The pass-through exactness is a property of Wan's residual structure rather than a tolerance:
    /// every residual here is `x + gate·y` or `x + y`, and [`TokenKeepSet::restore`] fills a dropped
    /// row's `y` with an exact zero, so that row leaves the block holding precisely the bits it entered
    /// with. Each sublayer restores full length immediately after its output projection — before the
    /// residual add, and after the projection because the projections carry biases, so a zero-filled
    /// *input* would emerge as the bias rather than as zero.
    ///
    /// Self-attention's key/value side reads the **full** stream, so surviving queries still attend over
    /// every token; cross-attention's K/V come from the text context and never depended on the latent
    /// token count.
    ///
    /// Per-token time modulation (`L_e == L`, the TI2V mask-blend) is **refused**: `e0..e5` would have to
    /// be gathered in lockstep and `apply_head` broadcasts the modulation against the token axis, so a
    /// mismatch there is a silent broadcast rather than an error. That route declares no pruning and
    /// refuses a non-exact plan at the provider (`pipeline::refuse_unwired_approximation`); this guard is
    /// the local backstop.
    pub(crate) fn forward_pruned(
        &self,
        x: &Array,
        e: &Array,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
        keep: &crate::token_pruning::TokenKeepSet,
    ) -> Result<Array> {
        let dim = self.self_attn.num_heads as i32 * self.self_attn.head_dim as i32;
        let m = add(&self.modulation, e)?;
        let l_e = m.shape()[1];
        if l_e != 1 {
            return Err(Error::Msg(format!(
                "wan: token pruning does not support per-token time modulation (L_e={l_e}); the TI2V \
                 mask-blend route declares no pruning"
            )));
        }
        let p = split(&m, 6, 2)?;
        let v = |i: usize| -> Result<Array> { Ok(p[i].reshape(&[1, l_e, dim])?) };
        let (e0, e1, e2) = (v(0)?, v(1)?, v(2)?);
        let (e3, e4, e5) = (v(3)?, v(4)?, v(5)?);

        // Self-attention: queries from the kept rows, keys/values from the whole stream.
        let x_mod = modulate(&ln(x, self.eps)?, &e1, &e0)?;
        let x_mod_keep = keep.gather(&x_mod, 1)?;
        let (cos_keep, sin_keep) = (keep.gather(cos, 0)?, keep.gather(sin, 0)?);
        let y =
            self.self_attn
                .forward_split(&x_mod_keep, &cos_keep, &sin_keep, &x_mod, cos, sin)?;
        let x = gated(x, &keep.restore(&y)?, &e2)?;

        // Cross-attention: the text K/V are token-count independent, so only the query side prunes.
        let x_cross = layer_norm(&x, Some(&self.norm3_w), Some(&self.norm3_b), self.eps)?;
        let x_cross_keep = keep.gather(&x_cross, 1)?;
        let y = self.cross_attn.forward(&x_cross_keep, kv)?;
        let x = add(&x, &keep.restore(&y)?)?;

        // Gated-GELU FFN — per-token by construction, so a row subset is exactly that row subset.
        let x_mod = modulate(&ln(&x, self.eps)?, &e4, &e3)?;
        let x_mod_keep = keep.gather(&x_mod, 1)?;
        let y = gelu_ffn(&self.ffn_fc1.forward(&bf16(&x_mod_keep)?)?)?;
        let y = self.ffn_fc2.forward(&y)?;
        gated(&x, &keep.restore(&y)?, &e5)
    }

    /// **Causal cached** block forward — the Krea Realtime AR delta (sc-8436, S3). Identical wiring to
    /// [`forward`](Self::forward) — the same adaLN-6vec modulation, cross-attention over the cached text
    /// K/V, and gated-GELU FFN are **reused verbatim** — except the self-attention runs
    /// [`SelfAttention::forward_causal`] over the persistent KV cache under the block-causal `mask`, with
    /// the caller's **offset** RoPE. Returns `(x_out [B, S, dim], new_k, new_v)` where `new_k`/`new_v`
    /// are this chunk's post-RoPE k / raw v `[B, n, S, d]` for the caller to append to layer `i`'s cache.
    /// With `nag`, `kv` carries both prompts' text K/V and the text cross-attention is guided
    /// ([`CrossAttention::forward_nag`]); self-attention and the FFN never read the negative prompt.
    #[allow(clippy::too_many_arguments)]
    fn forward_causal(
        &self,
        x: &Array,
        e: &Array,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
        prev_k: Option<&Array>,
        prev_v: Option<&Array>,
        mask: Option<&Array>,
        packed_attention: Option<(&mut dyn CausalPackedAttention, usize)>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Array, Array)> {
        // adaLN-6vec modulation — identical to `forward`.
        let dim = self.self_attn.num_heads as i32 * self.self_attn.head_dim as i32;
        let m = add(&self.modulation, e)?;
        let l_e = m.shape()[1];
        let p = split(&m, 6, 2)?;
        let v = |i: usize| -> Result<Array> { Ok(p[i].reshape(&[1, l_e, dim])?) };
        let (e0, e1, e2) = (v(0)?, v(1)?, v(2)?);
        let (e3, e4, e5) = (v(3)?, v(4)?, v(5)?);

        // Self-attention — the causal cached delta.
        let x_mod = modulate(&ln(x, self.eps)?, &e1, &e0)?;
        let (y, new_k, new_v) = self.self_attn.forward_causal(
            &x_mod,
            cos,
            sin,
            prev_k,
            prev_v,
            mask,
            packed_attention,
        )?;
        let x = gated(x, &y, &e2)?;

        // Cross-attention (reused verbatim — text context, position-independent).
        let x_cross = layer_norm(&x, Some(&self.norm3_w), Some(&self.norm3_b), self.eps)?;
        let y = match nag {
            Some(nag) => self.cross_attn.forward_nag(&x_cross, kv, nag)?,
            None => self.cross_attn.forward(&x_cross, kv)?,
        };
        let x = add(&x, &y)?;

        // Gated-GELU FFN (reused verbatim).
        let x_mod = modulate(&ln(&x, self.eps)?, &e4, &e3)?;
        let y = gelu_ffn(&self.ffn_fc1.forward(&bf16(&x_mod)?)?)?;
        let y = self.ffn_fc2.forward(&y)?;
        Ok((gated(&x, &y, &e5)?, new_k, new_v))
    }
}

/// A per-block trainable LoRA target threaded into the gradient-checkpoint closure (sc-4942): the
/// block-local resolution path (e.g. `["self_attn", "q"]` or `["ffn", "fc1"]`) and the factor-map keys
/// for its A/B, so [`WanTransformer::forward_train_checkpointed`] can pull each block's live factors
/// out of the traced `LoraParams` and re-install them inside the recompute segment. Built by the
/// trainer from its resolved target paths.
pub struct BlockLoraRef {
    pub local: Vec<String>,
    pub a_key: String,
    pub b_key: String,
}

/// The Wan DiT (5B dense T2V). Holds the loaded weights + the precomputed RoPE table.
pub struct WanTransformer {
    patch_embedding: AdaptableLinear,
    text_embedding_0: AdaptableLinear,
    text_embedding_1: AdaptableLinear,
    time_embedding_0: AdaptableLinear,
    time_embedding_1: AdaptableLinear,
    time_projection: AdaptableLinear,
    blocks: Vec<Block>,
    /// Ladder rung 4 (sc-15528): this transformer was built with
    /// [`LoadShape::DeferredMaterialization`](mlx_gen::LoadShape::DeferredMaterialization) and holds
    /// **no** blocks. `blocks` is empty and every block-reading path must route through a
    /// [`WanBlockStream`](crate::residency::WanBlockStream). Kept as an explicit flag rather than
    /// inferred from `blocks.is_empty()` so "deferred" and "degenerate zero-layer config" cannot be
    /// confused by a reader or by a future `num_layers` overlay.
    blocks_deferred: bool,
    /// Optional attached [`WanBlockStream`](crate::residency::WanBlockStream) + window size + cancel
    /// handle for deferred block streaming (`SW-7440`), enabling all cached, per-token, packed, and
    /// causal forwards to execute through `MlxBlockStack::run_streamed`.
    attached_stream: Option<(crate::residency::WanBlockStream, usize, mlx_gen::CancelFlag)>,
    /// Stored rung-3 attention budget so `set_attention_budget` applies both before and after
    /// `attach_block_stream`.
    attn_budget: AttentionBudget,
    head_modulation: Array, // [1, 2, dim]
    head: AdaptableLinear,
    rope: RopeTable,
    cfg: WanModelConfig,
}

/// LoRA **training** adapter routing (sc-3046). The Wan DiT's Linears are already core
/// [`AdaptableLinear`]s; inference *merges* deltas into the weight map at load (`apply_wan_adapters`)
/// rather than installing forward-time residuals, so the static generate path never needs this. The
/// trainer does: it injects a fresh trainable `Adapter::Lora` per target each optimizer step (via
/// [`AdaptableLinear::set_adapters`]) and the block forward applies it. Routing uses the **native**
/// Wan checkpoint naming (`blocks.{i}.self_attn.{q,k,v,o}` / `cross_attn.{…}` / `ffn.fc1`/`fc2`) — the
/// same names `apply_wan_adapters`' `normalize_wan_key` resolves to, so a saved adapter round-trips.
impl AdaptableHost for WanTransformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["blocks", i, rest @ ..] => self
                .blocks
                .get_mut(i.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            _ => None,
        }
    }

    /// Every per-block adaptable Linear, in native naming: the self/cross-attention `q/k/v/o` and the
    /// FFN `fc1`/`fc2`. The trainer filters these by the configured target suffixes (default
    /// `q`/`k`/`v`/`o` — the native analog of the reference's `to_q/k/v/to_out.0` attention surface).
    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.blocks.len() * 10);
        for i in 0..self.blocks.len() {
            for attn in ["self_attn", "cross_attn"] {
                for proj in ["q", "k", "v", "o"] {
                    out.push(format!("blocks.{i}.{attn}.{proj}"));
                }
            }
            out.push(format!("blocks.{i}.ffn.fc1"));
            out.push(format!("blocks.{i}.ffn.fc2"));
        }
        out
    }
}

/// The whole-model (non-block) adaptable Linears in **native converted** naming — the spellings
/// [`normalize_wan_key`](crate::adapters::normalize_wan_key) produces for a Wan-family LoRA's global
/// targets. Paired with [`WanTransformer::global_adaptable_mut`], which routes exactly these.
///
/// Deliberately **not** folded into [`AdaptableHost::adaptable_paths`] for [`WanTransformer`]: that
/// surface is also the LoRA **trainer**'s target enumeration ([`crate::training`]), so widening it
/// would change what a Wan fine-tune can be pointed at. This is an opt-in *inference* surface a
/// host composes in — `mlx-gen-krea-realtime` did (until its SW-F407 retirement), so a real Wan-T2V
/// step-distill LoRA (lightx2v / FastWan) installed instead of hard-erroring as an unmatched target
/// (sc-8446, S13). Those files carry genuine low-rank factors for **six** of these seven —
/// `patch_embedding` ships only a `.diff_b` bias delta — which is why a real install reports 406
/// targets against a 407-wide surface. The list stays seven wide because it describes the Linears
/// the model HAS, not the ones a given file happens to populate.
pub const WAN_GLOBAL_ADAPTABLE_PATHS: &[&str] = &[
    "patch_embedding_proj",
    "text_embedding_0",
    "text_embedding_1",
    "time_embedding_0",
    "time_embedding_1",
    "time_projection",
    "head.head",
];

/// The per-block **norm** parameters a ComfyUI/lightx2v diff-patch can fold into, as
/// `(module suffix, part)` pairs in native converted naming (sc-15326). Exactly the five norms a Wan
/// step-distill / lightning file patches: the self- and cross-attention qk-RMSNorm gains (weight-only)
/// and the affine cross-attention LayerNorm `norm3` (weight **and** bias).
///
/// Single source of truth for what [`WanTransformer::norm_param_mut`] routes, so a test can assert the
/// two agree instead of trusting a hand-kept list. Deliberately **not** part of
/// [`AdaptableHost::adaptable_paths`]: these are not `AdaptableLinear`s and are not LoRA-trainable
/// targets — they are a diff-patch fold surface only.
pub const WAN_BLOCK_NORM_DIFF_PATCH_TARGETS: &[(&str, DiffPatchPart)] = &[
    ("self_attn.norm_q", DiffPatchPart::Weight),
    ("self_attn.norm_k", DiffPatchPart::Weight),
    ("cross_attn.norm_q", DiffPatchPart::Weight),
    ("cross_attn.norm_k", DiffPatchPart::Weight),
    ("norm3", DiffPatchPart::Weight),
    ("norm3", DiffPatchPart::Bias),
];

impl WanTransformer {
    /// Route a diff-patch delta to the dense **norm** parameter at `path` (native converted
    /// naming), the norm analog of [`global_adaptable_mut`](Self::global_adaptable_mut) (sc-15326).
    /// Composed in by a host's [`AdaptableHost::diff_patch_param_mut`]; `mlx-gen-krea-realtime` did
    /// (until its SW-F407 retirement), so a lightx2v step-distill LoRA's 200 `.diff` + 40
    /// `norm3.diff_b` norm deltas landed instead of being dropped.
    ///
    /// Every parameter reachable here is dense on **every** quant tier — the reference
    /// `_quantize_predicate` packs only the per-block attention/FFN Linears — so the fold is
    /// tier-independent, unlike a weight `.diff` into a Linear.
    pub fn norm_param_mut(&mut self, path: &[&str], part: DiffPatchPart) -> Option<&mut Array> {
        match path {
            ["blocks", i, rest @ ..] => self
                .blocks
                .get_mut(i.parse::<usize>().ok()?)?
                .norm_param_mut(rest, part),
            _ => None,
        }
    }

    /// sc-15326 — test-only **field-level** view of block `i`'s six diff-patch norm parameters, in
    /// [`WAN_BLOCK_NORM_DIFF_PATCH_TARGETS`] order. See `Block::norm_diff_patch_fields`: the routing
    /// test reads back through *this* rather than through [`norm_param_mut`](Self::norm_param_mut), so
    /// a swapped or aliased match arm cannot round-trip clean.
    #[cfg(test)]
    pub(crate) fn block_norm_diff_patch_fields(&self, i: usize) -> [&Array; 6] {
        self.blocks[i].norm_diff_patch_fields()
    }

    /// Route one of the seven whole-model [`WAN_GLOBAL_ADAPTABLE_PATHS`] to its [`AdaptableLinear`], in
    /// **native converted** naming. Returns `None` for anything else — including the per-block paths,
    /// which [`AdaptableHost::adaptable_mut`] already routes; a host composes the two.
    pub fn global_adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["patch_embedding_proj"] => Some(&mut self.patch_embedding),
            ["text_embedding_0"] => Some(&mut self.text_embedding_0),
            ["text_embedding_1"] => Some(&mut self.text_embedding_1),
            ["time_embedding_0"] => Some(&mut self.time_embedding_0),
            ["time_embedding_1"] => Some(&mut self.time_embedding_1),
            ["time_projection"] => Some(&mut self.time_projection),
            ["head", "head"] => Some(&mut self.head),
            _ => None,
        }
    }

    pub fn from_weights(w: &Weights, cfg: &WanModelConfig) -> Result<Self> {
        let mut dit = Self::from_weights_without_blocks(w, cfg)?;
        dit.blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            dit.blocks.push(Block::load(w, i, cfg)?);
        }
        // Materialize at load, before any `quantize`: left lazy, the first forward's command buffers
        // wait on the safetensors reads — past the GPU watchdog on a cold page cache (sc-24245; see
        // `mlx_gen_qwen_image::loader::load_transformer_with`).
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Everything except the block stack. The single derivation both
    /// [`from_weights`](Self::from_weights) and [`from_weights_deferred`](Self::from_weights_deferred)
    /// share, so the two shapes cannot drift on the embeddings, the head or the RoPE table.
    fn from_weights_without_blocks(w: &Weights, cfg: &WanModelConfig) -> Result<Self> {
        // The patch/text/time embeddings, time_projection, and head are NOT in the reference's
        // `_quantize_predicate` (precision-sensitive) → always dense, even in a pre-quantized snapshot
        // (they carry no `.scales`), so `None`. Only the per-block attn/FFN Linears consume packed
        // weights, gated by `cfg.quantization` inside `Block::load`/`SelfAttention::load`.
        Ok(Self {
            patch_embedding: load_linear(w, "patch_embedding_proj", None)?,
            text_embedding_0: load_linear(w, "text_embedding_0", None)?,
            text_embedding_1: load_linear(w, "text_embedding_1", None)?,
            time_embedding_0: load_linear(w, "time_embedding_0", None)?,
            time_embedding_1: load_linear(w, "time_embedding_1", None)?,
            time_projection: load_linear(w, "time_projection", None)?,
            blocks: Vec::new(),
            blocks_deferred: false,
            attached_stream: None,
            attn_budget: AttentionBudget::UNBOUNDED,
            head_modulation: f32(w.require("head.modulation")?)?,
            head: load_linear(w, "head.head", None)?,
            rope: RopeTable::new(cfg.dim / cfg.num_heads),
            cfg: cfg.clone(),
        })
    }

    /// Quantize the transformer-only attention + FFN Linears to Q4/Q8 **in place** — the reference's
    /// `_quantize_predicate` surface: every block's self/cross-attention `q/k/v/o` and `ffn.fc1/fc2`.
    /// The patch/text/time embeddings, `time_projection`, modulation tables, qk/`norm3` norms, and the
    /// output head stay dense (small + precision-sensitive — the reference skips them). Mirrors
    /// `convert_wan.py::_quantize_predicate` + `loading.py` (sc-2682).
    ///
    /// `group` is the quantization group size; `None` ⇒ the mflux/reference default of 64. The core
    /// [`AdaptableLinear::quantize`] casts weight+bias to bf16 before packing so the group scales
    /// byte-match the reference's — a **no-op** for Wan, whose converted DiT is bf16-native (so the
    /// [[zimage-q8-f32-checkpoint-scales-sc2604]] chokepoint applies but never bites). Per-step compute
    /// then runs `quantized_matmul` (fp32-accumulate) on the bf16 activations the blocks already feed.
    pub fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.set_quant_bits(bits);
        }
        for block in &mut self.blocks {
            block.quantize(bits, group)?;
        }
        // sc-5360: force-materialize the quantized packs now so the per-weight bf16 dequant transient
        // frees here, instead of lazily at the first forward where (for the dual-expert renderer) both
        // experts' transients would co-reside. The packed Q4/Q8 arrays are what stays resident; eval'ing
        // them releases the bf16 source. Transparent to the result (it forces work the first forward
        // would do anyway); the win is the load-time peak.
        let mut arrays: Vec<&Array> = Vec::new();
        for block in &self.blocks {
            block.push_quant_arrays(&mut arrays);
        }
        if !arrays.is_empty() {
            MlxExecPolicy::new().materialize_all(arrays)?;
        }
        Ok(())
    }

    /// Number of transformer blocks (for the trainer's target enumeration).
    ///
    /// On a **deferred** stack (rung 4) this is the config's `num_layers` rather than `blocks.len()`,
    /// which is zero — the plan must be sized by the stack the checkpoint has, not by what is
    /// currently materialized.
    pub fn num_blocks(&self) -> usize {
        if self.blocks_deferred {
            self.cfg.num_layers
        } else {
            self.blocks.len()
        }
    }

    /// Whether this transformer holds **no** blocks and must be driven through a
    /// [`WanBlockStream`](crate::residency::WanBlockStream) — ladder rung 4 (sc-15528).
    pub fn is_deferred(&self) -> bool {
        self.blocks_deferred
    }

    /// Build every non-block component and **defer** the block stack (ladder rung 4, sc-15528).
    ///
    /// The result holds zero blocks, so the whole `blocks.*` weight set — 40 of 40 layers on a Wan
    /// A14B expert — is never materialized. `forward_packed` and every other resident block path will
    /// refuse; the caller must drive [`forward_packed_windowed`](Self::forward_packed_windowed) with a
    /// stream and a plan.
    ///
    /// This is the shape [`LoadShape::DeferredMaterialization`](mlx_gen::LoadShape::DeferredMaterialization)
    /// names, and it is the prerequisite the shared contract declares for rung 4: a window over an
    /// already-materialized trunk bounds nothing — it *adds* a copy on top.
    pub fn from_weights_deferred(w: &Weights, cfg: &WanModelConfig) -> Result<Self> {
        let mut dit = Self::from_weights_without_blocks(w, cfg)?;
        dit.blocks_deferred = true;
        // Materialize at load (sc-24245) — only the non-block tensors were read; the stream
        // materializes each block itself ([`WanBlockStream`](crate::WanBlockStream)).
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Apply ladder rung 3's attention budget to every resident block and any attached block stream.
    pub fn set_attention_budget(&mut self, budget: mlx_gen::attention::AttentionBudget) {
        self.attn_budget = budget;
        for block in &mut self.blocks {
            block.set_attention_budget(budget);
        }
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.set_attention_budget(budget);
        }
    }

    /// Attach a [`WanBlockStream`](crate::residency::WanBlockStream) and window size to a deferred
    /// transformer so `prepare_cross_kv`, `forward_cached`, `forward_tokens_cached`, `forward_packed`,
    /// and `forward_causal_chunk` stream blocks through `MlxBlockStack::run_streamed` (`SW-7440`).
    pub fn attach_block_stream(
        &mut self,
        mut stream: crate::residency::WanBlockStream,
        window: usize,
        cancel: mlx_gen::CancelFlag,
    ) -> Result<()> {
        let plan = mlx_gen::block_residency::BlockPlan::new(self.num_blocks(), window)?;
        stream.set_attention_budget(self.attn_budget);
        self.attached_stream = Some((stream, plan.window(), cancel));
        Ok(())
    }

    /// [`forward_packed`](Self::forward_packed) over a **windowed** block schedule (ladder rung 4).
    ///
    /// Identical arithmetic to `forward_packed` — same `time_embed`, same per-block call, same head —
    /// with the block stack materialized `plan.window()` blocks at a time out of a freshly re-opened
    /// lazy view and released after each window. Output is bit-identical to the resident path, which
    /// is what makes the parity contract `Exact` rather than a tolerance.
    ///
    /// `cross_kv` must already be the full per-block cache (build it once per generate with
    /// [`WanBlockStream::prepare_cross_kv_windowed`](crate::residency::WanBlockStream::prepare_cross_kv_windowed)
    /// on a deferred stack); it is small and legitimately resident, so it is not re-derived per window.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_packed_windowed(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        stream: &crate::residency::WanBlockStream,
        plan: &mlx_gen::block_residency::BlockPlan,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<Array> {
        self.forward_packed_windowed_nag(tokens, t, cross_kv, None, cos, sin, stream, plan, cancel)
    }

    /// [`forward_packed_windowed`](Self::forward_packed_windowed) with the request's NAG bound on
    /// every block as its window materializes it (SW-7522). `nag`'s negative K/V is the full
    /// per-block cache, prepared like `cross_kv` (e.g.
    /// [`WanBlockStream::prepare_cross_kv_windowed`](crate::residency::WanBlockStream::prepare_cross_kv_windowed)
    /// then [`WanCrossNag::from_prepared`]). `nag: None` is exactly the unguided windowed forward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_packed_windowed_nag(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        nag: Option<&WanCrossNag>,
        cos: &Array,
        sin: &Array,
        stream: &crate::residency::WanBlockStream,
        plan: &mlx_gen::block_residency::BlockPlan,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<Array> {
        if plan.n_blocks() != self.num_blocks() || stream.n_blocks() != self.num_blocks() {
            return Err(Error::Msg(format!(
                "wan: windowed forward plan covers {} blocks and the stream {}, but the transformer \
                 has {}",
                plan.n_blocks(),
                stream.n_blocks(),
                self.num_blocks()
            )));
        }
        if cross_kv.len() != self.num_blocks() {
            return Err(Error::Msg(format!(
                "wan: windowed forward needs one cross-K/V pair per block, got {} for {} blocks",
                cross_kv.len(),
                self.num_blocks()
            )));
        }
        let (e, e0) = self.time_embed(t)?;
        let stack = stream.block_stack()?;
        let config = mlx_gen::block_stack::BlockStackConfig::windowed(plan.window());
        let (x, _diag) = stack.run_streamed(
            0,
            &config,
            cancel,
            tokens.clone(),
            &mut mlx_gen::block_stack::NoopBlockHooks,
            || stream.open(),
            |view, index| stream.materialize(view, index),
            |x: &Array| {
                // LOAD-BEARING: MLX is lazy, so the carried activation is an unevaluated graph node
                // still referencing the window's weights. Dropping before forcing evaluation frees
                // NOTHING — silently, with correct output either way.
                MlxExecPolicy::new().materialize(x)?;
                Ok(())
            },
            |block, x, _kv, ctx| {
                let block_nag = nag.map(|nag| nag.block(ctx.local_index)).transpose()?;
                block.forward_nag(&x, &e0, &cross_kv[ctx.local_index], block_nag, cos, sin)
            },
        )?;
        self.apply_head(&x, &e)
    }

    /// Toggle SDPA-segment gradient checkpointing across the whole block stack (sc-4942) — both the
    /// self- and cross-attention SDPA of every block. The trainer arms it for the dense training
    /// forward (numerically identical to the retained backward; bounds the per-block seq² retention to
    /// one layer's transient) and turns it OFF when whole-block checkpointing is on (the block recompute
    /// already covers attention). Inference never calls this (the flag stays `false`).
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        for b in &mut self.blocks {
            b.set_sdpa_checkpoint(on);
        }
    }

    /// The DiT's current compute dtype (sc-4942), probed from the patch-embedding weight. Wan is
    /// **bf16-native** — the converted checkpoint loads bf16 and every matmul already runs bf16 (with an
    /// f32 residual stream), so this reports `Bfloat16` and the worker's `train_dtype=bf16` is honored
    /// by the load itself (no cast lever, unlike the f32-base families). Lets the trainer confirm the
    /// base precision (`None` if the patch embedding were ever quantized, which it is not — it is one of
    /// the precision-sensitive dense Linears the reference never packs).
    pub fn compute_dtype(&self) -> Option<Dtype> {
        self.patch_embedding.weight_dtype()
    }

    /// Training forward with **per-block gradient checkpointing** (sc-4942). Identical compute to
    /// [`forward`](Self::forward) at `batch = 1`, but each block runs inside an `mlx::checkpoint`
    /// segment whose explicit inputs are the block hidden state plus that block's trainable LoRA factors
    /// — so the reverse pass recomputes the block (including its cross-attention K/V from the threaded
    /// context constant) instead of retaining its activations, while gradients still flow to the LoRA
    /// params. The patchify/embed, time embedding, RoPE, and output head run normally.
    ///
    /// `params` is the live (traced) factor map; `block_targets[i]` lists block `i`'s trainable targets
    /// (block-local path + factor keys), in the order their factors are threaded as checkpoint inputs.
    /// Factors install at their f32 master dtype (matching the dense `install_training_lora_as` path),
    /// so the recompute is numerically identical. Returns the denoised `[out_dim, F, H, W]` (f32).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_checkpointed(
        &self,
        latent: &Array,
        t: f32,
        context_embed: &Array,
        params: &LoraParams,
        block_targets: &[Vec<BlockLoraRef>],
        alpha: f32,
    ) -> Result<Array> {
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let dim = self.cfg.dim as i32;
        let mut x = bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, dim])?;
        let (e, e0) = self.time_embed(t)?;
        let (cos_t, sin_t) = self.prepare_rope(grid)?;

        for (i, block) in self.blocks.iter().enumerate() {
            // Cheap clone (Arrays are refcounted): the closure must OWN its state because the backward
            // recompute runs after this frame is gone; a borrow of `self` would dangle.
            let mut blk = block.clone();
            let empty: Vec<BlockLoraRef> = Vec::new();
            let refs = block_targets.get(i).unwrap_or(&empty);
            let locals: Vec<Vec<String>> = refs.iter().map(|r| r.local.clone()).collect();
            let context_c = context_embed.clone();
            let e0_c = e0.clone();
            let cos_c = cos_t.clone();
            let sin_c = sin_t.clone();
            let alpha_c = alpha;

            // Threaded inputs: [hidden, a_0, b_0, a_1, b_1, ...] (raw `[r,in]`/`[out,r]` f32 factors).
            let mut inputs: Vec<Array> = Vec::with_capacity(1 + 2 * refs.len());
            inputs.push(x.clone());
            for r in refs {
                inputs.push(
                    params
                        .get(r.a_key.as_str())
                        .ok_or_else(|| {
                            mlx_gen::Error::Msg(format!("LoRA param missing: {}", r.a_key))
                        })?
                        .clone(),
                );
                inputs.push(
                    params
                        .get(r.b_key.as_str())
                        .ok_or_else(|| {
                            mlx_gen::Error::Msg(format!("LoRA param missing: {}", r.b_key))
                        })?
                        .clone(),
                );
            }

            let mut seg = checkpoint(move |inp: &[Array]| -> MlxResult<Vec<Array>> {
                // Reinstall the explicit-input factors with the SAME `(transpose, alpha/rank fold)`
                // `install_training_lora_as` applies (dtype=None → factors stay f32), so the
                // checkpointed block forward is numerically identical to the installed-adapter path and
                // grads route to `inp`.
                for (j, local) in locals.iter().enumerate() {
                    let a = inp[1 + 2 * j].t(); // [r,in] -> [in,r]
                    let rank = a.shape()[1] as f32;
                    let b = inp[2 + 2 * j].t().multiply(scalar(alpha_c / rank))?; // [out,r]->[r,out]·(α/r)
                    let seg_refs: Vec<&str> = local.iter().map(String::as_str).collect();
                    blk.adaptable_mut(&seg_refs)
                        .ok_or_else(|| {
                            Exception::custom(format!(
                                "checkpoint LoRA target not found: {}",
                                local.join(".")
                            ))
                        })?
                        .set_training_adapters(vec![Adapter::Lora { a, b, scale: 1.0 }]);
                }
                let kv = blk
                    .prepare_kv(&context_c)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let out = blk
                    .forward(&inp[0], &e0_c, &kv, &cos_c, &sin_c)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![out])
            });
            x = seg(&inputs)?
                .into_iter()
                .next()
                .ok_or_else(|| Error::Msg("wan: checkpoint block produced no output".into()))?;
        }

        let x = self.apply_head(&x, &e)?; // [1, L, out_dim·∏patch] f32
        let op = x.shape()[2];
        let xb = x.reshape(&[l, op])?;
        unpatchify(&xb, grid, self.cfg.out_dim, self.cfg.patch_size)
    }

    /// Pre-block training prelude for 1-block-window streaming (`SW-7433`): patchify, embed, time
    /// modulation, and RoPE tables — identical to [`Self::forward_train_checkpointed`].
    #[cfg(feature = "training")]
    #[allow(clippy::type_complexity)]
    pub(crate) fn train_prelude(
        &self,
        latent: &Array,
        t: f32,
    ) -> Result<(Array, Array, Array, Array, Array, (usize, usize, usize))> {
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let dim = self.cfg.dim as i32;
        let x = bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, dim])?;
        let (e, e0) = self.time_embed(t)?;
        let (cos_t, sin_t) = self.prepare_rope(grid)?;
        Ok((x, e, e0, cos_t, sin_t, grid))
    }

    /// Post-block training head + unpatchify (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn train_head(
        &self,
        x: &Array,
        e: &Array,
        grid: (usize, usize, usize),
    ) -> Result<Array> {
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let x = self.apply_head(x, e)?;
        let op = x.shape()[2];
        let xb = x.reshape(&[l, op])?;
        unpatchify(&xb, grid, self.cfg.out_dim, self.cfg.patch_size)
    }

    /// Load a single frozen block `layer` from a fresh lazy [`Weights`] view (`SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn load_train_block(&self, w: &Weights, layer: usize) -> Result<Block> {
        let mut blk = Block::load(w, layer, &self.cfg)?;
        blk.set_attention_budget(self.attn_budget);
        Ok(blk)
    }

    /// Clone a resident block `layer` for in-memory streaming fallback when no lazy file backing
    /// is attached.
    #[cfg(feature = "training")]
    pub(crate) fn clone_train_block(&self, layer: usize) -> Result<Block> {
        self.blocks.get(layer).cloned().ok_or_else(|| {
            Error::Msg(format!(
                "wan trainer block swap: block {layer} not resident (deferred={})",
                self.blocks_deferred
            ))
        })
    }

    /// Release resident blocks when switching an expert onto lazy 1-block-window streaming.
    #[cfg(feature = "training")]
    pub(crate) fn release_resident_blocks(&mut self) {
        self.blocks.clear();
        self.blocks.shrink_to_fit();
        self.blocks_deferred = true;
        mlx_rs::memory::clear_cache();
    }

    /// Re-materialize resident blocks from `source` (used around periodic preview rendering while
    /// 1-block-window streaming is enabled, `SW-7433`).
    #[cfg(feature = "training")]
    pub(crate) fn restore_blocks_from_source(
        &mut self,
        source: &mlx_gen::train::block_swap::LazyBlockWeights,
    ) -> Result<()> {
        let n = self.num_blocks();
        if self.blocks.len() == n && !self.blocks_deferred {
            return Ok(());
        }
        let mut view = source.open_view()?;
        let mut blocks = Vec::with_capacity(n);
        for layer in 0..n {
            blocks.push(self.load_train_block(&view, layer)?);
        }
        view.materialize_accessed()?;
        view.remove_accessed();
        self.blocks = blocks;
        self.blocks_deferred = false;
        Ok(())
    }

    /// Execute one Wan block with the given block-local LoRA params installed (`SW-7433`).
    #[cfg(feature = "training")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_train_block(
        blk: &mut Block,
        x: &Array,
        e0: &Array,
        context_embed: &Array,
        cos: &Array,
        sin: &Array,
        refs: &[BlockLoraRef],
        params: &LoraParams,
        alpha: f32,
    ) -> MlxResult<Array> {
        for r in refs {
            let a_raw = params.get(r.a_key.as_str()).ok_or_else(|| {
                Exception::custom(format!("wan block swap: LoRA param missing: {}", r.a_key))
            })?;
            let b_raw = params.get(r.b_key.as_str()).ok_or_else(|| {
                Exception::custom(format!("wan block swap: LoRA param missing: {}", r.b_key))
            })?;
            let a = a_raw.t();
            let rank = a.shape()[1] as f32;
            let b = b_raw.t().multiply(scalar(alpha / rank))?;
            let seg_refs: Vec<&str> = r.local.iter().map(String::as_str).collect();
            blk.adaptable_mut(&seg_refs)
                .ok_or_else(|| {
                    Exception::custom(format!(
                        "wan block swap: LoRA target not found: {}",
                        r.local.join(".")
                    ))
                })?
                .set_training_adapters(vec![Adapter::Lora { a, b, scale: 1.0 }]);
        }
        let kv = blk
            .prepare_kv(context_embed)
            .map_err(|e| Exception::custom(e.to_string()))?;
        blk.forward(x, e0, &kv, cos, sin)
            .map_err(|e| Exception::custom(e.to_string()))
    }

    /// Embed a single T5 prompt embedding `[L_text, text_dim]` → `[1, text_len, dim]` (bf16),
    /// zero-padded to `text_len`. Mirrors `WanModel.embed_text` for one prompt.
    pub fn embed_text(&self, t5_embed: &Array) -> Result<Array> {
        let ctx = pad_text_context(t5_embed, self.cfg.text_len)?;
        let ctx = ctx.reshape(&[1, self.cfg.text_len as i32, t5_embed.shape()[1]])?;
        let h = self.text_embedding_0.forward(&ctx)?;
        let h = gelu_tanh(&h)?;
        // Cast to bf16 (the reference's `.astype(model_dtype)`); the cross-attn K/V run bf16.
        bf16(&self.text_embedding_1.forward(&h)?)
    }

    /// Sinusoidal time embedding `e` `[1, dim]` (f32) + the 6-vector modulation `e0` `[1,1,6,dim]`.
    fn time_embed(&self, t: f32) -> Result<(Array, Array)> {
        let pos = Array::from_slice(&[t], &[1]);
        let sin_emb =
            timestep_sincos_with_spec(&pos, self.cfg.freq_dim, &SinusoidSpec::host_f64_freqs())?; // [1, freq_dim]
        let e = self
            .time_embedding_1
            .forward(&silu(&self.time_embedding_0.forward(&sin_emb)?)?)?; // [1, dim] f32
        let e0 =
            self.time_projection
                .forward(&silu(&e)?)?
                .reshape(&[1, 1, 6, self.cfg.dim as i32])?; // [1,1,6,dim] f32
        Ok((e, e0))
    }

    /// Per-token time embedding `e` `[1, L, dim]` (f32) + the 6-vector modulation `e0`
    /// `[1, L, 6, dim]` from a per-token timestep vector `t_tokens` `[1, L]` (the TI2V mask-blend
    /// path, sc-2680 — first-frame tokens frozen at `t=0`). Mirrors `WanModel.__call__`'s `t.ndim==2`
    /// branch (`sinusoidal_embedding_1d` over the `[1,L]` positions, then the same time MLP/projection).
    fn time_embed_tokens(&self, t_tokens: &Array) -> Result<(Array, Array)> {
        let l = t_tokens.shape()[1];
        let pos = t_tokens.reshape(&[l])?; // [L]
        let sin_emb =
            timestep_sincos_with_spec(&pos, self.cfg.freq_dim, &SinusoidSpec::host_f64_freqs())?
                .reshape(&[1, l, self.cfg.freq_dim as i32])?; // [1, L, freq_dim]
        let e = self
            .time_embedding_1
            .forward(&silu(&self.time_embedding_0.forward(&sin_emb)?)?)?; // [1, L, dim] f32
        let e0 =
            self.time_projection
                .forward(&silu(&e)?)?
                .reshape(&[1, l, 6, self.cfg.dim as i32])?; // [1, L, 6, dim] f32
        Ok((e, e0))
    }

    /// Output head: modulated LayerNorm + projection → `[1, L, out_dim·∏patch]` (f32). `e` is the
    /// time embedding `[1, dim]` (T2V) or per-token `[1, L, dim]` (TI2V, sc-2680); `head.modulation`
    /// `[1,2,dim]` broadcasts over `L_e` either way (the reference `Head.__call__`'s `e.ndim` branch).
    fn apply_head(&self, x: &Array, e: &Array) -> Result<Array> {
        let dim = self.cfg.dim as i32;
        let l_e = if e.shape().len() == 2 {
            1
        } else {
            e.shape()[1]
        };
        // head.modulation [1,2,dim] + e [1,L_e,1,dim] → [1,L_e,2,dim], split into shift e0 / scale e1.
        let m = add(&self.head_modulation, &e.reshape(&[1, l_e, 1, dim])?)?;
        let p = split(&m, 2, 2)?;
        let e0 = p[0].reshape(&[1, l_e, dim])?;
        let e1 = p[1].reshape(&[1, l_e, dim])?;
        let x_mod = add(
            &multiply(&ln(x, self.cfg.eps as f32)?, &add(&e1, scalar(1.0))?)?,
            &e0,
        )?;
        self.head.forward(&x_mod)
    }

    /// Per-stage capture for parity bisection: `(x_embed, e_time, e0_mod, x_block0, x_blocks,
    /// x_head)`. Mirrors [`forward`](Self::forward) but returns the intermediate hiddens.
    pub fn forward_capture(
        &self,
        latent: &Array,
        t: f32,
        context_embed: &Array,
    ) -> Result<Vec<Array>> {
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let x_embed =
            bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, self.cfg.dim as i32])?;
        let (e, e0) = self.time_embed(t)?;
        // bf16 cos/sin (the reference's `prepare_rope` builds them in the weight dtype = bf16).
        let (cos_t, sin_t) = self.rope.precompute_cos_sin(grid)?;
        let (cos_t, sin_t) = (bf16(&cos_t)?, bf16(&sin_t)?);
        let mut x = x_embed.clone();
        let mut x_block0 = x_embed.clone();
        for (i, block) in self.blocks.iter().enumerate() {
            let kv = block.prepare_kv(context_embed)?;
            x = block.forward(&x, &e0, &kv, &cos_t, &sin_t)?;
            if i == 0 {
                x_block0 = x.clone();
            }
        }
        let x_head = self.apply_head(&x, &e)?;
        Ok(vec![x_embed, e, e0, x_block0, x, x_head])
    }

    /// The patchify grid `(f, h, w)` for a latent `[C, F, H, W]` — constant across denoise steps (the
    /// channel count is irrelevant, so the I2V channel-concat `y` doesn't change it). Used to size the
    /// per-generate RoPE cache ([`prepare_rope`](Self::prepare_rope)).
    pub fn patch_grid(&self, latent: &Array) -> (usize, usize, usize) {
        let sh = latent.shape(); // [C, F, H, W]
        let (pt, ph, pw) = self.cfg.patch_size;
        (
            sh[1] as usize / pt,
            sh[2] as usize / ph,
            sh[3] as usize / pw,
        )
    }

    /// Precompute the **bf16** RoPE `(cos, sin)` for a constant grid — call once per generate, reuse
    /// across every denoise step (mirrors the reference's `prepare_rope`). The cos/sin depend only on
    /// the grid (not the weights), so they are identical for both MoE experts.
    pub fn prepare_rope(&self, grid: (usize, usize, usize)) -> Result<(Array, Array)> {
        let (cos_t, sin_t) = self.rope.precompute_cos_sin(grid)?;
        Ok((bf16(&cos_t)?, bf16(&sin_t)?))
    }

    /// Precompute the **bf16** RoPE `(cos, sin)` for a chunk grid `(f, h, w)` whose temporal band starts
    /// at global latent frame `start_frame` — the Krea Realtime causal-AR offset (sc-8436, S3). Thin
    /// bf16 wrapper over [`RopeTable::precompute_cos_sin_with_frame_offset`]; `start_frame = 0` equals
    /// [`prepare_rope`](Self::prepare_rope). See that method for the tail-equivalence invariant that
    /// makes a cached chunk's RoPE match its position in a full-sequence pass.
    pub fn prepare_rope_with_frame_offset(
        &self,
        grid: (usize, usize, usize),
        start_frame: usize,
    ) -> Result<(Array, Array)> {
        let (cos_t, sin_t) = self
            .rope
            .precompute_cos_sin_with_frame_offset(grid, start_frame)?;
        Ok((bf16(&cos_t)?, bf16(&sin_t)?))
    }

    /// Precompute every block's cross-attention K/V from the (CFG-batched) embedded context — call
    /// once per generate, reuse across all steps (mirrors the reference's `prepare_cross_kv`).
    /// `context_batch`: `[B, text_len, dim]` (bf16) from [`embed_text`](Self::embed_text), with the
    /// cond/uncond contexts stacked on the batch axis when CFG is on. Returns one `(k, v)` per block,
    /// each `[B, n, text_len, d]`.
    pub fn prepare_cross_kv(&self, context_batch: &Array) -> Result<Vec<(Array, Array)>> {
        if self.blocks_deferred {
            let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                Error::Msg(
                    "wan: deferred transformer requires an attached block stream or \
                     WanBlockStream::prepare_cross_kv_windowed"
                        .into(),
                )
            })?;
            let plan = mlx_gen::block_residency::BlockPlan::new(self.num_blocks(), *window)?;
            return stream.prepare_cross_kv_windowed(context_batch, &plan, cancel);
        }
        self.blocks
            .iter()
            .map(|block| block.prepare_kv(context_batch))
            .collect()
    }

    /// Full DiT forward over a **single** latent shared across the CFG batch, reusing the per-generate
    /// RoPE + cross-K/V caches. `latent`: `[C, F, H, W]` (f32, already channel-concatenated with the
    /// I2V `y` by the caller). `t`: integer-valued timestep. `cross_kv`: per-block `(k, v)` from
    /// [`prepare_cross_kv`](Self::prepare_cross_kv) (`[batch, n, text_len, d]`). `cos`/`sin`: from
    /// [`prepare_rope`](Self::prepare_rope). `batch` is the cross-K/V batch width (2 for CFG, 1 for the
    /// cfg-disabled path). Returns one denoised `[out_dim, F, H, W]` (f32) **per batch element**
    /// (`[cond, uncond]` for CFG).
    ///
    /// The single latent is patchified once and broadcast to `batch` (the reference's `all_same`
    /// path) — the cond/uncond branches diverge only at the first cross-attention (different context
    /// K/V), so the `B=2` forward is bit-identical to two `B=1` forwards but launches each GPU kernel
    /// once instead of twice (the small-seq CFG win, sc-2853).
    /// The shared cached DiT forward (F-022): patchify → embed → broadcast over the CFG batch → block
    /// loop with the per-block modulation `e0` → head with `e` → per-batch unpatchify. The scalar
    /// [`forward_cached`](Self::forward_cached) and per-token
    /// [`forward_tokens_cached`](Self::forward_tokens_cached) paths differ **only** in how they build
    /// `(e, e0)` (scalar `time_embed` vs per-token `time_embed_tokens`), so they precompute it and pass
    /// it in here — keeping the ~45-line body in one place so the TI2V path can't silently diverge.
    ///
    /// `trunk` is the sc-18322 **denoise feature cache**, and `None` — the state every pre-existing
    /// caller is in — is byte-for-byte the pre-sc-18322 body: the `is_some` below is the only added
    /// instruction, and the block loop, its inputs and its dtypes are untouched. When present the block
    /// stack is either run and its aggregate residual retained, or skipped and the retained residual
    /// reapplied, per the declared policy. See [`crate::feature_cache`] — including why the
    /// evaluation/cancel discipline is unaffected (the step loop owns both, outside this branch).
    #[allow(clippy::too_many_arguments)]
    fn forward_with_modulation(
        &self,
        latent: &Array,
        e: &Array,
        e0: &Array,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
        trunk: Option<&mut crate::feature_cache::TrunkCache>,
        prune: Option<&crate::token_pruning::TokenPruner>,
        nag: Option<&WanCrossNag>,
    ) -> Result<Vec<Array>> {
        if nag.is_some() && (batch != 1 || prune.is_some() || trunk.is_some()) {
            return Err(Error::Unsupported(
                "wan: NAG runs CFG off on the exact denoise path (no CFG batch, token pruning or \
                 feature cache)"
                    .into(),
            ));
        }
        let block_nag = |index: usize| -> Result<Option<BlockNag<'_>>> {
            nag.map(|nag| nag.block(index)).transpose()
        };
        // Patchify + embed once; cast to bf16 to start the block stream (reference casts to w_dtype).
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let dim = self.cfg.dim as i32;
        let x1 = bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, dim])?;
        // Broadcast the shared patch embedding across the CFG batch (the reference's `broadcast_to`).
        let x = if batch > 1 {
            broadcast_to(&x1, &[batch as i32, l, dim])?
        } else {
            x1
        };

        // One block-stack traversal, with or without pruning. Every block restores full token length
        // before returning, so the two approximate mechanisms compose without either knowing about the
        // other and `apply_head` / `unpatchify` below see the shape they always saw (sc-18322).
        let run_blocks = |mut x: Array| -> Result<Array> {
            if self.blocks_deferred {
                let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                    Error::Msg("wan: deferred transformer requires an attached block stream".into())
                })?;
                let stack = stream.block_stack()?;
                let config = mlx_gen::block_stack::BlockStackConfig::windowed(*window);
                let mut hooks = mlx_gen::step_cache::StepCacheSingleBlockHooks::new(
                    mlx_gen::block_stack::NoopBlockHooks,
                );
                let (out, _diag) = stack.run_streamed(
                    0,
                    &config,
                    cancel,
                    x,
                    &mut hooks,
                    || stream.open(),
                    |view, index| stream.materialize(view, index),
                    |state: &Array| {
                        MlxExecPolicy::new().materialize(state)?;
                        Ok(())
                    },
                    |block, state, _kv, ctx| {
                        let kv = &cross_kv[ctx.local_index];
                        match prune {
                            None => block.forward_nag(
                                &state,
                                e0,
                                kv,
                                block_nag(ctx.local_index)?,
                                cos,
                                sin,
                            ),
                            Some(pruner) => {
                                let keep = pruner.keep_for_block(ctx.local_index)?;
                                block.forward_pruned(&state, e0, kv, cos, sin, keep)
                            }
                        }
                    },
                )?;
                return Ok(out);
            }
            match prune {
                // The pre-sc-18322 block loop, unchanged when step_cache is inactive.
                None => {
                    if let Some(((first_block, rest_blocks), (first_kv, rest_kvs))) =
                        self.blocks.split_first().zip(cross_kv.split_first())
                    {
                        x = mlx_gen::step_cache::run_single_stream(
                            self.blocks.len(),
                            x,
                            |h_in| {
                                first_block.forward_nag(
                                    &h_in,
                                    e0,
                                    first_kv,
                                    block_nag(0)?,
                                    cos,
                                    sin,
                                )
                            },
                            |mut h| {
                                for (index, (block, kv)) in
                                    rest_blocks.iter().zip(rest_kvs.iter()).enumerate()
                                {
                                    h = block.forward_nag(
                                        &h,
                                        e0,
                                        kv,
                                        block_nag(index + 1)?,
                                        cos,
                                        sin,
                                    )?;
                                }
                                Ok(h)
                            },
                        )?;
                    }
                }
                Some(pruner) => {
                    // The rotation happens HERE, per block: `keep_for_block` selects the
                    // `(step + block) % stride` phase, so no position is dropped by every block of a
                    // step and key/value staleness is bounded to one block (sc-18322, see
                    // `crate::token_pruning`).
                    for (index, (block, kv)) in self.blocks.iter().zip(cross_kv.iter()).enumerate()
                    {
                        let keep = pruner.keep_for_block(index)?;
                        x = block.forward_pruned(&x, e0, kv, cos, sin, keep)?;
                    }
                }
            }
            Ok(x)
        };

        let x = match trunk {
            // The pre-sc-18322 path, unchanged.
            None => run_blocks(x)?,
            Some(cache) => {
                if cache.recomputes()? {
                    let x_in = x.clone();
                    let x = run_blocks(x)?;
                    cache.capture(&x_in, &x)?;
                    x
                } else {
                    cache.reuse(&x)?
                }
            }
        };

        let x = self.apply_head(&x, e)?; // [batch, L, out_dim·∏patch] f32
        let op = x.shape()[2];

        // Unpatchify each batch element back to [out_dim, F, H, W].
        if batch == 1 {
            let xb = x.reshape(&[l, op])?;
            return Ok(vec![unpatchify(
                &xb,
                grid,
                self.cfg.out_dim,
                self.cfg.patch_size,
            )?]);
        }
        let mut out = Vec::with_capacity(batch);
        for part in split(&x, batch as i32, 0)? {
            let xb = part.reshape(&[l, op])?;
            out.push(unpatchify(
                &xb,
                grid,
                self.cfg.out_dim,
                self.cfg.patch_size,
            )?);
        }
        Ok(out)
    }

    /// Drive **one** block's pruned forward directly (sc-18322).
    ///
    /// The pass-through exactness of a dropped token is only observable at a *block's* own output — by
    /// the time the stack finishes, every token has been touched by some block's full-stream key/value
    /// side. `#[cfg(test)]`, like the mechanism's other bypasses.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn block_forward_pruned_for_test(
        &self,
        index: usize,
        x: &Array,
        t: f32,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
        keep: &crate::token_pruning::TokenKeepSet,
    ) -> Result<Array> {
        let (_, e0) = self.time_embed(t)?;
        self.blocks[index].forward_pruned(x, &e0, kv, cos, sin, keep)
    }

    /// One block's **exact** forward at the same modulation `block_forward_pruned_for_test` uses — the
    /// control the pruning full-key assertion compares against.
    #[cfg(test)]
    pub(crate) fn block_forward_for_test(
        &self,
        index: usize,
        x: &Array,
        t: f32,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        let (_, e0) = self.time_embed(t)?;
        self.blocks[index].forward(x, &e0, kv, cos, sin)
    }

    /// One block's pruned forward under a **per-token** time modulation, to reach the guard that refuses
    /// it. `t_tokens` is `[1, L]`, the TI2V mask-blend shape.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn block_forward_pruned_per_token_for_test(
        &self,
        index: usize,
        x: &Array,
        t_tokens: &Array,
        kv: &(Array, Array),
        cos: &Array,
        sin: &Array,
        keep: &crate::token_pruning::TokenKeepSet,
    ) -> Result<Array> {
        let (_, e0) = self.time_embed_tokens(t_tokens)?;
        self.blocks[index].forward_pruned(x, &e0, kv, cos, sin, keep)
    }

    /// **The pre-sc-18322 cached forward, copied verbatim, as an independent test control.**
    ///
    /// A byte-identity claim needs a reference the production code cannot influence. Comparing
    /// [`forward_cached`](Self::forward_cached) against
    /// [`forward_cached_approx`](Self::forward_cached_approx)`(.., None, None)` cannot do that — the
    /// former is a one-line delegation to the latter, so both sides run the same instructions and the
    /// comparison holds no matter what either does. This is the honest control: the block loop, the
    /// block body and the self-attention body as they stood at `2a42ab64c`, transcribed, calling **none**
    /// of the sc-18322 code paths.
    ///
    /// Test-side duplication is the point — production keeps its single path, and this copy diverging
    /// from it is exactly what the comparison is for. It is `#[cfg(test)]`, so it costs a production
    /// build nothing.
    #[cfg(test)]
    pub(crate) fn forward_cached_pre_sc18322_control(
        &self,
        latent: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
    ) -> Result<Vec<Array>> {
        let (e, e0) = self.time_embed(t)?;
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let dim = self.cfg.dim as i32;
        let x1 = bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, dim])?;
        let mut x = if batch > 1 {
            broadcast_to(&x1, &[batch as i32, l, dim])?
        } else {
            x1
        };

        for (block, kv) in self.blocks.iter().zip(cross_kv.iter()) {
            x = control_block_forward(block, &x, &e0, kv, cos, sin)?;
        }

        let x = self.apply_head(&x, &e)?;
        let op = x.shape()[2];
        if batch == 1 {
            let xb = x.reshape(&[l, op])?;
            return Ok(vec![unpatchify(
                &xb,
                grid,
                self.cfg.out_dim,
                self.cfg.patch_size,
            )?]);
        }
        let mut out = Vec::with_capacity(batch);
        for part in split(&x, batch as i32, 0)? {
            let xb = part.reshape(&[l, op])?;
            out.push(unpatchify(
                &xb,
                grid,
                self.cfg.out_dim,
                self.cfg.patch_size,
            )?);
        }
        Ok(out)
    }

    pub fn forward_cached(
        &self,
        latent: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
    ) -> Result<Vec<Array>> {
        self.forward_cached_approx(latent, t, cross_kv, cos, sin, batch, None, None)
    }

    /// [`forward_cached`](Self::forward_cached) carrying the sc-18322 **denoise feature cache**.
    ///
    /// `trunk: None` is exactly [`forward_cached`](Self::forward_cached) — that is how the byte-identity
    /// of the off path is guaranteed rather than asserted: there is one body, and the off path is the
    /// arm of it that existed before. See [`crate::feature_cache`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_approx(
        &self,
        latent: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
        trunk: Option<&mut crate::feature_cache::TrunkCache>,
        prune: Option<&crate::token_pruning::TokenPruner>,
    ) -> Result<Vec<Array>> {
        self.forward_cached_approx_nag(latent, t, cross_kv, cos, sin, batch, trunk, prune, None)
    }

    /// [`forward_cached_approx`](Self::forward_cached_approx) with the request's NAG (SW-7522).
    /// NAG runs only on the exact B=1 path: a feature cache, token pruning or a CFG batch alongside
    /// it is refused with a typed error.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_approx_nag(
        &self,
        latent: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
        trunk: Option<&mut crate::feature_cache::TrunkCache>,
        prune: Option<&crate::token_pruning::TokenPruner>,
        nag: Option<&WanCrossNag>,
    ) -> Result<Vec<Array>> {
        let (e, e0) = self.time_embed(t)?;
        self.forward_with_modulation(
            latent, &e, &e0, cross_kv, cos, sin, batch, trunk, prune, nag,
        )
    }

    /// [`forward_cached`](Self::forward_cached) with the request's NAG on every block's text
    /// cross-attention (SW-7522); `nag: None` is exactly [`forward_cached`](Self::forward_cached).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cached_nag(
        &self,
        latent: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
        nag: Option<&WanCrossNag>,
    ) -> Result<Vec<Array>> {
        self.forward_cached_approx_nag(latent, t, cross_kv, cos, sin, batch, None, None, nag)
    }

    /// [`forward_tokens_cached`](Self::forward_tokens_cached) with the request's NAG (SW-7522).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_cached_nag(
        &self,
        latent: &Array,
        t_tokens: &Array,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
        nag: Option<&WanCrossNag>,
    ) -> Result<Vec<Array>> {
        let (e, e0) = self.time_embed_tokens(t_tokens)?;
        self.forward_with_modulation(latent, &e, &e0, cross_kv, cos, sin, batch, None, None, nag)
    }

    /// Full DiT forward for a single latent (B=1). `latent`: `[C, F, H, W]` (f32). `t`: integer-valued
    /// timestep. `context_embed`: `[1, text_len, dim]` (bf16) from [`embed_text`](Self::embed_text).
    /// Returns the denoised `[out_dim, F, H, W]` (f32).
    ///
    /// A convenience wrapper that builds the RoPE + cross-K/V caches on the fly and runs the B=1
    /// [`forward_cached`](Self::forward_cached) path — bit-identical to the cached denoise loop for a
    /// single branch. The denoise loops ([`denoise`](crate::pipeline::denoise) /
    /// [`denoise_moe`](crate::pipeline::denoise_moe)) build the caches once per generate instead.
    pub fn forward(&self, latent: &Array, t: f32, context_embed: &Array) -> Result<Array> {
        let grid = self.patch_grid(latent);
        let (cos_t, sin_t) = self.prepare_rope(grid)?;
        let cross_kv = self.prepare_cross_kv(context_embed)?;
        let mut preds = self.forward_cached(latent, t, &cross_kv, &cos_t, &sin_t, 1)?;
        preds
            .pop()
            .ok_or_else(|| Error::Msg("wan: forward_cached produced no output for batch=1".into()))
    }

    /// Patch-embed one latent `[C, F, H, W]` (f32) into the DiT token stream `[1, L, dim]` (bf16) +
    /// its patch grid `(f, h, w)` — the embedding half of [`Self::forward_cached`] exposed as a
    /// seam (introduced for the since-retired Bernini renderer, sc-4706) for a caller that
    /// patch-embeds the noisy target **and** each conditioning source separately (each with its own
    /// source-id RoPE) and concatenates them on the token axis before a single packed forward. `L =
    /// f·h·w`.
    pub fn patch_embed_tokens(&self, latent: &Array) -> Result<(Array, (usize, usize, usize))> {
        let (tokens, grid) = patchify(latent, self.cfg.patch_size)?;
        let l = (grid.0 * grid.1 * grid.2) as i32;
        let x =
            bf16(&self.patch_embedding.forward(&tokens)?)?.reshape(&[1, l, self.cfg.dim as i32])?;
        Ok((x, grid))
    }

    /// Run the block stack + output head over a **pre-embedded, pre-packed** token sequence
    /// `tokens` `[1, L, dim]` (bf16) with caller-supplied RoPE `cos`/`sin` `[L, 1, half_d]` and the
    /// (scalar-timestep) cross-attention K/V cache — returning the per-token velocity `[1, L,
    /// out_dim·∏patch]` (f32) **without** unpatchifying. This is [`Self::forward_cached`]'s body
    /// minus the (single-latent) patchify in / unpatchify out (introduced for the since-retired
    /// Bernini renderer, sc-4706): at batch 1 a packed `[sources…, target]` sequence is plain full
    /// self-attention (the reference's varlen attention with a single `cu_seqlens` segment), so the
    /// caller assembles the token + RoPE concat, calls this once, then slices the target tokens and
    /// unpatchifies them.
    pub fn forward_packed(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        self.forward_packed_nag(tokens, t, cross_kv, None, cos, sin)
    }

    /// [`forward_packed`](Self::forward_packed) with the request's NAG on every block's text
    /// cross-attention (SW-7522): `nag` declares which packed rows are guided (the target segment)
    /// and which stay unguided (the packed conditioning sources). A deferred stack with an attached
    /// block stream runs [`forward_packed_windowed_nag`](Self::forward_packed_windowed_nag). `nag:
    /// None` is exactly [`forward_packed`](Self::forward_packed).
    pub fn forward_packed_nag(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        nag: Option<&WanCrossNag>,
        cos: &Array,
        sin: &Array,
    ) -> Result<Array> {
        if self.blocks_deferred {
            let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                Error::Msg(
                    "wan: deferred transformer requires forward_packed_windowed or an attached \
                     block stream"
                        .into(),
                )
            })?;
            let plan = mlx_gen::block_residency::BlockPlan::new(self.num_blocks(), *window)?;
            return self.forward_packed_windowed_nag(
                tokens, t, cross_kv, nag, cos, sin, stream, &plan, cancel,
            );
        }
        let (e, e0) = self.time_embed(t)?;
        let mut x = tokens.clone();
        for (index, (block, kv)) in self.blocks.iter().zip(cross_kv.iter()).enumerate() {
            let block_nag = nag.map(|nag| nag.block(index)).transpose()?;
            x = block.forward_nag(&x, &e0, kv, block_nag, cos, sin)?;
        }
        self.apply_head(&x, &e)
    }

    /// **Causal autoregressive** chunk forward over a persistent per-layer KV cache — the Krea Realtime
    /// S3 core (sc-8436). Runs the full block stack + output head over a **pre-embedded, pre-broadcast**
    /// chunk `tokens` `[B, S, dim]` (bf16, from [`patch_embed_tokens`](Self::patch_embed_tokens)),
    /// reusing every non-self-attention piece of the block verbatim while each block's self-attention
    /// attends over `[prev_self_kv[i] ‖ this-chunk]` under the caller's block-causal `mask` and **offset**
    /// RoPE `cos`/`sin` (from [`prepare_rope_with_frame_offset`](Self::prepare_rope_with_frame_offset)).
    ///
    /// This is the additive AR analogue of [`forward_packed`](Self::forward_packed): the caller
    /// (`mlx_gen_krea_realtime`) owns the KV-cache append/read/windowing and mask construction and passes
    /// the per-layer windowed cache in; `prev_self_kv` is either **empty** (first chunk / full recompute)
    /// or exactly `num_layers` long. Returns `(velocity [B, S, out_dim·∏patch] f32, new_self_kv)` where
    /// `new_self_kv[i]` is layer `i`'s **this-chunk** post-RoPE k / raw v `[B, n, S, d]` for the caller
    /// to append. The scheduler / few-step renoise / AR chunk loop that drives this per block are S4.
    ///
    /// Mirrors `causal_model.py::CausalWanModel.forward`'s cached path: patch tokens in → block stack
    /// with cached causal self-attention → modulated head → per-token velocity out.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal_chunk(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        prev_self_kv: &[(Array, Array)],
        mask: Option<&Array>,
    ) -> Result<(Array, Vec<(Array, Array)>)> {
        self.forward_causal_chunk_nag(tokens, t, cross_kv, cos, sin, prev_self_kv, mask, None)
    }

    /// [`forward_causal_chunk`](Self::forward_causal_chunk) with an optional Normalized Attention
    /// Guidance declaration on every block's text cross-attention. With `Some(nag)`, each
    /// `cross_kv[i]` holds both prompts' cached text K/V on the row axis as `nag.layout` declares, and
    /// the chunk's tokens are the guided rows; the self-attention KV cache, the FFN and the time
    /// modulation never read the negative prompt. `None` is exactly the unguided forward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal_chunk_nag(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        prev_self_kv: &[(Array, Array)],
        mask: Option<&Array>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Vec<(Array, Array)>)> {
        let n_blocks = self.num_blocks();
        if !prev_self_kv.is_empty() && prev_self_kv.len() != n_blocks {
            return Err(Error::Msg(format!(
                "wan causal: prev_self_kv must be empty or one (k,v) per layer ({n_blocks}), got {}",
                prev_self_kv.len()
            )));
        }
        let (e, e0) = self.time_embed(t)?;
        if self.blocks_deferred {
            let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                Error::Msg(
                    "wan causal: deferred transformer requires an attached block stream".into(),
                )
            })?;
            let stack = stream.block_stack()?;
            let config = mlx_gen::block_stack::BlockStackConfig::windowed(*window);
            let ((x, new_self_kv), _diag) = stack.run_streamed(
                0,
                &config,
                cancel,
                (tokens.clone(), Vec::with_capacity(n_blocks)),
                &mut mlx_gen::block_stack::NoopBlockHooks,
                || stream.open(),
                |view, index| stream.materialize(view, index),
                |(state, kv_acc): &(Array, Vec<(Array, Array)>)| {
                    // Detach the activation and every appended KV pair from the window's weights
                    // before the window drops, so Metal buffers are actually released.
                    let mut arrays: Vec<&Array> = Vec::with_capacity(1 + kv_acc.len() * 2);
                    arrays.push(state);
                    for (k, v) in kv_acc {
                        arrays.push(k);
                        arrays.push(v);
                    }
                    MlxExecPolicy::new().materialize_all(arrays)?;
                    Ok(())
                },
                |block, (state, mut kv_acc), _kv, ctx| {
                    let i = ctx.local_index;
                    let (pk, pv) = match prev_self_kv.get(i) {
                        Some((k, v)) => (Some(k), Some(v)),
                        None => (None, None),
                    };
                    let (xo, nk, nv) = block.forward_causal(
                        &state,
                        &e0,
                        &cross_kv[i],
                        cos,
                        sin,
                        pk,
                        pv,
                        mask,
                        None,
                        nag,
                    )?;
                    kv_acc.push((nk, nv));
                    Ok((xo, kv_acc))
                },
            )?;
            return Ok((self.apply_head(&x, &e)?, new_self_kv));
        }
        let mut x = tokens.clone();
        let mut new_self_kv = Vec::with_capacity(self.blocks.len());
        for (i, (block, kv)) in self.blocks.iter().zip(cross_kv.iter()).enumerate() {
            let (pk, pv) = match prev_self_kv.get(i) {
                Some((k, v)) => (Some(k), Some(v)),
                None => (None, None),
            };
            let (xo, nk, nv) =
                block.forward_causal(&x, &e0, kv, cos, sin, pk, pv, mask, None, nag)?;
            x = xo;
            new_self_kv.push((nk, nv));
        }
        Ok((self.apply_head(&x, &e)?, new_self_kv))
    }

    /// Experimental variant of [`Self::forward_causal_chunk`] that gives a provider-owned packed
    /// cache backend one exact per-layer opportunity to consume q/current-K/current-V directly.
    /// Returning `Ok(None)` from the backend is a deterministic dense fallback before it changes
    /// any provider cache state; this method otherwise preserves the normal Wan block ordering,
    /// RoPE, head mapping, residuals, and returned post-RoPE K/raw-V append contract.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal_chunk_with_packed_attention(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        prev_self_kv: &[(Array, Array)],
        mask: Option<&Array>,
        backend: &mut dyn CausalPackedAttention,
    ) -> Result<(Array, Vec<(Array, Array)>)> {
        self.forward_causal_chunk_with_packed_attention_nag(
            tokens,
            t,
            cross_kv,
            cos,
            sin,
            prev_self_kv,
            mask,
            backend,
            None,
        )
    }

    /// [`forward_causal_chunk_with_packed_attention`](Self::forward_causal_chunk_with_packed_attention)
    /// with the text cross-attention NAG declaration of
    /// [`forward_causal_chunk_nag`](Self::forward_causal_chunk_nag). The packed backend owns only the
    /// self-attention read; the guided cross-attention is unchanged by it.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal_chunk_with_packed_attention_nag(
        &self,
        tokens: &Array,
        t: f32,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        prev_self_kv: &[(Array, Array)],
        mask: Option<&Array>,
        backend: &mut dyn CausalPackedAttention,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Vec<(Array, Array)>)> {
        if cross_kv.len() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "wan causal packed: expected one cross-attention cache per layer ({}), got {}",
                self.blocks.len(),
                cross_kv.len()
            )));
        }
        if !prev_self_kv.is_empty() && prev_self_kv.len() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "wan causal: prev_self_kv must be empty or one (k,v) per layer ({}), got {}",
                self.blocks.len(),
                prev_self_kv.len()
            )));
        }
        let (e, e0) = self.time_embed(t)?;
        let mut x = tokens.clone();
        let mut new_self_kv = Vec::with_capacity(self.blocks.len());
        for (i, (block, kv)) in self.blocks.iter().zip(cross_kv.iter()).enumerate() {
            let (pk, pv) = match prev_self_kv.get(i) {
                Some((k, v)) => (Some(k), Some(v)),
                None => (None, None),
            };
            let (xo, nk, nv) = block.forward_causal(
                &x,
                &e0,
                kv,
                cos,
                sin,
                pk,
                pv,
                mask,
                Some((&mut *backend, i)),
                nag,
            )?;
            x = xo;
            new_self_kv.push((nk, nv));
        }
        Ok((self.apply_head(&x, &e)?, new_self_kv))
    }

    /// TI2V **per-token-timestep** batched DiT forward (sc-2680). Identical to [`forward_cached`](
    /// Self::forward_cached) but the timestep is a **per-token** vector `t_tokens` `[1, L]` (`L` = the
    /// patch-token count = the reference's `i2v_mask_tokens · timestep`), so each token carries its own
    /// modulation — the mask-blend path freezes the first-frame tokens at `t = 0`. The per-token time
    /// embedding `e0` `[1, L, 6, dim]` is shared across the CFG batch (cond/uncond use the same
    /// timesteps), exactly like the scalar path's `e0`, so it broadcasts over `B` and the cond/uncond
    /// branches diverge only at the first cross-attention. Mirrors `WanModel.__call__`'s `t.ndim == 2`
    /// branch, run through the same cached/compiled machinery as T2V.
    pub fn forward_tokens_cached(
        &self,
        latent: &Array,
        t_tokens: &Array,
        cross_kv: &[(Array, Array)],
        cos: &Array,
        sin: &Array,
        batch: usize,
    ) -> Result<Vec<Array>> {
        let (e, e0) = self.time_embed_tokens(t_tokens)?;
        // The per-token TI2V mask-blend route is deliberately NOT wired for the sc-18322 feature cache
        // (`None`): its post-step re-blend mixes the conditioning latent back into the trajectory every
        // step, so a residual captured under one blend state is not the same quantity a later step
        // needs. `Wan::generate` refuses a non-exact plan on that route by name rather than silently
        // running it exactly. See `crate::feature_cache`.
        self.forward_with_modulation(latent, &e, &e0, cross_kv, cos, sin, batch, None, None, None)
    }

    /// B=1 per-token convenience wrapper (builds the caches on the fly + runs [`Self::forward_tokens_cached`]
    /// for a single branch) — bit-identical to the cached TI2V denoise loop for one branch. Used by the
    /// parity probes; the denoise loop ([`denoise_ti2v`](crate::pipeline::denoise_ti2v)) builds the
    /// caches once per generate.
    pub fn forward_tokens(
        &self,
        latent: &Array,
        t_tokens: &Array,
        context_embed: &Array,
    ) -> Result<Array> {
        let grid = self.patch_grid(latent);
        let (cos_t, sin_t) = self.prepare_rope(grid)?;
        let cross_kv = self.prepare_cross_kv(context_embed)?;
        let mut preds =
            self.forward_tokens_cached(latent, t_tokens, &cross_kv, &cos_t, &sin_t, 1)?;
        preds.pop().ok_or_else(|| {
            Error::Msg("wan: forward_tokens_cached produced no output for batch=1".into())
        })
    }
}

/// **`Block::forward` as it stood at `2a42ab64c`, transcribed verbatim** — the test control for
/// sc-18322's byte-identity claim. See
/// [`WanTransformer::forward_cached_pre_sc18322_control`] for why a transcription rather than a call.
///
/// The only edit from the original is `self` becoming the `block` parameter and the self-attention call
/// going to [`control_self_attn_forward`] instead of `SelfAttention::forward` (which is now a
/// delegation). Nothing else may change here: if production's block body legitimately changes, this
/// copy must be updated in the same commit, and the failing comparison is the prompt to do it.
#[cfg(test)]
fn control_block_forward(
    block: &Block,
    x: &Array,
    e: &Array,
    kv: &(Array, Array),
    cos: &Array,
    sin: &Array,
) -> Result<Array> {
    let dim = block.self_attn.num_heads as i32 * block.self_attn.head_dim as i32;
    let m = add(&block.modulation, e)?;
    let l_e = m.shape()[1];
    let p = split(&m, 6, 2)?;
    let v = |i: usize| -> Result<Array> { Ok(p[i].reshape(&[1, l_e, dim])?) };
    let (e0, e1, e2) = (v(0)?, v(1)?, v(2)?);
    let (e3, e4, e5) = (v(3)?, v(4)?, v(5)?);

    // Self-attention.
    let x_mod = modulate(&ln(x, block.eps)?, &e1, &e0)?;
    let y = control_self_attn_forward(&block.self_attn, &x_mod, cos, sin)?;
    let x = gated(x, &y, &e2)?;

    // Cross-attention (affine LayerNorm on context-side query, no modulation).
    let x_cross = layer_norm(&x, Some(&block.norm3_w), Some(&block.norm3_b), block.eps)?;
    let x = add(&x, &block.cross_attn.forward(&x_cross, kv)?)?;

    // Gated-GELU FFN (bf16 matmuls; the reference's `x.astype(w_dtype)`).
    let x_mod = modulate(&ln(&x, block.eps)?, &e4, &e3)?;
    let y = gelu_ffn(&block.ffn_fc1.forward(&bf16(&x_mod)?)?)?;
    let y = block.ffn_fc2.forward(&y)?;
    gated(&x, &y, &e5)
}

/// **`SelfAttention::forward` as it stood at `2a42ab64c`, transcribed verbatim** — note the single
/// `xw` cast, which is the property MAJOR 1's fix restores on the production path.
#[cfg(test)]
fn control_self_attn_forward(
    attn: &SelfAttention,
    x_mod: &Array,
    cos: &Array,
    sin: &Array,
) -> Result<Array> {
    let xw = bf16(x_mod)?;
    let (n, d) = (attn.num_heads as i32, attn.head_dim as i32);
    let b = x_mod.shape()[0];
    let s = x_mod.shape()[1];

    let q = rms_norm(&attn.q.forward(&xw)?, &attn.norm_q, attn.eps)?;
    let k = rms_norm(&attn.k.forward(&xw)?, &attn.norm_k, attn.eps)?;
    let q = bf16(&crate::rope::rope_apply(
        &f32(&q.reshape(&[b, s, n, d])?)?,
        cos,
        sin,
    )?)?
    .transpose_axes(&[0, 2, 1, 3])?;
    let k = bf16(&crate::rope::rope_apply(
        &f32(&k.reshape(&[b, s, n, d])?)?,
        cos,
        sin,
    )?)?
    .transpose_axes(&[0, 2, 1, 3])?;
    let v = attn
        .v
        .forward(&xw)?
        .reshape(&[b, s, n, d])?
        .transpose_axes(&[0, 2, 1, 3])?;

    let out = sdpa_maybe_checkpoint(&q, &k, &v, attn.scale, attn.ckpt_sdpa, attn.attn_budget)?;
    let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, s, n * d])?;
    attn.o.forward(&out)
}

/// The bf16 cast selection [`SelfAttention::forward_split`] performs on its two input streams
/// (sc-18322).
///
/// Its whole reason to exist as a named function is that it is the **only** observable of MAJOR 1's
/// regression: casting the same tensor twice produces equal arrays, so no value comparison can see it —
/// only object identity can, and only if a test can call exactly what production calls. Extracting it
/// here is what makes `the_unpruned_self_attention_casts_its_input_once` a real test rather than a
/// restatement of the condition.
///
/// When the two streams are the same tensor — the un-pruned path — the cast runs once and the handle is
/// shared, reproducing the pre-sc-18322 body's single `xw`. `Array::clone` is a refcount bump on the
/// same `mlx_array`, not a buffer copy. A pruned caller can never hit the shared branch, because its
/// query stream is a freshly gathered tensor.
pub(crate) fn split_attention_casts(
    x_q: &Array,
    x_kv: &Array,
) -> Result<(Array, Array, AttentionCasts)> {
    let xq = bf16(x_q)?;
    if std::ptr::eq(x_q, x_kv) {
        // `Array::clone` copies the handle and shares the underlying array, so this performs no second
        // cast and allocates no second transient.
        let xkv = xq.clone();
        return Ok((xq, xkv, AttentionCasts::Shared));
    }
    let xkv = bf16(x_kv)?;
    Ok((xq, xkv, AttentionCasts::Separate))
}

/// How many bf16 casts [`split_attention_casts`] performed — the **outcome**, returned rather than
/// re-derivable, because that is the only way a test can observe MAJOR 1's regression.
///
/// Handle identity cannot serve: mlx-rs's `Array::clone` mints a fresh `mlx_array` around the same
/// underlying array, so a shared cast and a duplicate cast are indistinguishable by pointer. Values
/// cannot serve either — a duplicate cast of the same tensor is equal to the original. Returning the
/// decision is what makes "the un-pruned path casts once" an assertion about the code that runs rather
/// than a restatement of its condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionCasts {
    /// One cast, shared by the query and key/value sides — the un-pruned path.
    Shared,
    /// One cast per side — the pruned path, whose query stream is a distinct gathered tensor.
    Separate,
}

#[cfg(test)]
#[path = "transformer_nag_tests.rs"]
pub(crate) mod nag_tests;
