//! The SCAIL-2 DiT forward (`SCAIL2Model.forward`, upstream `wan/modules/model_scail2.py`).
//!
//! SCAIL-2 is a Wan2.1-14B **I2V** diffusion backbone with Bernini-family **packed-token**
//! conditioning. Each denoise step assembles one self-attention sequence from four token chunks —
//! `[additional_ref | ref | video | pose]` — embeds them through three Conv3d patch stems (latent /
//! pose / 28-channel color-coded mask, the mask & pose embeds *added* onto the latent embeds), applies
//! a per-chunk 3-axis RoPE (the [`crate::rope::ScailRope`] shifts; `replace_flag` toggles the
//! reference H-shift between animation and cross-identity replacement), runs the Wan blocks with
//! **I2V image cross-attention** (CLIP image tokens via `k_img`/`v_img` alongside the UMT5 text
//! tokens), and finally keeps only the video tokens (`unpatchify` at `offset = additional_ref + ref`).
//!
//! This module owns the DiT only. It reuses mlx-gen primitives — [`AdaptableLinear`],
//! [`mlx_gen_wan::rope::rope_apply`], [`mlx_gen_wan::patchify`], `mlx_rs::fast` norms/SDPA — and loads
//! the raw `SCAIL2Model` PyTorch parameter names directly from the converted snapshot
//! (`patch_embedding{,_pose,_mask}`, `blocks.{i}.{self_attn,cross_attn,ffn,...}`, `img_emb.proj.*`,
//! `time_*`, `text_embedding.*`, `head.*`). The Conv3d patch weights `[out, in, 1, 2, 2]` are read as
//! `[out, in·4]` Linears (the stride==kernel patch embed is exactly a patchify + linear; the patchify
//! feature order `(c, pt, ph, pw)` matches the Conv weight flatten order).
//!
//! Activations flow in **f32** through the norms / adaLN modulation / gated residuals (the upstream
//! `amp.autocast(float32)` islands); the matmul-heavy projections run in `compute_dtype` (f32 for the
//! parity gate, bf16 in production). RoPE is applied in f32.

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{AttentionBudget, AttentionOp, AttentionPlan, AttnMask, AttnPolicy};
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, MlxBlockStack,
    NoopBlockHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::nn::{gelu_exact, gelu_tanh, silu};
use mlx_gen::timestep::{
    sinusoidal_timestep_embedding_with_spec, SinusoidComputeDtype, SinusoidSpec,
};
use mlx_gen::weights::{to_f32, Weights};
use mlx_gen::{CancelFlag, Error, Result, WeightsSource};
use mlx_gen_wan::chunk::{map_seq_chunks, slice_axis0, DitMemoryConfig};
use mlx_gen_wan::config::WanQuant;
use mlx_gen_wan::patchify::{patchify, unpatchify};
use mlx_gen_wan::rope::rope_apply;
use mlx_rs::fast::{layer_norm, rms_norm};
use mlx_rs::ops::{add, concatenate_axis, split};
use mlx_rs::{Array, Dtype};

use crate::config::Scail2Config;
use crate::rope::ScailRope;
use mlx_gen::gen_core::nag::NagSpan;
use mlx_gen::gen_core::NagConfig;

/// `nn.LayerNorm` default eps (the `img_emb` MLPProj LayerNorms). The DiT's own `WanLayerNorm` uses
/// `cfg.eps` (1e-6) instead.
const IMG_LN_EPS: f32 = 1e-5;

// ---- small dtype/elementwise helpers (f32 islands) ----------------------------------------------
// `to_f32` (dtype upcast) and `silu` are the shared `mlx_gen::weights::to_f32` / `mlx_gen::nn::silu`.

/// Non-affine LayerNorm — `WanLayerNorm(elementwise_affine=False)`.
fn ln(x: &Array, eps: f32) -> Result<Array> {
    Ok(layer_norm(x, None, None, eps)?)
}

/// adaLN affine `m·(1+scale)+shift`, strong-f32 `1`: the shared eager
/// [`mlx_gen::nn::modulate_eager`] (SW-6140), the same three-op chain as this crate's private copy.
fn modulate(m: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    mlx_gen::nn::modulate(m, scale, shift, false)
}

/// Gated residual `x + y·gate`.
fn gated(x: &Array, y: &Array, gate: &Array) -> Result<Array> {
    mlx_gen::nn::gated(x, gate, y)
}

// ---- weight loaders -----------------------------------------------------------------------------

/// A biased `[out, in]` Linear (`nn.Linear`) → dense [`AdaptableLinear`].
fn load_lin(w: &Weights, prefix: &str) -> Result<AdaptableLinear> {
    mlx_gen::quant::lin(w, prefix, true, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

/// Like [`load_lin`] but **pre-quantized-snapshot aware** (sc-5445), mirroring the Wan DiT
/// `load_linear`. When the snapshot carries a `quantization` manifest (`quant` is `Some`) *and* this
/// Linear's packed `{prefix}.scales` is present on disk, build a quantized base **directly** from the
/// packed `weight` (u32) / `scales` / `biases` (+ the unpacked dense `bias`) — no dense bf16 weight is
/// ever materialized, which is what keeps the load-time memory floor low (the whole point of shipping
/// a pre-quantized snapshot vs. quantizing at load). Otherwise (dense snapshot, or a Linear the
/// `convert::quantize_scail2_transformer` predicate left dense) fall back to the dense path. `.scales`
/// presence is the per-Linear signal — only the predicate Linears are packed.
fn load_lin_q(w: &Weights, prefix: &str, quant: Option<WanQuant>) -> Result<AdaptableLinear> {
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
    load_lin(w, prefix)
}

/// A `nn.Conv3d(in, out, kernel=stride=patch)` patch embed → a `[out, in·∏patch]` dense Linear (the
/// stride==kernel non-overlapping conv is a patchify + linear; the patchify feature order
/// `(c, pt, ph, pw)` matches the Conv weight flatten `(in, kt, kh, kw)`).
fn load_conv(w: &Weights, prefix: &str) -> Result<AdaptableLinear> {
    let wgt = w.require(&format!("{prefix}.weight"))?;
    let s = wgt.shape(); // [out, in, kt, kh, kw]
    let out = s[0];
    let infeat = s[1] * s[2] * s[3] * s[4];
    let wgt2 = wgt.reshape(&[out, infeat])?;
    let bias = w.require(&format!("{prefix}.bias"))?.clone();
    Ok(AdaptableLinear::dense(wgt2, Some(bias)))
}

fn req(w: &Weights, name: &str) -> Result<Array> {
    Ok(w.require(name)?.clone())
}

/// A weight used inside an f32 island (modulation tables, affine-LN weights) — kept f32.
fn req_f32(w: &Weights, name: &str) -> Result<Array> {
    to_f32(w.require(name)?)
}

// ---- attention ----------------------------------------------------------------------------------

/// Push a linear's quantized packs (`wq`/`scales`/`biases` + optional `bias`) into `out` for the
/// eval-to-free pass (mirrors the Wan DiT `push_quant_arrays`); a dense linear contributes nothing.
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

/// Wan self-attention with qk-RMSNorm and 3-axis RoPE, over the full packed sequence.
struct SelfAttn {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    n: i32,
    d: i32,
    scale: f32,
    eps: f32,
    attn_budget: AttentionBudget,
}

impl SelfAttn {
    fn load(w: &Weights, prefix: &str, cfg: &Scail2Config) -> Result<Self> {
        let head_dim = cfg.wan.head_dim();
        let q = cfg.wan.quantization;
        Ok(Self {
            q: load_lin_q(w, &format!("{prefix}.q"), q)?,
            k: load_lin_q(w, &format!("{prefix}.k"), q)?,
            v: load_lin_q(w, &format!("{prefix}.v"), q)?,
            o: load_lin_q(w, &format!("{prefix}.o"), q)?,
            norm_q: req(w, &format!("{prefix}.norm_q.weight"))?,
            norm_k: req(w, &format!("{prefix}.norm_k.weight"))?,
            n: cfg.wan.num_heads as i32,
            d: head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.wan.eps as f32,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    /// Quantize the four projections (q/k/v/o) to Q4/Q8 in place (mirrors the Wan DiT). The
    /// qk-RMSNorm weights stay dense (small + precision-sensitive).
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.q.quantize(bits, group)?;
        self.k.quantize(bits, group)?;
        self.v.quantize(bits, group)?;
        self.o.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this attention's quantized packs for the eval-to-free pass.
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        push_quant_arrays(&self.q, out);
        push_quant_arrays(&self.k, out);
        push_quant_arrays(&self.v, out);
        push_quant_arrays(&self.o, out);
    }

    /// Resolve a LoRA target projection (`q`/`k`/`v`/`o`) to its [`AdaptableLinear`] (sc-5451).
    fn adaptable_mut(&mut self, proj: &str) -> Option<&mut AdaptableLinear> {
        match proj {
            "q" => Some(&mut self.q),
            "k" => Some(&mut self.k),
            "v" => Some(&mut self.v),
            "o" => Some(&mut self.o),
            _ => None,
        }
    }

    /// `x`: `[1, L, dim]` (f32, already adaLN-modulated). `cos`/`sin`: `[L, 1, half_d]` (f32).
    /// `q_chunk` (sc-5681) optionally runs the query path in row-blocks: K/V are projected/RoPE'd over
    /// the **full** sequence once (every query block attends to all of them, so the softmax is
    /// unchanged), and only the query projection + RoPE + SDPA are chunked — bit-identical.
    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cdt: Dtype,
        q_chunk: Option<usize>,
    ) -> Result<Array> {
        let (b, s) = (x.shape()[0], x.shape()[1]);
        let (n, d) = (self.n, self.d);
        let xw = x.as_dtype(cdt)?;
        // K and V over the full sequence (shared by every query block); RoPE in f32 → compute dtype.
        let k = rms_norm(&self.k.forward(&xw)?, &self.norm_k, self.eps)?;
        let k = rope_apply(&to_f32(&k)?.reshape(&[b, s, n, d])?, cos, sin)?
            .as_dtype(cdt)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v
            .forward(&xw)?
            .reshape(&[b, s, n, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        // Query path (optionally chunked over query rows; `None` ⇒ the whole sequence at once).
        let attn = map_seq_chunks(&xw, q_chunk, |xq, start| {
            let len = xq.shape()[1];
            let q = rms_norm(&self.q.forward(xq)?, &self.norm_q, self.eps)?;
            let cos_c = slice_axis0(cos, start, len)?;
            let sin_c = slice_axis0(sin, start, len)?;
            let q = rope_apply(&to_f32(&q)?.reshape(&[b, len, n, d])?, &cos_c, &sin_c)?
                .as_dtype(cdt)?
                .transpose_axes(&[0, 2, 1, 3])?;
            let out = AttentionOp::attend_bhsd(
                &q,
                &k,
                &v,
                self.scale,
                AttnMask::None,
                AttnPolicy::dense().with_plan(AttentionPlan::budgeted(self.attn_budget)),
            )?;
            Ok(out
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, len, n * d])?)
        })?;
        self.o.forward(&attn)
    }
}

/// Wan **I2V** cross-attention: text tokens through `k`/`v`, CLIP image tokens through
/// `k_img`/`v_img`; the two attention outputs are summed before the output projection.
struct CrossAttnI2V {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    k_img: AdaptableLinear,
    v_img: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    norm_k_img: Array,
    n: i32,
    d: i32,
    scale: f32,
    eps: f32,
    attn_budget: AttentionBudget,
}

impl CrossAttnI2V {
    fn load(w: &Weights, prefix: &str, cfg: &Scail2Config) -> Result<Self> {
        let head_dim = cfg.wan.head_dim();
        let q = cfg.wan.quantization;
        Ok(Self {
            q: load_lin_q(w, &format!("{prefix}.q"), q)?,
            k: load_lin_q(w, &format!("{prefix}.k"), q)?,
            v: load_lin_q(w, &format!("{prefix}.v"), q)?,
            o: load_lin_q(w, &format!("{prefix}.o"), q)?,
            k_img: load_lin_q(w, &format!("{prefix}.k_img"), q)?,
            v_img: load_lin_q(w, &format!("{prefix}.v_img"), q)?,
            norm_q: req(w, &format!("{prefix}.norm_q.weight"))?,
            norm_k: req(w, &format!("{prefix}.norm_k.weight"))?,
            norm_k_img: req(w, &format!("{prefix}.norm_k_img.weight"))?,
            n: cfg.wan.num_heads as i32,
            d: head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.wan.eps as f32,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    /// Quantize all six projections (text q/k/v/o + I2V image k_img/v_img) to Q4/Q8 in place. The
    /// three qk-RMSNorm weights stay dense.
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.q.quantize(bits, group)?;
        self.k.quantize(bits, group)?;
        self.v.quantize(bits, group)?;
        self.o.quantize(bits, group)?;
        self.k_img.quantize(bits, group)?;
        self.v_img.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this cross-attention's quantized packs for the eval-to-free pass.
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        push_quant_arrays(&self.q, out);
        push_quant_arrays(&self.k, out);
        push_quant_arrays(&self.v, out);
        push_quant_arrays(&self.o, out);
        push_quant_arrays(&self.k_img, out);
        push_quant_arrays(&self.v_img, out);
    }

    /// Resolve a LoRA target projection (the text `q`/`k`/`v`/`o` or the I2V image `k_img`/`v_img`)
    /// to its [`AdaptableLinear`] (sc-5451).
    fn adaptable_mut(&mut self, proj: &str) -> Option<&mut AdaptableLinear> {
        match proj {
            "q" => Some(&mut self.q),
            "k" => Some(&mut self.k),
            "v" => Some(&mut self.v),
            "o" => Some(&mut self.o),
            "k_img" => Some(&mut self.k_img),
            "v_img" => Some(&mut self.v_img),
            _ => None,
        }
    }

    /// `x`: `[1, L, dim]` (f32). `text_ctx`: `[1, L_text, dim]`. `img_ctx`: `[1, L_img, dim]`.
    /// `q_chunk` (sc-5681) optionally runs the query path in row-blocks — the text/image K/V are
    /// small and projected once; only the query projection + the two SDPAs are chunked
    /// (bit-identical; no RoPE on the cross-attention query). With `nag` the text term is guided by
    /// the shared NAG op over the positive then negative caption keys on the generated video rows
    /// of each query block (SW-7522); the image term stays unguided.
    fn forward(
        &self,
        x: &Array,
        text_ctx: &Array,
        img_ctx: &Array,
        nag: Option<&CrossNag<'_>>,
        cdt: Dtype,
        q_chunk: Option<usize>,
    ) -> Result<Array> {
        let (b, _s) = (x.shape()[0], x.shape()[1]);
        let (n, d) = (self.n, self.d);
        let heads = |t: &Array| -> Result<Array> {
            Ok(t.reshape(&[b, -1, n, d])?.transpose_axes(&[0, 2, 1, 3])?)
        };
        let tc = text_ctx.as_dtype(cdt)?;
        let ic = img_ctx.as_dtype(cdt)?;
        let k = heads(&rms_norm(&self.k.forward(&tc)?, &self.norm_k, self.eps)?)?;
        let v = heads(&self.v.forward(&tc)?)?;
        let k_img = heads(&rms_norm(
            &self.k_img.forward(&ic)?,
            &self.norm_k_img,
            self.eps,
        )?)?;
        let v_img = heads(&self.v_img.forward(&ic)?)?;
        // NAG: the packed `[positive; negative]` caption keys, projected once like the positive ones.
        let nag_kv = match nag {
            Some(nag) => {
                let nc = nag.negative.as_dtype(cdt)?;
                let k_neg = heads(&rms_norm(&self.k.forward(&nc)?, &self.norm_k, self.eps)?)?;
                let v_neg = heads(&self.v.forward(&nc)?)?;
                let layout = gen_core_family::wan_nag::cross_layout(
                    &nag.queries,
                    k.shape()[2] as usize,
                    k_neg.shape()[2] as usize,
                )?;
                Some((
                    nag,
                    concatenate_axis(&[&k, &k_neg], 2)?,
                    concatenate_axis(&[&v, &v_neg], 2)?,
                    layout,
                ))
            }
            None => None,
        };
        let attn = map_seq_chunks(&x.as_dtype(cdt)?, q_chunk, |xq, start| {
            let len = xq.shape()[1];
            let q = heads(&rms_norm(&self.q.forward(xq)?, &self.norm_q, self.eps)?)?;
            let flat = |o: Array| -> Result<Array> {
                Ok(o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, len, n * d])?)
            };
            let policy = AttnPolicy::dense().with_plan(AttentionPlan::budgeted(self.attn_budget));
            let x_txt = match &nag_kv {
                // Each query block is one window of the declared layout; the shared op gives a
                // block without a generated video row the positive result.
                Some((nag, k_nag, v_nag, layout)) => flat(mlx_gen::nag::attend(
                    mlx_gen::attention::AttnInputs::new(&q, k_nag, v_nag).with_nag(
                        mlx_gen::gen_core::nag::AttnNag {
                            layout: &layout.query_window(start as usize, len as usize)?,
                            config: nag.config,
                        },
                    ),
                    policy.with_scale(mlx_gen::gen_core::attention::AttnScale::Explicit(
                        self.scale,
                    )),
                )?)?,
                None => flat(AttentionOp::attend_bhsd(
                    &q,
                    &k,
                    &v,
                    self.scale,
                    AttnMask::None,
                    policy,
                )?)?,
            };
            let x_img = flat(AttentionOp::attend_bhsd(
                &q,
                &k_img,
                &v_img,
                self.scale,
                AttnMask::None,
                policy,
            )?)?;
            Ok(add(&x_txt, &x_img)?)
        })?;
        self.o.forward(&attn)
    }
}

/// The NAG operands of one SCAIL-2 forward (SW-7522): the embedded negative caption, the declared
/// query rows over the packed `[extra references | reference | video | pose]` tokens, and the
/// resolved controls.
struct CrossNag<'a> {
    negative: Array,
    queries: Vec<NagSpan>,
    config: &'a NagConfig,
}

/// NAG on one SCAIL-2 denoise forward (SW-7522). Only the generated video tokens are guided: the
/// reference-character, extra-character and driving-pose tokens and the `history_frames` clean
/// history frames of a continuation window keep the positive result.
#[derive(Clone, Copy)]
pub struct Scail2Nag<'a> {
    /// Raw UMT5 embeddings of the NAG negative prompt `[L_text, 4096]`.
    pub negative_context: &'a Array,
    /// The resolved controls.
    pub config: &'a NagConfig,
    /// Leading clean-history latent frames of this window.
    pub history_frames: usize,
}

/// One Wan attention block: adaLN-6vec modulation → self-attn (gated residual) → affine-LN +
/// I2V cross-attn → adaLN FFN (gated residual).
struct Block {
    modulation: Array, // [1, 6, dim] f32
    self_attn: SelfAttn,
    cross: CrossAttnI2V,
    norm3_w: Array,
    norm3_b: Array,
    ffn0: AdaptableLinear,
    ffn2: AdaptableLinear,
    eps: f32,
}

impl Block {
    fn load(w: &Weights, i: usize, cfg: &Scail2Config) -> Result<Self> {
        let p = format!("blocks.{i}");
        Ok(Self {
            modulation: req_f32(w, &format!("{p}.modulation"))?,
            self_attn: SelfAttn::load(w, &format!("{p}.self_attn"), cfg)?,
            cross: CrossAttnI2V::load(w, &format!("{p}.cross_attn"), cfg)?,
            norm3_w: req_f32(w, &format!("{p}.norm3.weight"))?,
            norm3_b: req_f32(w, &format!("{p}.norm3.bias"))?,
            ffn0: load_lin_q(w, &format!("{p}.ffn.0"), cfg.wan.quantization)?,
            ffn2: load_lin_q(w, &format!("{p}.ffn.2"), cfg.wan.quantization)?,
            eps: cfg.wan.eps as f32,
        })
    }

    /// Quantize this block's self/cross-attention projections + FFN (`ffn.0`/`ffn.2`) to Q4/Q8 in
    /// place. The modulation table and the affine `norm3` LayerNorm stay dense.
    fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        self.self_attn.quantize(bits, group)?;
        self.cross.quantize(bits, group)?;
        self.ffn0.quantize(bits, group)?;
        self.ffn2.quantize(bits, group)?;
        Ok(())
    }

    /// Collect this block's quantized packs for the eval-to-free pass.
    fn push_quant_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.self_attn.push_quant_arrays(out);
        self.cross.push_quant_arrays(out);
        push_quant_arrays(&self.ffn0, out);
        push_quant_arrays(&self.ffn2, out);
    }

    /// Resolve a LoRA target under this block (`self_attn.*` / `cross_attn.*` / `ffn.0` / `ffn.2`,
    /// the path tail after `blocks.{i}.`) to its [`AdaptableLinear`] (sc-5451).
    fn adaptable_mut(&mut self, sub: &[&str]) -> Option<&mut AdaptableLinear> {
        match sub {
            ["self_attn", proj] => self.self_attn.adaptable_mut(proj),
            ["cross_attn", proj] => self.cross.adaptable_mut(proj),
            ["ffn", "0"] => Some(&mut self.ffn0),
            ["ffn", "2"] => Some(&mut self.ffn2),
            _ => None,
        }
    }

    /// `x`: `[1, L, dim]` (f32). `e0`: `[1, 6, dim]` (f32, time modulation). `mem` (sc-5681) bounds the
    /// per-block activation peak — chunk the FFN's `[L, ffn_dim]` intermediate (the largest transient)
    /// and the attention query path over sequence row-blocks; all bit-identical to the un-chunked path.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Array,
        e0: &Array,
        text_ctx: &Array,
        img_ctx: &Array,
        nag: Option<&CrossNag<'_>>,
        cos: &Array,
        sin: &Array,
        cdt: Dtype,
        mem: &DitMemoryConfig,
    ) -> Result<Array> {
        let m = add(&self.modulation, e0)?; // [1, 6, dim]
        let p = split(&m, 6, 1)?; // 6 × [1, 1, dim]
                                  // self-attention
        let x_mod = modulate(&ln(x, self.eps)?, &p[1], &p[0])?;
        let y = self
            .self_attn
            .forward(&x_mod, cos, sin, cdt, mem.attn_query_chunk)?;
        let x = gated(x, &to_f32(&y)?, &p[2])?;
        // cross-attention (affine LN, no modulation)
        let x_cross = layer_norm(&x, Some(&self.norm3_w), Some(&self.norm3_b), self.eps)?;
        let cx = self
            .cross
            .forward(&x_cross, text_ctx, img_ctx, nag, cdt, mem.attn_query_chunk)?;
        let x = add(&x, &to_f32(&cx)?)?;
        // feed-forward (the `[L, ffn_dim]` intermediate is the single biggest transient → chunk it).
        let x_mod = modulate(&ln(&x, self.eps)?, &p[4], &p[3])?.as_dtype(cdt)?;
        let y = map_seq_chunks(&x_mod, mem.ffn_chunk_rows(), |c, _start| {
            let h = mlx_gen::nn::gelu_tanh_compiled(&self.ffn0.forward(c)?)?;
            self.ffn2.forward(&h)
        })?;
        gated(&x, &to_f32(&y)?, &p[5])
    }
}

/// Host-backed block stream for deferred SCAIL-2 DiT execution (`SW-7440`, `MlxBlockStack`).
pub struct Scail2BlockStream {
    source: WeightsSource,
    cfg: Scail2Config,
    quant: Option<(i32, Option<i32>)>,
    attn_budget: AttentionBudget,
}

impl Scail2BlockStream {
    pub fn new(source: WeightsSource, cfg: Scail2Config) -> Self {
        Self {
            source,
            cfg,
            quant: None,
            attn_budget: AttentionBudget::UNBOUNDED,
        }
    }

    pub fn with_quant(mut self, bits: i32, group: Option<i32>) -> Self {
        self.quant = Some((bits, group));
        self
    }

    fn open_weights(&self) -> Result<Weights> {
        match &self.source {
            WeightsSource::File(p) => Weights::from_file(p),
            WeightsSource::Dir(d) => Weights::from_dir(d),
        }
    }

    fn load_block(&self, w: &mut Weights, idx: usize) -> Result<Block> {
        let mut block = Block::load(w, idx, &self.cfg)?;
        block.self_attn.attn_budget = self.attn_budget;
        block.cross.attn_budget = self.attn_budget;
        w.materialize_accessed()?;
        w.remove_accessed();
        if let Some((bits, group)) = self.quant {
            block.quantize(bits, group)?;
            let mut arrays = Vec::new();
            block.push_quant_arrays(&mut arrays);
            if !arrays.is_empty() {
                MlxExecPolicy::new().materialize_all(arrays)?;
            }
        }
        Ok(block)
    }
}

/// The loaded SCAIL-2 DiT.
pub struct Scail2Dit {
    patch_embedding: AdaptableLinear,
    patch_embedding_pose: AdaptableLinear,
    patch_embedding_mask: AdaptableLinear,
    text_embedding_0: AdaptableLinear,
    text_embedding_2: AdaptableLinear,
    time_embedding_0: AdaptableLinear,
    time_embedding_2: AdaptableLinear,
    time_projection: AdaptableLinear,
    img_ln0_w: Array,
    img_ln0_b: Array,
    img_emb_1: AdaptableLinear,
    img_emb_3: AdaptableLinear,
    img_ln4_w: Array,
    img_ln4_b: Array,
    blocks: Vec<Block>,
    blocks_deferred: bool,
    attached_stream: Option<(Scail2BlockStream, usize, CancelFlag)>,
    attn_budget: AttentionBudget,
    head_modulation: Array, // [1, 2, dim] f32
    head: AdaptableLinear,
    rope: ScailRope,
    cfg: Scail2Config,
    compute_dtype: Dtype,
    mem: DitMemoryConfig,
}

/// All conditioning tensors for one denoise-step forward. Spatial dims are latent (`vae_stride`-down)
/// dims; channel counts are `vae_z_dim` (16) for latents and `mask_dim` (28) for masks.
pub struct Scail2Inputs<'a> {
    /// Noisy video latent `[16, T, H, W]`.
    pub x: &'a Array,
    /// Reference-character latent `[16, 1, H, W]`.
    pub ref_latent: &'a Array,
    /// Reference mask latent `[28, 1+T, H, W]`.
    pub ref_masks: &'a Array,
    /// Driving-pose latent `[16, T, H/2, W/2]` (half spatial res).
    pub pose_latent: &'a Array,
    /// Driving-mask latent `[28, T, H/2, W/2]`.
    pub driving_masks: &'a Array,
    /// Clean-history mask `[4, T, H, W]` (segment > 0); `None` appends the i2v zero-mask.
    pub history_mask: Option<&'a Array>,
    /// Extra-character latents `[16, n, H, W]` (multi-reference); `None` for single reference.
    pub additional_ref_latent: Option<&'a Array>,
    /// Extra-character mask latents `[28, n, H, W]`; required iff `additional_ref_latent` is set.
    pub additional_ref_masks: Option<&'a Array>,
    /// CLIP image features `[1, 257, 1280]` from the open-CLIP XLM-RoBERTa ViT-H/14 visual tower.
    pub clip_fea: &'a Array,
    /// UMT5 text embeddings `[L_text, 4096]`.
    pub context: &'a Array,
    /// Diffusion timestep.
    pub t: f32,
    /// `true` = cross-identity replacement (ref H-shift 120), `false` = animation (H-shift 0).
    pub replace_flag: bool,
    /// NAG on the text cross-attention (SW-7522); `None` is the ordinary forward.
    pub nag: Option<Scail2Nag<'a>>,
}

impl Scail2Dit {
    /// Load the DiT from a `Weights` view of the converted `dit.safetensors` (raw `SCAIL2Model`
    /// parameter names). `compute_dtype` defaults to f32; call [`Scail2Dit::set_compute_dtype`] for
    /// bf16 production inference.
    pub fn from_weights(w: &Weights, cfg: &Scail2Config) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.wan.num_layers);
        for i in 0..cfg.wan.num_layers {
            blocks.push(Block::load(w, i, cfg)?);
        }
        let dit = Self {
            patch_embedding: load_conv(w, "patch_embedding")?,
            patch_embedding_pose: load_conv(w, "patch_embedding_pose")?,
            patch_embedding_mask: load_conv(w, "patch_embedding_mask")?,
            text_embedding_0: load_lin(w, "text_embedding.0")?,
            text_embedding_2: load_lin(w, "text_embedding.2")?,
            time_embedding_0: load_lin(w, "time_embedding.0")?,
            time_embedding_2: load_lin(w, "time_embedding.2")?,
            time_projection: load_lin(w, "time_projection.1")?,
            img_ln0_w: req_f32(w, "img_emb.proj.0.weight")?,
            img_ln0_b: req_f32(w, "img_emb.proj.0.bias")?,
            img_emb_1: load_lin(w, "img_emb.proj.1")?,
            img_emb_3: load_lin(w, "img_emb.proj.3")?,
            img_ln4_w: req_f32(w, "img_emb.proj.4.weight")?,
            img_ln4_b: req_f32(w, "img_emb.proj.4.bias")?,
            blocks,
            blocks_deferred: false,
            attached_stream: None,
            attn_budget: AttentionBudget::UNBOUNDED,
            head_modulation: req_f32(w, "head.modulation")?,
            head: load_lin(w, "head.head")?,
            rope: ScailRope::new(cfg.wan.head_dim()),
            cfg: cfg.clone(),
            compute_dtype: Dtype::Float32,
            mem: DitMemoryConfig::OFF,
        };
        // Materialize at load, before any `quantize` (sc-24245; see
        // `mlx_gen_qwen_image::loader::load_transformer_with`).
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Build the SCAIL-2 DiT with **deferred block materialization** (`SW-7440`,
    /// BoundedTransformerResidency): embeds and output head stay resident while `blocks.*` stream
    /// through an attached [`Scail2BlockStream`] via [`MlxBlockStack::run_streamed`].
    pub fn from_weights_deferred(w: &Weights, cfg: &Scail2Config) -> Result<Self> {
        let dit = Self {
            patch_embedding: load_conv(w, "patch_embedding")?,
            patch_embedding_pose: load_conv(w, "patch_embedding_pose")?,
            patch_embedding_mask: load_conv(w, "patch_embedding_mask")?,
            text_embedding_0: load_lin(w, "text_embedding.0")?,
            text_embedding_2: load_lin(w, "text_embedding.2")?,
            time_embedding_0: load_lin(w, "time_embedding.0")?,
            time_embedding_2: load_lin(w, "time_embedding.2")?,
            time_projection: load_lin(w, "time_projection.1")?,
            img_ln0_w: req_f32(w, "img_emb.proj.0.weight")?,
            img_ln0_b: req_f32(w, "img_emb.proj.0.bias")?,
            img_emb_1: load_lin(w, "img_emb.proj.1")?,
            img_emb_3: load_lin(w, "img_emb.proj.3")?,
            img_ln4_w: req_f32(w, "img_emb.proj.4.weight")?,
            img_ln4_b: req_f32(w, "img_emb.proj.4.bias")?,
            blocks: Vec::new(),
            blocks_deferred: true,
            attached_stream: None,
            attn_budget: AttentionBudget::UNBOUNDED,
            head_modulation: req_f32(w, "head.modulation")?,
            head: load_lin(w, "head.head")?,
            rope: ScailRope::new(cfg.wan.head_dim()),
            cfg: cfg.clone(),
            compute_dtype: Dtype::Float32,
            mem: DitMemoryConfig::OFF,
        };
        w.materialize_accessed()?;
        Ok(dit)
    }

    /// Attach a [`Scail2BlockStream`] and window size for deferred block execution (`SW-7440`).
    pub fn attach_block_stream(
        &mut self,
        mut stream: Scail2BlockStream,
        window: usize,
        cancel: CancelFlag,
    ) -> Result<()> {
        if window == 0 {
            return Err(Error::Msg(
                "scail2: transformer block-stream window must be >= 1".into(),
            ));
        }
        stream.attn_budget = self.attn_budget;
        self.attached_stream = Some((stream, window, cancel));
        Ok(())
    }

    /// Set the explicit attention chunking budget (`SW-7440`, BoundedAttention).
    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
        for block in &mut self.blocks {
            block.self_attn.attn_budget = budget;
            block.cross.attn_budget = budget;
        }
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.attn_budget = budget;
        }
    }

    /// Declarative [`BlockStackLayout`] for this SCAIL-2 DiT (`SW-7440`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "scail2_dit",
            BlockGroupLayout::new(
                "blocks",
                "blocks.",
                BlockGroupKind::CrossAttention,
                self.cfg.wan.num_layers,
            )
            .with_streamable(true),
        )
    }

    /// Set the matmul compute dtype (f32 for parity, bf16 for production).
    pub fn set_compute_dtype(&mut self, dt: Dtype) {
        self.compute_dtype = dt;
    }

    /// Set the activation-memory config (sc-5681): FFN/attention sequence-chunking + per-block
    /// eval-to-free that bound the per-step activation peak so the high-resolution buckets run
    /// without OOM. Every lever is bit-identical to the default ([`DitMemoryConfig::OFF`]) output —
    /// the parity gates load with `OFF`; the production `generate()` path opts in. `tests/`
    /// `dit_chunk_equiv` asserts the equivalence.
    pub fn set_memory_config(&mut self, mem: DitMemoryConfig) {
        self.mem = mem;
    }

    /// Quantize the transformer-only attention + FFN Linears to Q4/Q8 **in place** (sc-5445),
    /// mirroring the Wan DiT's `_quantize_predicate` surface: every block's self/cross-attention
    /// `q/k/v/o` (+ the I2V `k_img`/`v_img`) and `ffn.0`/`ffn.2`. The patch/text/time/image
    /// embeddings, `time_projection`, modulation tables, qk/`norm3`/LayerNorm norms, and the output
    /// head stay dense (small + precision-sensitive — the reference skips them). `group` is the
    /// quantization group size (`None` ⇒ the mflux/reference default of 64). Compute then runs
    /// `quantized_matmul` (fp32-accumulate) on the bf16 activations the blocks already feed.
    pub fn quantize(&mut self, bits: i32, group: Option<i32>) -> Result<()> {
        if let Some((stream, _, _)) = &mut self.attached_stream {
            stream.quant = Some((bits, group));
        }
        for block in &mut self.blocks {
            block.quantize(bits, group)?;
        }
        // Force-materialize the quantized packs now so the per-weight bf16 dequant transient frees
        // here instead of lazily at the first forward (matches the Wan DiT; the win is the load-time
        // peak — the packed Q4/Q8 arrays are what stays resident, the bf16 source is released).
        let mut arrays: Vec<&Array> = Vec::new();
        for block in &self.blocks {
            block.push_quant_arrays(&mut arrays);
        }
        if !arrays.is_empty() {
            MlxExecPolicy::new().materialize_all(arrays)?;
        }
        Ok(())
    }

    /// Number of transformer blocks (40 for the 14B).
    pub fn num_blocks(&self) -> usize {
        self.cfg.wan.num_layers
    }

    /// Sinusoidal timestep embedding → `(e, e0)`: `e` `[1, dim]` (head modulation), `e0` `[1, 6, dim]`
    /// (block modulation). Built in f64 then cast to f32, matching upstream `sinusoidal_embedding_1d`.
    fn time_embed(&self, t: f32) -> Result<(Array, Array)> {
        let freq_dim = self.cfg.wan.freq_dim;
        let spec =
            SinusoidSpec::diffusers_cos_first().with_compute_dtype(SinusoidComputeDtype::F64);
        let sin_emb = sinusoidal_timestep_embedding_with_spec(&[t], freq_dim, &spec)?;
        let e = self
            .time_embedding_2
            .forward(&silu(&self.time_embedding_0.forward(&sin_emb)?)?)?;
        let dim = self.cfg.wan.dim as i32;
        let e0 = self
            .time_projection
            .forward(&silu(&e)?)?
            .reshape(&[1, 6, dim])?;
        Ok((e, e0))
    }

    /// UMT5 text embeddings `[L, 4096]` → `[1, text_len, dim]` (zero-padded to `text_len`).
    fn embed_text(&self, context: &Array) -> Result<Array> {
        let cdt = self.compute_dtype;
        let text_len = self.cfg.wan.text_len as i32;
        let l = context.shape()[0];
        let td = context.shape()[1];
        let ctx = if l < text_len {
            let pad = Array::zeros::<f32>(&[text_len - l, td])?.as_dtype(context.dtype())?;
            concatenate_axis(&[context, &pad], 0)?
        } else {
            context.clone()
        };
        let ctx = ctx.reshape(&[1, text_len, td])?;
        let h = gelu_tanh(&self.text_embedding_0.forward(&ctx.as_dtype(cdt)?)?)?;
        self.text_embedding_2.forward(&h)
    }

    /// CLIP features `[1, 257, 1280]` → image context `[1, 257, dim]` via the MLPProj
    /// (LayerNorm → Linear → exact-GELU → Linear → LayerNorm).
    fn embed_img(&self, clip_fea: &Array) -> Result<Array> {
        let cdt = self.compute_dtype;
        let h = layer_norm(
            &to_f32(clip_fea)?,
            Some(&self.img_ln0_w),
            Some(&self.img_ln0_b),
            IMG_LN_EPS,
        )?;
        let h = gelu_exact(&self.img_emb_1.forward(&h.as_dtype(cdt)?)?)?;
        let h = self.img_emb_3.forward(&h)?;
        let h = layer_norm(
            &to_f32(&h)?,
            Some(&self.img_ln4_w),
            Some(&self.img_ln4_b),
            IMG_LN_EPS,
        )?;
        h.as_dtype(cdt).map_err(Into::into)
    }

    /// Modulated output head: `[1, L, dim]` → `[1, L, out_dim·∏patch]`.
    fn apply_head(&self, x: &Array, e: &Array) -> Result<Array> {
        let dim = self.cfg.wan.dim as i32;
        let m = add(&self.head_modulation, &e.reshape(&[1, 1, dim])?)?; // [1, 2, dim]
        let p = split(&m, 2, 1)?;
        let x_mod = modulate(&ln(x, self.cfg.wan.eps as f32)?, &p[1], &p[0])?;
        self.head.forward(&x_mod)
    }

    /// One denoise-step velocity prediction → `[16, T, H, W]` (the upstream `forward` minus the list
    /// batching, single sample).
    pub fn forward(&self, inp: &Scail2Inputs) -> Result<Array> {
        let cdt = self.compute_dtype;
        let cfg = &self.cfg;
        let ps = cfg.wan.patch_size;
        let i2v = cfg.i2v_mask_dim as i32;
        let dim = cfg.wan.dim as i32;

        let tt = inp.x.shape()[1];
        let hh = inp.x.shape()[2];
        let ww = inp.x.shape()[3];

        // --- append the i2v binary-mask channels (in_dim 20 = 16 + 4) ---
        let x20 = match inp.history_mask {
            Some(hm) => concatenate_axis(&[inp.x, hm], 0)?,
            None => concatenate_axis(&[inp.x, &Array::zeros::<f32>(&[i2v, tt, hh, ww])?], 0)?,
        };
        let ref20 = concatenate_axis(
            &[inp.ref_latent, &Array::ones::<f32>(&[i2v, 1, hh, ww])?],
            0,
        )?;
        let pose_t = inp.pose_latent.shape()[1];
        let pose_h = inp.pose_latent.shape()[2];
        let pose_w = inp.pose_latent.shape()[3];
        let pose20 = concatenate_axis(
            &[
                inp.pose_latent,
                &Array::ones::<f32>(&[i2v, pose_t, pose_h, pose_w])?,
            ],
            0,
        )?;

        // --- patch grids / chunk lengths (patch (1,2,2)) ---
        let rope_t = (tt / ps.0 as i32) as usize;
        let rope_h = (hh / ps.1 as i32) as usize;
        let rope_w = (ww / ps.2 as i32) as usize;
        let ref_length = rope_h * rope_w;
        let seq_length = rope_t * rope_h * rope_w;
        let h_shift = if inp.replace_flag {
            cfg.replace_h_shift
        } else {
            0
        };
        let base_video_shift = 1usize;

        // --- patch-embed stems (ref+video share patch_embedding; mask/pose added) ---
        let refvid = concatenate_axis(&[&ref20, &x20], 1)?; // [20, 1+T, H, W]
        let (rv_tok, _) = patchify(&refvid, ps)?;
        let (rm_tok, _) = patchify(inp.ref_masks, ps)?;
        let refvid_emb = add(
            &self.patch_embedding.forward(&rv_tok.as_dtype(cdt)?)?,
            &self.patch_embedding_mask.forward(&rm_tok.as_dtype(cdt)?)?,
        )?;
        let (pose_tok, _) = patchify(&pose20, ps)?;
        let (dm_tok, _) = patchify(inp.driving_masks, ps)?;
        let pose_emb = add(
            &self
                .patch_embedding_pose
                .forward(&pose_tok.as_dtype(cdt)?)?,
            &self.patch_embedding_mask.forward(&dm_tok.as_dtype(cdt)?)?,
        )?;

        // --- assemble packed tokens + per-chunk RoPE: [additional_ref | ref | video | pose] ---
        let mut tok_list: Vec<Array> = Vec::new();
        let mut cos_list: Vec<Array> = Vec::new();
        let mut sin_list: Vec<Array> = Vec::new();
        let mut addref_count = 0usize;

        if let Some(ar) = inp.additional_ref_latent {
            let arm = inp.additional_ref_masks.ok_or_else(|| {
                Error::Msg(
                    "scail2: additional_ref_masks required with additional_ref_latent".into(),
                )
            })?;
            let ar_n = ar.shape()[1];
            let ar20 = concatenate_axis(&[ar, &Array::ones::<f32>(&[i2v, ar_n, hh, ww])?], 0)?;
            let (ar_tok, _) = patchify(&ar20, ps)?;
            let (arm_tok, _) = patchify(arm, ps)?;
            let ar_emb = add(
                &self.patch_embedding.forward(&ar_tok.as_dtype(cdt)?)?,
                &self.patch_embedding_mask.forward(&arm_tok.as_dtype(cdt)?)?,
            )?;
            addref_count = ar_n as usize;
            let (c, s) = self
                .rope
                .chunk((addref_count, rope_h, rope_w), (0, h_shift, 0), false)?;
            tok_list.push(ar_emb);
            cos_list.push(c);
            sin_list.push(s);
        }

        // ref+video tokens (one block); RoPE splits ref (1 frame) and video (rope_t frames).
        tok_list.push(refvid_emb);
        let (rc, rs) = self
            .rope
            .chunk((1, rope_h, rope_w), (addref_count, h_shift, 0), false)?;
        let (vc, vs) = self.rope.chunk(
            (rope_t, rope_h, rope_w),
            (base_video_shift + addref_count, 0, 0),
            false,
        )?;
        cos_list.push(rc);
        cos_list.push(vc);
        sin_list.push(rs);
        sin_list.push(vs);

        // pose tokens (W-shifted, freq avg-pool downsampled).
        tok_list.push(pose_emb);
        let (pc, psn) = self.rope.chunk(
            (rope_t, rope_h, rope_w),
            (base_video_shift + addref_count, 0, cfg.pose_w_shift),
            true,
        )?;
        cos_list.push(pc);
        sin_list.push(psn);

        let tok_refs: Vec<&Array> = tok_list.iter().collect();
        let cos_refs: Vec<&Array> = cos_list.iter().collect();
        let sin_refs: Vec<&Array> = sin_list.iter().collect();
        let tokens = concatenate_axis(&tok_refs, 0)?; // [L_total, dim]
        let l_total = tokens.shape()[0];
        let tokens = tokens.reshape(&[1, l_total, dim])?;
        let cos = concatenate_axis(&cos_refs, 0)?; // [L_total, 1, half_d]
        let sin = concatenate_axis(&sin_refs, 0)?;

        // --- time / text / image conditioning ---
        let (e, e0) = self.time_embed(inp.t)?;
        let text_ctx = self.embed_text(inp.context)?;
        let img_ctx = self.embed_img(inp.clip_fea)?;
        let nag = match inp.nag {
            Some(nag) => {
                let reference_rows = addref_count * ref_length + ref_length;
                Some(CrossNag {
                    negative: self.embed_text(nag.negative_context)?,
                    queries: gen_core_family::wan_nag::scail2_query_spans(
                        reference_rows,
                        rope_t,
                        rope_h * rope_w,
                        nag.history_frames.min(rope_t),
                        l_total as usize - reference_rows - seq_length,
                    ),
                    config: nag.config,
                })
            }
            None => None,
        };

        // --- transformer blocks (f32 activations) ---
        // sc-5681: on the configured evaluation cadence, force-evaluate a block's output before the
        // next so the peak is ~that many blocks' activations rather than the whole 40-block lazy
        // graph (the dominant memory lever; bit-identical — `eval` only schedules materialization).
        // sc-18317 generalized the cadence from the retired `eval_per_block` bool; the decision lives
        // in `DitMemoryConfig::evaluates_after_block` so it cannot drift per call site.
        let x = if self.blocks_deferred {
            let (stream, window, cancel) = self.attached_stream.as_ref().ok_or_else(|| {
                Error::Msg(
                    "scail2: deferred transformer requires an attached Scail2BlockStream".into(),
                )
            })?;
            let stack = MlxBlockStack::new(self.block_stack_layout())?;
            let (out, _) = stack.run_streamed(
                0,
                &BlockStackConfig::windowed(*window),
                cancel,
                to_f32(&tokens)?,
                &mut NoopBlockHooks,
                || stream.open_weights(),
                |w, idx| stream.load_block(w, idx),
                |state| MlxExecPolicy::new().materialize(state),
                |block, state, _kv, ctx| {
                    let next = block.forward(
                        &state,
                        &e0,
                        &text_ctx,
                        &img_ctx,
                        nag.as_ref(),
                        &cos,
                        &sin,
                        cdt,
                        &self.mem,
                    )?;
                    if self.mem.evaluates_after_block(ctx.local_index) {
                        MlxExecPolicy::new().materialize(&next)?;
                    }
                    Ok(next)
                },
            )?;
            out
        } else {
            let mut x = to_f32(&tokens)?;
            for (index, block) in self.blocks.iter().enumerate() {
                x = block.forward(
                    &x,
                    &e0,
                    &text_ctx,
                    &img_ctx,
                    nag.as_ref(),
                    &cos,
                    &sin,
                    cdt,
                    &self.mem,
                )?;
                if self.mem.evaluates_after_block(index) {
                    MlxExecPolicy::new().materialize(&x)?;
                }
            }
            x
        };
        let xh = self.apply_head(&x, &e)?; // [1, L_total, out_dim·∏patch]

        // --- keep only the video tokens, unpatchify back to [16, T, H, W] ---
        let addref_length = addref_count * ref_length;
        let offset = (addref_length + ref_length) as i32;
        let l_video = seq_length as i32;
        let idx = Array::from_slice(
            &(offset..offset + l_video).collect::<Vec<i32>>(),
            &[l_video],
        );
        let op = xh.shape()[2];
        let vid_tok = xh.take_axis(&idx, 1)?.reshape(&[l_video, op])?;
        unpatchify(&vid_tok, (rope_t, rope_h, rope_w), cfg.wan.out_dim, ps)
    }
}

/// Every LoRA-adaptable target in the SCAIL-2 DiT as a dotted `SCAIL2Model` parameter path (the
/// naming a diffusers/PEFT/kohya LoRA file carries, once its namespace prefix is stripped), for a
/// model with `num_layers` blocks. SCAIL-2 *is* Wan2.1-14B I2V, so its raw module names are exactly
/// the targets a Wan-I2V LoRA (the lightx2v step-distill lightning LoRA) or SCAIL-2's own Bias-Aware
/// DPO LoRA names. This is the single source of truth for [`AdaptableHost::adaptable_paths`] (the
/// kohya `flattened → dotted` table) and is kept in lock-step with [`Scail2Dit::adaptable_mut`] by
/// tests (`adaptable_paths_unique_and_kohya_collision_free` here + a real-weight resolution guard).
pub(crate) fn scail2_adaptable_paths(num_layers: usize) -> Vec<String> {
    // Globals (the whole-model Linears outside the transformer blocks). `patch_embedding` and the two
    // SCAIL-2-specific stems (`_pose`/`_mask`) are SCAIL-2-shaped — only SCAIL-2's own DPO LoRA can
    // name them; an external Wan-I2V LoRA never does, so it never trips the strict installer here.
    let mut paths: Vec<String> = [
        "patch_embedding",
        "patch_embedding_pose",
        "patch_embedding_mask",
        "text_embedding.0",
        "text_embedding.2",
        "time_embedding.0",
        "time_embedding.2",
        "time_projection.1",
        "img_emb.proj.1",
        "img_emb.proj.3",
        "head.head",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    for i in 0..num_layers {
        for leaf in [
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.o",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.o",
            "cross_attn.k_img",
            "cross_attn.v_img",
            "ffn.0",
            "ffn.2",
        ] {
            paths.push(format!("blocks.{i}.{leaf}"));
        }
    }
    paths
}

/// Install inference LoRA(s) onto the SCAIL-2 DiT as forward-time residuals (sc-5451). SCAIL-2 is
/// Wan2.1-14B I2V, so the family-agnostic [`mlx_gen::adapters::loader`] path resolves a diffusers /
/// PEFT / kohya / LoKr / LoHa file directly against the raw module names — the same residual install
/// the Z-Image / Qwen-Image providers use. Because adapters apply *over* the (possibly Q4/Q8) base
/// rather than merging into it, they stack cleanly on the pre-quantized packed weights (sc-5445).
impl AdaptableHost for Scail2Dit {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["patch_embedding"] => Some(&mut self.patch_embedding),
            ["patch_embedding_pose"] => Some(&mut self.patch_embedding_pose),
            ["patch_embedding_mask"] => Some(&mut self.patch_embedding_mask),
            ["text_embedding", "0"] => Some(&mut self.text_embedding_0),
            ["text_embedding", "2"] => Some(&mut self.text_embedding_2),
            ["time_embedding", "0"] => Some(&mut self.time_embedding_0),
            ["time_embedding", "2"] => Some(&mut self.time_embedding_2),
            ["time_projection", "1"] => Some(&mut self.time_projection),
            ["img_emb", "proj", "1"] => Some(&mut self.img_emb_1),
            ["img_emb", "proj", "3"] => Some(&mut self.img_emb_3),
            ["head", "head"] => Some(&mut self.head),
            ["blocks", idx, rest @ ..] => {
                let i: usize = idx.parse().ok()?;
                self.blocks.get_mut(i)?.adaptable_mut(rest)
            }
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        scail2_adaptable_paths(self.blocks.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// After the loader strips the `diffusion_model.`/`transformer.` namespace, a Wan2.1-14B-I2V
    /// step-distill (lightx2v lightning) LoRA and SCAIL-2's own Bias-Aware DPO LoRA name exactly these
    /// dotted targets — every one must be an adaptable SCAIL-2 path or the strict installer would
    /// reject the file. Mirrors the wan `lightning_lora_keys_normalize_to_wan_dit_targets` guard.
    #[test]
    fn lightx2v_and_dpo_target_keys_are_adaptable() {
        let paths: BTreeSet<String> = scail2_adaptable_paths(40).into_iter().collect();
        let must = [
            "blocks.0.self_attn.q",
            "blocks.0.self_attn.k",
            "blocks.0.self_attn.v",
            "blocks.0.self_attn.o",
            "blocks.0.cross_attn.q",
            "blocks.0.cross_attn.k",
            "blocks.0.cross_attn.v",
            "blocks.0.cross_attn.o",
            "blocks.0.cross_attn.k_img",
            "blocks.0.cross_attn.v_img",
            "blocks.0.ffn.0",
            "blocks.0.ffn.2",
            "blocks.39.self_attn.q",
            "blocks.39.ffn.2",
            "head.head",
        ];
        for k in must {
            assert!(
                paths.contains(k),
                "`{k}` is not an adaptable SCAIL-2 LoRA target"
            );
        }
    }

    /// The path set must be duplicate-free AND stay collision-free under the kohya `.`→`_` flattening
    /// (the [`AdaptableHost::adaptable_paths`] contract — the `flattened → dotted` table would
    /// otherwise lose a target). 11 globals + 12 Linears × `num_layers` blocks.
    #[test]
    fn adaptable_paths_unique_and_kohya_collision_free() {
        let paths = scail2_adaptable_paths(40);
        let n = paths.len();
        assert_eq!(n, 11 + 40 * 12);
        let uniq: BTreeSet<&String> = paths.iter().collect();
        assert_eq!(uniq.len(), n, "duplicate adaptable path");
        let flat: BTreeSet<String> = paths.iter().map(|p| p.replace('.', "_")).collect();
        assert_eq!(flat.len(), n, "kohya-flattened path collision");
    }

    /// The tiny synthetic SCAIL-2 DiT config (64-wide, two blocks, 20-channel I2V input).
    fn tiny_cfg() -> Scail2Config {
        let mut cfg = Scail2Config::scail2_14b();
        cfg.wan.dim = 64;
        cfg.wan.num_heads = 2;
        cfg.wan.num_layers = 2;
        cfg.wan.ffn_dim = 128;
        cfg.wan.freq_dim = 32;
        cfg.wan.text_dim = 32;
        cfg.wan.in_dim = 20;
        cfg.wan.out_dim = 16;
        cfg.wan.vae_z_dim = 16;
        cfg.wan.patch_size = (1, 2, 2);
        cfg.wan.quantization = None;
        cfg
    }

    /// Seeded uniform draws shared by the synthetic weights and inputs of one test.
    struct Det(std::cell::Cell<u64>);

    impl Det {
        fn draw(&self, shape: &[i32], scale: f32) -> Array {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n);
            let mut s = self.0.get();
            for _ in 0..n {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 11) as f64 / (1_u64 << 53) as f64) as f32 - 0.5;
                data.push(u * scale);
            }
            self.0.set(s);
            Array::from_slice(&data, shape)
        }
    }

    /// Write a random synthetic SCAIL-2 DiT for `cfg` (raw `SCAIL2Model` names) to a temp file.
    fn synthetic_dit(cfg: &Scail2Config, d: &Det) -> (tempfile::TempDir, std::path::PathBuf) {
        let det = |shape: &[i32], scale: f32| d.draw(shape, scale);
        let dim = cfg.wan.dim as i32;
        let ffn = cfg.wan.ffn_dim as i32;
        let (pt, ph, pw) = (1_i32, 2_i32, 2_i32);
        let patch_vol = pt * ph * pw;

        let mut map: std::collections::HashMap<String, Array> = std::collections::HashMap::new();
        let put_lin = |map: &mut std::collections::HashMap<String, Array>,
                       prefix: &str,
                       out: i32,
                       inp: i32| {
            map.insert(format!("{prefix}.weight"), det(&[out, inp], 0.1));
            map.insert(format!("{prefix}.bias"), det(&[out], 0.05));
        };
        map.insert(
            "patch_embedding.weight".into(),
            det(&[dim, cfg.wan.in_dim as i32, pt, ph, pw], 0.1),
        );
        map.insert("patch_embedding.bias".into(), det(&[dim], 0.05));
        map.insert(
            "patch_embedding_pose.weight".into(),
            det(&[dim, cfg.wan.in_dim as i32, pt, ph, pw], 0.1),
        );
        map.insert("patch_embedding_pose.bias".into(), det(&[dim], 0.05));
        map.insert(
            "patch_embedding_mask.weight".into(),
            det(&[dim, cfg.mask_dim as i32, pt, ph, pw], 0.1),
        );
        map.insert("patch_embedding_mask.bias".into(), det(&[dim], 0.05));
        put_lin(&mut map, "text_embedding.0", dim, cfg.wan.text_dim as i32);
        put_lin(&mut map, "text_embedding.2", dim, dim);
        put_lin(&mut map, "time_embedding.0", dim, cfg.wan.freq_dim as i32);
        put_lin(&mut map, "time_embedding.2", dim, dim);
        put_lin(&mut map, "time_projection.1", 6 * dim, dim);
        map.insert("img_emb.proj.0.weight".into(), det(&[1280], 0.1));
        map.insert("img_emb.proj.0.bias".into(), det(&[1280], 0.05));
        put_lin(&mut map, "img_emb.proj.1", 1280, 1280);
        put_lin(&mut map, "img_emb.proj.3", dim, 1280);
        map.insert("img_emb.proj.4.weight".into(), det(&[dim], 0.1));
        map.insert("img_emb.proj.4.bias".into(), det(&[dim], 0.05));
        for i in 0..cfg.wan.num_layers {
            let p = format!("blocks.{i}");
            map.insert(format!("{p}.modulation"), det(&[1, 6, dim], 0.1));
            for proj in ["q", "k", "v", "o"] {
                put_lin(&mut map, &format!("{p}.self_attn.{proj}"), dim, dim);
            }
            map.insert(format!("{p}.self_attn.norm_q.weight"), det(&[dim], 0.1));
            map.insert(format!("{p}.self_attn.norm_k.weight"), det(&[dim], 0.1));
            for proj in ["q", "k", "v", "o", "k_img", "v_img"] {
                put_lin(&mut map, &format!("{p}.cross_attn.{proj}"), dim, dim);
            }
            for norm in ["norm_q", "norm_k", "norm_k_img"] {
                map.insert(format!("{p}.cross_attn.{norm}.weight"), det(&[dim], 0.1));
            }
            map.insert(format!("{p}.norm3.weight"), det(&[dim], 0.1));
            map.insert(format!("{p}.norm3.bias"), det(&[dim], 0.05));
            put_lin(&mut map, &format!("{p}.ffn.0"), ffn, dim);
            put_lin(&mut map, &format!("{p}.ffn.2"), dim, ffn);
        }
        map.insert("head.modulation".into(), det(&[1, 2, dim], 0.1));
        put_lin(
            &mut map,
            "head.head",
            cfg.wan.out_dim as i32 * patch_vol,
            dim,
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("dit.safetensors");
        Array::save_safetensors(map, None, &path).expect("save synthetic dit");
        (dir, path)
    }

    /// SW-7440 (OPT-13 AC2): resident `Scail2Dit::from_weights` vs S+D+A+T optimized
    /// `Scail2Dit::from_weights_deferred` + `Scail2BlockStream(window=1)` + chunked 3D attention
    /// must match on multi-frame synthetic video latents.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_and_sdat_deferred_chunked_video_forward_match() {
        let cfg = tiny_cfg();
        let d = Det(std::cell::Cell::new(1_u64));
        let det = |shape: &[i32], scale: f32| d.draw(shape, scale);
        let (_dir, path) = synthetic_dit(&cfg, &d);

        let weights = Weights::from_file(&path).expect("open dit");
        let resident = Scail2Dit::from_weights(&weights, &cfg).expect("resident");
        let mut optimized = Scail2Dit::from_weights_deferred(&weights, &cfg).expect("deferred");
        let stream = Scail2BlockStream::new(WeightsSource::File(path), cfg.clone());
        optimized
            .attach_block_stream(stream, 1, CancelFlag::new())
            .expect("attach block stream");

        let x = det(&[16, 2, 4, 4], 1.0);
        let reference = det(&[16, 1, 4, 4], 1.0);
        let ref_masks = det(&[28, 3, 4, 4], 1.0);
        let pose = det(&[16, 2, 2, 2], 1.0);
        let driving_masks = det(&[28, 2, 2, 2], 1.0);
        let clip_fea = det(&[1, 1, 1280], 1.0);
        let context = det(&[2, cfg.wan.text_dim as i32], 1.0);
        let inputs = Scail2Inputs {
            x: &x,
            ref_latent: &reference,
            ref_masks: &ref_masks,
            pose_latent: &pose,
            driving_masks: &driving_masks,
            history_mask: None,
            additional_ref_latent: None,
            additional_ref_masks: None,
            clip_fea: &clip_fea,
            context: &context,
            t: 500.0,
            replace_flag: false,
            nag: None,
        };
        let res_out = resident.forward(&inputs).expect("resident forward");
        let deferred_unbounded = optimized
            .forward(&inputs)
            .expect("deferred unbounded forward");
        let stream_diff = mlx_gen::testing::max_abs_diff(&res_out, &deferred_unbounded);
        assert!(
            stream_diff < 1e-6,
            "mlx-gen-scail2 resident vs deferred (unbounded) max_abs_diff={stream_diff}"
        );
        optimized.set_attention_budget(AttentionBudget::from_score_elements(16, true));
        let opt_out = optimized.forward(&inputs).expect("optimized forward");
        let diff = mlx_gen::testing::max_abs_diff(&res_out, &opt_out);
        assert!(
            diff < 5e-4,
            "mlx-gen-scail2 resident vs deferred+chunked max_abs_diff={diff}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::resident_and_sdat_deferred_chunked_video_forward_match");
    }

    /// SW-7522: NAG on the SCAIL-2 DiT. At one block's I2V cross-attention the guided text term
    /// follows the two-branch oracle `(1 + phi) * positive - phi * negative` (alpha 1, a tau that
    /// never clips) on the generated video rows, with the unguided CLIP image term added after it;
    /// the reference-character, clean-history and driving-pose rows keep the positive result, and
    /// the row-blocked query path declares the same rows per block. Through the whole DiT the
    /// resident and streamed stacks agree under NAG, a negative prompt equal to the positive one
    /// reproduces the unguided forward, and a request whose NAG resolves off (phi 0 / alpha 0) is
    /// the ordinary forward bit for bit.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_generated_video_tokens_of_the_text_cross_attention() {
        use mlx_gen::gen_core::GenerationRequest;
        use mlx_gen::testing::max_abs_diff;
        use mlx_rs::ops::indexing::IndexOp;
        use mlx_rs::ops::subtract;

        // Captions pad to `text_len` rows before the text embedding. At the 14B default (512) the
        // 2-row positive and 3-row negative captions below would share 509 identical padding rows,
        // and the near-uniform attention of the synthetic weights would average their difference
        // away, so the DiT-level move would measure the padding, not NAG. Four rows, as the Candle
        // twin's tiny config, keeps the captions dominant.
        let mut cfg = tiny_cfg();
        cfg.wan.text_len = 4;
        let d = Det(std::cell::Cell::new(7_u64));
        let det = |shape: &[i32], scale: f32| d.draw(shape, scale);
        let (_dir, path) = synthetic_dit(&cfg, &d);
        let weights = Weights::from_file(&path).expect("open dit");
        let dim = cfg.wan.dim as i32;
        let config = NagConfig {
            negative_prompt: "static, blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let rows = |x: &Array, lo: i32, hi: i32| x.index((.., lo..hi, ..));

        // --- one block's I2V cross-attention ---
        // [4 reference | 8 clean history | 8 generated | 4 pose] query rows.
        let cross = CrossAttnI2V::load(&weights, "blocks.0.cross_attn", &cfg).expect("cross");
        let x = det(&[1, 24, dim], 1.0);
        let text = det(&[1, 6, dim], 1.0);
        let negative = det(&[1, 5, dim], 1.0);
        let img = det(&[1, 3, dim], 1.0);
        let f32_ = Dtype::Float32;
        let positive = cross
            .forward(&x, &text, &img, None, f32_, None)
            .expect("positive");
        let negative_out = cross
            .forward(&x, &negative, &img, None, f32_, None)
            .expect("negative");
        let nag = CrossNag {
            negative: negative.clone(),
            queries: gen_core_family::wan_nag::scail2_query_spans(4, 2, 8, 1, 4),
            config: &config,
        };
        let guided = cross
            .forward(&x, &text, &img, Some(&nag), f32_, None)
            .expect("guided");
        // The output projection is affine and the oracle's weights sum to one, so the guided
        // block output is the same combination of the two branch outputs.
        let oracle = subtract(
            positive.multiply(Array::from_f32(1.5)).unwrap(),
            negative_out.multiply(Array::from_f32(0.5)).unwrap(),
        )
        .unwrap();
        let target = max_abs_diff(&rows(&guided, 12, 20), &rows(&oracle, 12, 20));
        assert!(target < 1e-4, "guided video rows vs oracle {target}");
        for (lo, hi) in [(0, 12), (20, 24)] {
            let shared = max_abs_diff(&rows(&guided, lo, hi), &rows(&positive, lo, hi));
            assert!(shared < 1e-5, "unguided rows {lo}..{hi} moved {shared}");
        }
        let moved = max_abs_diff(&rows(&guided, 12, 20), &rows(&positive, 12, 20));
        assert!(moved > 1e-3, "NAG must move the generated rows ({moved})");
        // Row blocks of 5 cut every span; each block declares its own rows.
        let blocked = cross
            .forward(&x, &text, &img, Some(&nag), f32_, Some(5))
            .expect("row-blocked guided");
        let blocked_diff = max_abs_diff(&blocked, &guided);
        assert!(blocked_diff < 1e-5, "row-blocked NAG {blocked_diff}");

        // --- the whole DiT ---
        let resident = Scail2Dit::from_weights(&weights, &cfg).expect("resident");
        let mut streamed = Scail2Dit::from_weights_deferred(&weights, &cfg).expect("deferred");
        streamed
            .attach_block_stream(
                Scail2BlockStream::new(WeightsSource::File(path.clone()), cfg.clone()),
                1,
                CancelFlag::new(),
            )
            .expect("attach block stream");
        let latent = det(&[16, 2, 4, 4], 1.0);
        let reference = det(&[16, 1, 4, 4], 1.0);
        let ref_masks = det(&[28, 3, 4, 4], 1.0);
        let pose = det(&[16, 2, 2, 2], 1.0);
        let driving_masks = det(&[28, 2, 2, 2], 1.0);
        let clip_fea = det(&[1, 1, 1280], 1.0);
        let context = det(&[2, cfg.wan.text_dim as i32], 1.0);
        let negative_context = det(&[3, cfg.wan.text_dim as i32], 1.0);
        // A continuation window: the first latent frame is clean history.
        let history_mask = mlx_rs::ops::concatenate_axis(
            &[
                &Array::ones::<f32>(&[4, 1, 4, 4]).unwrap(),
                &Array::zeros::<f32>(&[4, 1, 4, 4]).unwrap(),
            ],
            1,
        )
        .unwrap();
        let inputs = |nag: Option<Scail2Nag<'_>>| -> Array {
            let inp = Scail2Inputs {
                x: &latent,
                ref_latent: &reference,
                ref_masks: &ref_masks,
                pose_latent: &pose,
                driving_masks: &driving_masks,
                history_mask: Some(&history_mask),
                additional_ref_latent: None,
                additional_ref_masks: None,
                clip_fea: &clip_fea,
                context: &context,
                t: 500.0,
                replace_flag: false,
                nag,
            };
            resident.forward(&inp).expect("resident forward")
        };
        fn window<'a>(negative_context: &'a Array, config: &'a NagConfig) -> Scail2Nag<'a> {
            Scail2Nag {
                negative_context,
                config,
                history_frames: 1,
            }
        }
        let plain = inputs(None);
        let guided = inputs(Some(window(&negative_context, &config)));
        assert_eq!(guided.shape(), plain.shape());
        let moved = max_abs_diff(&guided, &plain);
        assert!(moved > 1e-4, "NAG must move the DiT prediction ({moved})");
        let echo = max_abs_diff(&inputs(Some(window(&context, &config))), &plain);
        assert!(
            echo < 1e-4,
            "negative == positive must reproduce the forward ({echo})"
        );
        let streamed_out = streamed
            .forward(&Scail2Inputs {
                x: &latent,
                ref_latent: &reference,
                ref_masks: &ref_masks,
                pose_latent: &pose,
                driving_masks: &driving_masks,
                history_mask: Some(&history_mask),
                additional_ref_latent: None,
                additional_ref_masks: None,
                clip_fea: &clip_fea,
                context: &context,
                t: 500.0,
                replace_flag: false,
                nag: Some(window(&negative_context, &config)),
            })
            .expect("streamed forward");
        let stream_diff = max_abs_diff(&streamed_out, &guided);
        assert!(stream_diff < 1e-5, "streamed vs resident NAG {stream_diff}");

        // --- NAG off is an exact bypass: the route resolves phi 0 / alpha 0 to no NAG ---
        let descriptor = crate::pipeline::descriptor();
        for off in [
            NagConfig {
                phi: 0.0,
                ..config.clone()
            },
            NagConfig {
                alpha: 0.0,
                ..config.clone()
            },
        ] {
            let req = GenerationRequest {
                prompt: "a dancer".into(),
                guidance: Some(1.0),
                features: mlx_gen::gen_core::FeatureParams {
                    nag: Some(off),
                    ..Default::default()
                },
                ..Default::default()
            };
            let resolved = descriptor.capabilities.resolve_nag(&req).expect("resolve");
            assert!(resolved.is_none());
            let off_out = inputs(resolved.map(|config| window(&negative_context, config)));
            assert_eq!(
                max_abs_diff(&off_out, &plain),
                0.0,
                "NAG off must be bit-identical"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::nag_guides_only_the_generated_video_tokens_of_the_text_cross_attention");
    }

    #[test]
    fn compiled_scail2_modulate_and_gated_match_eager() {
        let x = Array::from_slice(&[1.0f32, -0.5, 0.25, 2.0], &[1, 1, 4]);
        let scale = Array::from_slice(&[0.25f32, -0.5, 1.0, 0.125], &[1, 1, 4]);
        let shift = Array::from_slice(&[-0.25f32, 0.75, -0.5, 0.5], &[1, 1, 4]);

        mlx_gen::nn::set_compile_glue(false);
        let eager_mod = modulate(&x, &scale, &shift).unwrap();
        let eager_gated = gated(&x, &scale, &shift).unwrap();

        let _guard = mlx_gen::nn::CompileGlueGuard::enable();
        let scope =
            mlx_gen::diagnostics::begin_observed_request("scail2-opt16-epilogue-parity", "scail2")
                .unwrap();
        let compiled_mod = modulate(&x, &scale, &shift).unwrap();
        let compiled_gated = gated(&x, &scale, &shift).unwrap();
        let report = scope.finish();

        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_mod, &eager_mod)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_gated, &eager_gated)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_MODULATE,
                ..
            }
        )));
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_GATED,
                ..
            }
        )));
    }
}
