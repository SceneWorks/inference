//! SANA **Linear Diffusion Transformer trunk** — component-for-component candle port of diffusers
//! `SanaTransformer2DModel` / `SanaTransformerBlock`, mirroring the mlx-gen-sana trunk (mlx-gen #613,
//! story sc-8487). This is sc-11778, epic 11776 — the candle/CUDA sibling of that MLX port.
//!
//! Port target: `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (the 1.6B model). We write the
//! **f32 image inference path** (the port-playbook's "f32-or-split" convention; the whole trunk runs
//! f32 like the sibling DC-AE decoder, and the linear-attention `1/(Σ+eps)` normalizer is f32 in the
//! reference regardless). No training path.
//!
//! ## Architecture (the four story pillars)
//!
//!  - **ReLU linear self-attention** (`attn1`, `SanaLinearAttnProcessor2_0`) — O(N) attention:
//!    `ReLU(Q),ReLU(K)`, then the reference's `value`-padded-ones-row normalizer collapsed to the
//!    algebraically identical numerator/denominator split `num = (V·Kᵀ)·Q`, `den = (Σ_n K)·Q`,
//!    divided with a `1/(·+1e-15)` normalizer. This is the **same shared hard primitive the DC-AE
//!    spike wrote once** — `crate::dc_ae::relu_linear_attention` — reused verbatim here (the trunk's
//!    `attn1` is the plain single-scale case: no multiscale QKV projections). `attention_bias=false`
//!    for SANA-1.6B → `to_q/k/v` bias-free; `to_out.0` carries a bias.
//!  - **Cross-attention** (`attn2`, standard softmax SDPA) to the caption embeddings — `to_q/k/v` all
//!    bias-carrying, KV from the projected+normed caption.
//!  - **Mix-FFN** (`ff`, `GLUMBConv`) — `conv_inverted(1×1) → SiLU → conv_depth(3×3 depthwise) →
//!    gated SiLU → conv_point(1×1, no bias)`. The 3×3 depthwise conv is the token-mixer. This reuses
//!    the spike's shared `crate::dc_ae::glu_mbconv_core` (the DC-AE `GLUMBConv` and this Mix-FFN are
//!    the same gated inverted-bottleneck; the block here owns its own residual + modulation-gate, so
//!    it uses the bare core with `norm_type=None, residual_connection=False`).
//!  - **NoPE** — `interpolation_scale=None` ⇒ `patch_embed` carries no `pos_embed`; the conv patchify
//!    (here `patch_size=1`, a 1×1 conv) plus the Mix-FFN depthwise conv provide all locality.
//!
//! Per-block adaLN-single modulation `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
//! gate_mlp)` comes from `block.scale_shift_table[6,dim] + timestep_emb.reshape(B,6,-1)`; the
//! timestep path is `Timesteps(256) → timestep_embedder(MLP) = embedded_timestep`, then
//! `time_embed.linear(SiLU(embedded_timestep)) → [B, 6·dim]`. Output: `SanaModulatedNorm`
//! (affine-free LayerNorm + `scale_shift_table[2,dim] + embedded_timestep`) → `proj_out` →
//! unpatchify to `[B, out_channels, H, W]` (32 channels = the DC-AE f32c32 latent, so the trunk's
//! output feeds [`crate::dc_ae::DcAeDecoder::decode`] directly).
//!
//! **Layout: token `[B, N, C]` for the attention/Linear/LayerNorm ops, NCHW `[B, C, H, W]` for the
//! conv ops** — the same split the reference uses, except candle stays NCHW-native for the convs
//! where MLX transposed to NHWC (numerically identical: the conv weights load `[O, I/groups, kH, kW]`
//! as-is and the Mix-FFN grid is arranged into the same spatial order). Tensor keys are the diffusers
//! `SanaTransformer2DModel` names exactly, so a converted checkpoint (or the committed tiny golden)
//! loads unchanged.

use std::path::PathBuf;

use candle_gen::candle_core::{DType, Device, Result, Tensor, D};
use candle_gen::candle_nn::ops::{silu, softmax_last_dim};
use candle_gen::candle_nn::Module;
use candle_gen::quant::{linear_from_weights, ActPrecision, Nvfp4Context, Nvfp4Linear, QLinear};
use candle_gen::BudgetedConv2d as Conv2d;
use candle_gen::Weights;

use crate::config::SanaTransformerConfig;
use crate::dc_ae::{conv, glu_mbconv_core, relu_linear_attention};
use crate::nvfp4_dit::{report_over, DitPlan, LayerRole, Nvfp4Report, Proj, SanaProj};

/// The published SANA q4/q8 snapshots use the standard MLX affine group-64 layout. There is no
/// component config sidecar for this family, so validation is deliberately keyed to the exact
/// converted projection surface instead of guessing from an arbitrary `.scales` tensor.
const MLX_PACKED_GROUP: usize = 64;

fn packed_linear_bases(cfg: &SanaTransformerConfig) -> Vec<(String, bool)> {
    let mut bases = Vec::with_capacity(cfg.num_layers as usize * 8 + 9);
    let (ts1, ts2) = if cfg.guidance_embeds {
        (
            "time_embed.timestep_embedder.linear_1",
            "time_embed.timestep_embedder.linear_2",
        )
    } else {
        (
            "time_embed.emb.timestep_embedder.linear_1",
            "time_embed.emb.timestep_embedder.linear_2",
        )
    };
    bases.extend([
        (ts1.into(), true),
        (ts2.into(), true),
        ("time_embed.linear".into(), true),
        ("caption_projection.linear_1".into(), true),
        ("caption_projection.linear_2".into(), true),
        ("proj_out".into(), true),
    ]);
    if cfg.guidance_embeds {
        bases.extend([
            ("time_embed.guidance_embedder.linear_1".into(), true),
            ("time_embed.guidance_embedder.linear_2".into(), true),
        ]);
    }
    for i in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{i}");
        bases.extend([
            (format!("{p}.attn1.to_q"), false),
            (format!("{p}.attn1.to_k"), false),
            (format!("{p}.attn1.to_v"), false),
            (format!("{p}.attn1.to_out.0"), true),
            (format!("{p}.attn2.to_q"), true),
            (format!("{p}.attn2.to_k"), true),
            (format!("{p}.attn2.to_v"), true),
            (format!("{p}.attn2.to_out.0"), true),
        ]);
    }
    bases
}

/// Return the packed tier bit-width if this is a hosted SANA affine snapshot, otherwise `None`
/// for a fully dense checkpoint. A partial/mixed checkpoint is never allowed to quietly treat U32
/// codes as dense weights: it fails with the missing key and expected group-64 layout.
fn validate_packed_tier(
    w: &Weights,
    cfg: &SanaTransformerConfig,
) -> candle_gen::Result<Option<usize>> {
    let bases = packed_linear_bases(cfg);
    use candle_gen::quant::stored_ggml::{stored_ggml_bits, stored_ggml_storage};
    // A Candle-native GGML tier (SW-7285) stores a projection as ONE `{base}.weight` of GGML blocks
    // (`U8 [out, in / 32, block_bytes]`) — the packed equivalent of the affine triple.
    let is_packed = bases.iter().any(|(base, _)| {
        w.contains(&format!("{base}.scales"))
            || w.is_affine_codes(&format!("{base}.weight"))
            || stored_ggml_storage(w, base).is_some()
    });
    if !is_packed {
        return Ok(None);
    }
    // A stored-GGML trunk whose marker declares its widths (`cfg.stored_widths`, SW-7285) is
    // judged by that declaration through the shared rule — every stored block admitted, each
    // override's count matched — and is its declared tier; without one every projection agrees.
    let declared = cfg.stored_widths.as_ref();
    if let Some(widths) = declared {
        candle_gen::quant::stored_ggml::admit_weights(widths, w, "SANA packed tier")?;
    }

    let mut bits = None;
    let mut merge_bits = |base: &str, this_bits: usize| -> candle_gen::Result<()> {
        match bits {
            Some(expected) if expected != this_bits => Err(candle_gen::CandleError::Msg(format!(
                "SANA packed tier mixes Q{expected} and Q{this_bits} projections ({base}); select \
                 one coherent Q4 or Q8 tier"
            ))),
            _ => {
                bits = Some(this_bits);
                Ok(())
            }
        }
    };
    for (base, has_bias) in bases {
        let weight_key = format!("{base}.weight");
        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");
        if let Some((dtype, ..)) = stored_ggml_storage(w, &base) {
            if w.contains(&scales_key) || w.contains(&biases_key) {
                return Err(candle_gen::CandleError::Msg(format!(
                    "SANA packed tier stores {base} as GGML blocks and also carries affine parts — \
                     a tier stores a projection one way, never both"
                )));
            }
            if has_bias && !w.contains(&format!("{base}.bias")) {
                return Err(candle_gen::CandleError::Msg(format!(
                    "SANA packed tier is incomplete: missing {base}.bias for its biased projection"
                )));
            }
            let block_bits = stored_ggml_bits(dtype).ok_or_else(|| {
                candle_gen::CandleError::Msg(format!(
                    "SANA packed tier stores {base} as unsupported {dtype:?} blocks"
                ))
            })?;
            // Admitted above against the declaration, whose tier it then is.
            merge_bits(&base, declared.map_or(block_bits, |widths| widths.bits()))?;
            continue;
        }
        for key in [&weight_key, &scales_key, &biases_key] {
            if !w.contains(key) {
                return Err(candle_gen::CandleError::Msg(format!(
                    "SANA packed tier is incomplete: missing {key}; every converted DiT projection \
                     must carry MLX group-{MLX_PACKED_GROUP} weight/scales/biases parts"
                )));
            }
        }
        if has_bias && !w.contains(&format!("{base}.bias")) {
            return Err(candle_gen::CandleError::Msg(format!(
                "SANA packed tier is incomplete: missing {base}.bias for its biased projection"
            )));
        }
        let weight = w.require(&weight_key)?;
        let scales = w.require(&scales_key)?;
        let biases = w.require(&biases_key)?;
        if weight.dtype() != DType::U32 || scales.dims2()? != biases.dims2()? {
            return Err(candle_gen::CandleError::Msg(format!(
                "SANA packed tier has invalid affine parts for {base}: expected U32 weight and equal \
                 rank-2 scales/biases"
            )));
        }
        let (out, packed_cols) = weight.dims2()?;
        let (scale_out, scale_cols) = scales.dims2()?;
        if out != scale_out || scale_cols == 0 {
            return Err(candle_gen::CandleError::Msg(format!(
                "SANA packed tier has invalid group-{MLX_PACKED_GROUP} geometry for {base}"
            )));
        }
        let this_bits =
            candle_gen::quant::mlx_packed_bits_gs(packed_cols, scale_cols, MLX_PACKED_GROUP);
        if !matches!(this_bits, 4 | 8) {
            return Err(candle_gen::CandleError::Msg(format!(
                "SANA packed tier has unsupported Q{this_bits} affine layout for {base}; expected Q4 or Q8 group-{MLX_PACKED_GROUP}"
            )));
        }
        merge_bits(&base, this_bits)?;
    }
    Ok(bits)
}

// ----------------------------------------------------------------------------------------------
// Shared scalar / norm primitives (f32).
// ----------------------------------------------------------------------------------------------

/// Packed-detecting SANA `nn.Linear`: dense checkpoints retain the original f32 `Linear`, while
/// the hosted MLX q4/q8 triples land in Candle's affine repacker directly.
fn linear(w: &Weights, prefix: &str, bias: bool) -> candle_gen::Result<QLinear> {
    linear_from_weights(w, prefix, bias)
}

/// Load one trunk **projection** under a [`DitPlan`] (sc-11045): dense f32 [`Linear`] by default, or an
/// [`Nvfp4Linear`] serving the same weight packed NVFP4 when the plan asks for it.
///
/// `role` carries what the dotted key cannot: SANA's first/last transformer block, and its final
/// output projection. Both are policy-relevant and neither is inferable from the name alone — see
/// [`LayerRole`] and [`DitPlan::act_for`].
///
/// The NVFP4 arm never fails on an ineligible device or shape: [`Nvfp4Linear`] resolves the capability
/// gate itself and transparently serves dequant→bf16 (sc-11041), so this loader is safe to call on any
/// backend.
fn proj(
    w: &Weights,
    prefix: &str,
    bias: bool,
    plan: &DitPlan,
    role: LayerRole,
) -> candle_gen::Result<Proj> {
    if !plan.is_nvfp4() {
        // Dense f32 — the byte-unchanged baseline path. Loaded ONLY inside this branch: on the NVFP4
        // path the dense `Linear` is never used, and building it up front held a dense f32 weight live
        // alongside the packed one across `Nvfp4Linear::from_dense` — a redundant device alloc + copy
        // per projection, ×163 at peak load (sc-11045 review, MINOR 5).
        return Ok(Proj::new(
            SanaProj::Packed(Box::new(linear(w, prefix, bias)?)),
            prefix,
            plan,
            ActPrecision::W4A16,
        ));
    }
    let act = plan.act_for(prefix, role);
    let weight = w
        .require(&format!("{prefix}.weight"))?
        .to_dtype(DType::F32)?;
    let b = if bias {
        Some(w.require(&format!("{prefix}.bias"))?.to_dtype(DType::F32)?)
    } else {
        None
    };
    let device = weight.device().clone();
    // sc-12274: build against the plan's ONE shared per-device cuBLASLt handle — `from_dense` would
    // construct a private handle, and its eager 32 MiB workspace, per projection (×163 on SANA).
    let lin = Nvfp4Linear::from_dense_in(&weight, b, &device, act, plan.nvfp4_context())?;
    Ok(Proj::new(SanaProj::Nvfp4(Box::new(lin)), prefix, plan, act))
}

/// Affine-free LayerNorm over the last axis, f32 (diffusers `norm1`/`norm2`/`norm_out` are all
/// `elementwise_affine=False` — the adaLN modulation supplies the affine externally).
#[cfg(test)]
fn layer_norm_affine_free(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let centered = xf.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.to_dtype(dt)
}

/// `RMSNorm(elementwise_affine=True, bias=False)` over the last axis, f32 reduction (diffusers
/// `caption_norm`, and — Sprint — the `rms_norm_across_heads` qk-norm). `weight` is `[C]`.
fn rms_norm_last(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    candle_gen::norm::rms_norm_unscaled(x, eps)?.broadcast_mul(weight)
}

// adaLN-single affine `norm · (1 + scale) + shift` (diffusers `hidden * (1 + scale) + shift`).
// `scale`/`shift` are `[B, 1, dim]`, `norm` is `[B, N, dim]` — broadcast over the token axis. The
// shared composable modulate (SW-6129), the exact body of the private copy it replaced.
#[cfg(test)]
use candle_gen::modulate::modulate;

/// The adaLN-single `LayerNorm(x) · (1 + scale) + shift` over `layer_norm_affine_free`'s chain
/// (f32 `mean_keepdim` / sub / `sqr` / `mean_keepdim` / `+ eps` / `sqrt` / div, cast back, then
/// modulated in `x`'s dtype): the shared fused AdaLN (SW-6129) — `AdaLnChain::layer(eps)` is that
/// chain op for op, one launch on CUDA, the chain itself elsewhere.
fn ln_modulate(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    candle_gen::modulate::adaln_chain(
        x,
        &candle_gen::modulate::AdaLnChain::layer(eps),
        scale,
        shift,
    )
}

/// Sinusoidal timestep embedding (diffusers `Timesteps`, `flip_sin_to_cos=True` ⇒ `[cos | sin]`).
/// `t` is `[B]`; returns `[B, dim]`. For SANA: `dim=256, max_period=10000, downscale_freq_shift=0`.
fn timestep_sincos(
    t: &Tensor,
    dim: usize,
    max_period: f64,
    downscale_freq_shift: f64,
) -> Result<Tensor> {
    let spec = candle_gen::timestep::SinusoidSpec::diffusers_cos_first()
        .with_max_period(max_period)
        .with_downscale_freq_shift(downscale_freq_shift);
    candle_gen::timestep::timestep_sincos_with_spec(t, dim, &spec)
}

// ----------------------------------------------------------------------------------------------
// ReLU linear self-attention (attn1) — reuses the DC-AE spike's shared primitive.
// ----------------------------------------------------------------------------------------------

/// `SanaLinearAttnProcessor2_0`: ReLU linear attention over the token axis. Input/output `[B, N, C]`.
struct LinearSelfAttn {
    to_q: Proj,
    to_k: Proj,
    to_v: Proj,
    to_out: Proj,
    /// Sprint `qk_norm = "rms_norm_across_heads"`: RMSNorm over the full projected query / key (the
    /// whole `inner_dim`), applied BEFORE the head split and the ReLU. `None` for base SANA.
    norm_q: Option<Tensor>,
    norm_k: Option<Tensor>,
    heads: usize,
    attn_eps: f64,
    qk_norm_eps: f64,
}

impl LinearSelfAttn {
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &SanaTransformerConfig,
        plan: &DitPlan,
        edge: bool,
    ) -> candle_gen::Result<Self> {
        let (norm_q, norm_k) = if cfg.qk_norm {
            (
                Some(
                    w.require(&format!("{prefix}.norm_q.weight"))?
                        .to_dtype(DType::F32)?,
                ),
                Some(
                    w.require(&format!("{prefix}.norm_k.weight"))?
                        .to_dtype(DType::F32)?,
                ),
            )
        } else {
            (None, None)
        };
        let role = LayerRole::edge_block(edge);
        Ok(Self {
            // attention_bias=false → q/k/v bias-free; to_out.0 carries a bias.
            to_q: proj(w, &format!("{prefix}.to_q"), false, plan, role)?,
            to_k: proj(w, &format!("{prefix}.to_k"), false, plan, role)?,
            to_v: proj(w, &format!("{prefix}.to_v"), false, plan, role)?,
            to_out: proj(w, &format!("{prefix}.to_out.0"), true, plan, role)?,
            norm_q,
            norm_k,
            heads: cfg.num_attention_heads as usize,
            attn_eps: cfg.attn_eps as f64,
            qk_norm_eps: cfg.attn_qk_norm_eps as f64,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, _c) = x.dims3()?;

        // qk_norm (Sprint): RMSNorm over the full inner_dim BEFORE the head split (diffusers applies
        // `attn.norm_q(query)` / `attn.norm_k(key)` to the `[B,N,inner]` projection).
        let q = self.to_q.forward(x)?;
        let q = match &self.norm_q {
            Some(g) => rms_norm_last(&q, g, self.qk_norm_eps)?,
            None => q,
        };
        let k = self.to_k.forward(x)?;
        let k = match &self.norm_k {
            Some(g) => rms_norm_last(&k, g, self.qk_norm_eps)?,
            None => k,
        };
        let v = self.to_v.forward(x)?;
        let inner = q.dim(D::Minus1)?;
        let hd = inner / self.heads;

        // [B,N,inner] → [B,heads,hd,N] (diffusers transpose(1,2).unflatten(1,(heads,-1))). This is the
        // exact `[B, groups, head_dim, N]` layout the shared spike primitive consumes.
        let to_hdn = |a: &Tensor| -> Result<Tensor> {
            a.reshape((b, n, self.heads, hd))?
                .permute((0, 2, 3, 1))?
                .contiguous()
        };
        let q = to_hdn(&q)?.relu()?; // φ(q) = ReLU(q)
        let k = to_hdn(&k)?.relu()?; // φ(k) = ReLU(k)
        let v = to_hdn(&v)?;

        // Reused verbatim from the DC-AE spike (sc-11777): num = (V·Kᵀ)·Q, den = (Σ_n K)·Q, / (·+eps).
        let out = relu_linear_attention(&q, &k, &v, self.attn_eps)?; // [B,heads,hd,N]

        // [B,heads,hd,N] → [B,N,inner]
        let out = out.permute((0, 3, 1, 2))?.reshape((b, n, inner))?;
        let out = self.to_out.forward(&out)?;

        // The reference clips `to_out` to fp16's representable range as an overflow guard, but only
        // when the input dtype was fp16 (`if original_dtype == torch.float16`). Our f32 path is
        // unchanged; kept for fidelity if a caller ever runs this trunk in f16.
        if x.dtype() == DType::F16 {
            out.clamp(-65504.0f32, 65504.0f32)
        } else {
            Ok(out)
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Standard cross-attention (attn2) to the caption embedding.
// ----------------------------------------------------------------------------------------------

struct CrossAttn {
    to_q: Proj,
    to_k: Proj,
    to_v: Proj,
    to_out: Proj,
    norm_q: Option<Tensor>,
    norm_k: Option<Tensor>,
    heads: usize,
    qk_norm_eps: f64,
}

impl CrossAttn {
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &SanaTransformerConfig,
        plan: &DitPlan,
        edge: bool,
    ) -> candle_gen::Result<Self> {
        let (norm_q, norm_k) = if cfg.qk_norm {
            (
                Some(
                    w.require(&format!("{prefix}.norm_q.weight"))?
                        .to_dtype(DType::F32)?,
                ),
                Some(
                    w.require(&format!("{prefix}.norm_k.weight"))?
                        .to_dtype(DType::F32)?,
                ),
            )
        } else {
            (None, None)
        };
        let role = LayerRole::edge_block(edge);
        Ok(Self {
            to_q: proj(w, &format!("{prefix}.to_q"), true, plan, role)?,
            to_k: proj(w, &format!("{prefix}.to_k"), true, plan, role)?,
            to_v: proj(w, &format!("{prefix}.to_v"), true, plan, role)?,
            to_out: proj(w, &format!("{prefix}.to_out.0"), true, plan, role)?,
            norm_q,
            norm_k,
            heads: cfg.num_cross_attention_heads as usize,
            qk_norm_eps: cfg.attn_qk_norm_eps as f64,
        })
    }

    /// `x` (query) `[B, N, dim]`, `kv` (caption) `[B, M, dim]`, `kv_mask` (optional `[B, M]`,
    /// `1.0` real / `0.0` padding). The mask is applied additively before softmax, matching the MLX
    /// sibling and diffusers' `encoder_attention_mask` semantics.
    fn forward(
        &self,
        x: &Tensor,
        kv: &Tensor,
        kv_mask: Option<&Tensor>,
        score_budget: Option<usize>,
    ) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let m = kv.dim(1)?;
        let (q, k, v, inner, scale) = self.project(x, kv)?;
        let bias = kv_mask.map(|mask| caption_bias(mask, b, m)).transpose()?;
        let budget = score_budget.unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        let ctx = candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            &q,
            &k,
            &v,
            scale,
            bias.as_ref(),
            softmax_last_dim,
            budget,
        )?;

        let ctx = ctx.permute((0, 2, 1, 3))?.reshape((b, n, inner))?;
        self.to_out.forward(&ctx)
    }

    /// [`forward`](Self::forward) with the NAG negative caption bound. The latent queries attend the
    /// positive caption rows followed by the negative caption rows, each with its own padding mask,
    /// through the shared NAG attention. Without NAG this is exactly [`forward`](Self::forward).
    fn forward_nag(
        &self,
        x: &Tensor,
        kv: &Tensor,
        kv_mask: Option<&Tensor>,
        nag: Option<&ProjectedNag<'_>>,
        score_budget: Option<usize>,
    ) -> Result<Tensor> {
        use candle_gen::attention::{
            attend_nag, attention_budget_from_usize, AttnInputs, AttnMask, AttnPolicy,
        };
        let Some(nag) = nag else {
            return self.forward(x, kv, kv_mask, score_budget);
        };
        let (b, n, _) = x.dims3()?;
        let (m, negative_rows) = (kv.dim(1)?, nag.caption.dim(1)?);
        let text = Tensor::cat(&[kv, &nag.caption], 1)?;
        let (q, k, v, inner, scale) = self.project(x, &text)?;
        let mask = match (kv_mask, nag.mask.as_ref()) {
            (None, None) => None,
            (positive, negative) => {
                let rows = |mask: Option<&Tensor>, len: usize| -> Result<Tensor> {
                    match mask {
                        Some(mask) => mask.to_dtype(DType::F32),
                        None => Tensor::ones((b, len), DType::F32, x.device()),
                    }
                };
                Some(Tensor::cat(
                    &[&rows(positive, m)?, &rows(negative, negative_rows)?],
                    1,
                )?)
            }
        };
        let bias = mask
            .map(|mask| caption_bias(&mask, b, m + negative_rows))
            .transpose()?;
        let layout = candle_gen::gen_core::nag::NagLayout::cross(n, m, negative_rows)
            .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
        let budget = score_budget.unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        let mut policy = AttnPolicy::dense().with_budget(attention_budget_from_usize(budget));
        policy.scale = candle_gen::gen_core::attention::AttnScale::Explicit(scale as f32);
        let mut inputs = AttnInputs::new(&q, &k, &v).with_nag(candle_gen::gen_core::nag::AttnNag {
            layout: &layout,
            config: nag.config,
        });
        if let Some(bias) = bias.as_ref() {
            inputs = inputs.with_mask(AttnMask::Additive(bias));
        }
        let ctx = attend_nag("sana", inputs, policy).map_err(|err| match err {
            candle_gen::CandleError::Candle(err) => err,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })?;
        let ctx = ctx.permute((0, 2, 1, 3))?.reshape((b, n, inner))?;
        self.to_out.forward(&ctx)
    }

    /// The query from `x` and the keys/values from the caption rows `kv`, as `[B, heads, len, hd]`,
    /// with the inner width and the softmax scale.
    fn project(&self, x: &Tensor, kv: &Tensor) -> Result<(Tensor, Tensor, Tensor, usize, f64)> {
        let (b, n, _) = x.dims3()?;
        let m = kv.dim(1)?;

        let q = self.to_q.forward(x)?;
        let q = match &self.norm_q {
            Some(g) => rms_norm_last(&q, g, self.qk_norm_eps)?,
            None => q,
        };
        let k = self.to_k.forward(kv)?;
        let k = match &self.norm_k {
            Some(g) => rms_norm_last(&k, g, self.qk_norm_eps)?,
            None => k,
        };
        let v = self.to_v.forward(kv)?;
        let inner = q.dim(D::Minus1)?;
        let hd = inner / self.heads;
        let scale = 1.0 / (hd as f64).sqrt();

        // [B,len,inner] → [B,heads,len,hd]
        let split = |a: &Tensor, len: usize| -> Result<Tensor> {
            a.reshape((b, len, self.heads, hd))?
                .permute((0, 2, 1, 3))?
                .contiguous()
        };
        let q = split(&q, n)?; // [B,H,N,hd]
        let k = split(&k, m)?; // [B,H,M,hd]
        let v = split(&v, m)?; // [B,H,M,hd]
        Ok((q, k, v, inner, scale))
    }
}

/// `[B, M]` caption mask (`1.0` real / `0.0` padding) → additive `[B, 1, 1, M]` score bias, with
/// real-token bias 0 and padding bias -1e9.
fn caption_bias(mask: &Tensor, b: usize, m: usize) -> Result<Tensor> {
    let (mask_b, mask_m) = mask.dims2()?;
    if (mask_b, mask_m) != (b, m) {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "SANA caption mask shape [{mask_b}, {mask_m}] != caption shape [{b}, {m}]"
        )));
    }
    mask.to_dtype(DType::F32)?
        .reshape((b, 1, 1, m))?
        .affine(1e9, -1e9)
}

/// The NAG negative caption of a SANA render: the raw caption embedding
/// (`[1 | B, M, caption_channels]`), its padding mask (`[1 | B, M]`), and the resolved controls. The
/// trunk projects and normalizes it exactly like the positive caption.
pub struct SanaNagCaption {
    caption: Tensor,
    mask: Option<Tensor>,
    config: candle_gen::gen_core::NagConfig,
}

impl SanaNagCaption {
    pub fn new(
        caption: Tensor,
        mask: Option<Tensor>,
        config: candle_gen::gen_core::NagConfig,
    ) -> Self {
        Self {
            caption,
            mask,
            config,
        }
    }

    /// The resolved guidance controls.
    pub fn config(&self) -> &candle_gen::gen_core::NagConfig {
        &self.config
    }
}

/// A [`SanaNagCaption`] projected to the cross-attention width, one row per sample.
struct ProjectedNag<'a> {
    caption: Tensor,
    mask: Option<Tensor>,
    config: &'a candle_gen::gen_core::NagConfig,
}

/// `rows` of a per-request tensor for a `batch`: a single row is shared by every sample.
fn batch_rows(rows: &Tensor, batch: usize) -> Result<Tensor> {
    match rows.dim(0)? {
        n if n == batch => Ok(rows.clone()),
        1 => {
            let mut shape = rows.dims().to_vec();
            shape[0] = batch;
            rows.broadcast_as(shape)?.contiguous()
        }
        n => Err(candle_gen::candle_core::Error::Msg(format!(
            "SANA NAG: {n} negative caption rows for a batch of {batch}"
        ))),
    }
}

// ----------------------------------------------------------------------------------------------
// GLUMBConv Mix-FFN (block `ff`: norm_type=None, residual_connection=False) — reuses the spike core.
// ----------------------------------------------------------------------------------------------

struct MixFfn {
    conv_inverted: Conv2d, // 1×1, inner → 2·hidden (+bias)
    conv_depth: Conv2d,    // 3×3 depthwise, 2·hidden → 2·hidden (+bias)
    conv_point: Conv2d,    // 1×1, hidden → inner (no bias)
    hidden: usize,
}

impl MixFfn {
    fn load(w: &Weights, prefix: &str, cfg: &SanaTransformerConfig) -> candle_gen::Result<Self> {
        let inner = cfg.inner_dim() as usize;
        let hidden = (cfg.mlp_ratio * inner as f32) as usize;
        Ok(Self {
            conv_inverted: conv(w, &format!("{prefix}.conv_inverted"), 1, 0, 1, true)?,
            conv_depth: conv(w, &format!("{prefix}.conv_depth"), 1, 1, 2 * hidden, true)?,
            conv_point: conv(w, &format!("{prefix}.conv_point"), 1, 0, 1, false)?,
            hidden,
        })
    }

    /// `grid` is NCHW `[B, inner, H, W]`. Returns NCHW `[B, inner, H, W]`.
    fn forward(&self, grid: &Tensor) -> Result<Tensor> {
        glu_mbconv_core(
            &self.conv_inverted,
            &self.conv_depth,
            &self.conv_point,
            self.hidden,
            grid,
        )
    }
}

// ----------------------------------------------------------------------------------------------
// SanaTransformerBlock.
// ----------------------------------------------------------------------------------------------

struct SanaBlock {
    scale_shift_table: Tensor, // [6, dim]
    attn1: LinearSelfAttn,
    attn2: CrossAttn,
    ff: MixFfn,
    norm_eps: f64,
}

impl SanaBlock {
    /// `edge` marks the first/last block, whose projections the sc-11038 mixed policy keeps on bf16
    /// activation (W4A16) under [`crate::nvfp4_dit::Nvfp4Quant::Mixed`].
    fn load(
        w: &Weights,
        prefix: &str,
        cfg: &SanaTransformerConfig,
        plan: &DitPlan,
        edge: bool,
    ) -> candle_gen::Result<Self> {
        Ok(Self {
            scale_shift_table: w
                .require(&format!("{prefix}.scale_shift_table"))?
                .to_dtype(DType::F32)?,
            attn1: LinearSelfAttn::load(w, &format!("{prefix}.attn1"), cfg, plan, edge)?,
            attn2: CrossAttn::load(w, &format!("{prefix}.attn2"), cfg, plan, edge)?,
            ff: MixFfn::load(w, &format!("{prefix}.ff"), cfg)?,
            norm_eps: cfg.norm_eps as f64,
        })
    }

    /// `hidden` `[B, N, dim]` (N = H·W tokens), `caption` `[B, M, dim]`, `temb` `[B, 6·dim]`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Tensor,
        caption: &Tensor,
        caption_mask: Option<&Tensor>,
        temb: &Tensor,
        h: usize,
        w: usize,
        attention_budget: Option<usize>,
        nag: Option<&ProjectedNag<'_>>,
    ) -> Result<Tensor> {
        let (b, n, dim) = hidden.dims3()?;

        // 1. Modulation: scale_shift_table[None] + temb.reshape(B,6,-1) → chunk(6) along axis 1.
        let ss = self.scale_shift_table.reshape((1, 6, dim))?;
        let modg = ss.broadcast_add(&temb.reshape((b, 6, dim))?)?; // [B,6,dim]
        let chunk = |i: usize| -> Result<Tensor> { modg.narrow(1, i, 1) }; // [B,1,dim]
        let (shift_msa, scale_msa, gate_msa) = (chunk(0)?, chunk(1)?, chunk(2)?);
        let (shift_mlp, scale_mlp, gate_mlp) = (chunk(3)?, chunk(4)?, chunk(5)?);

        // 2. Self linear-attention.
        let norm_h = ln_modulate(hidden, self.norm_eps, &scale_msa, &shift_msa)?;
        let attn_out = self.attn1.forward(&norm_h)?;
        let hidden = (hidden + gate_msa.broadcast_mul(&attn_out)?)?;

        // 3. Cross-attention (no pre-norm in SANA — attn2 reads `hidden` directly).
        let cross =
            self.attn2
                .forward_nag(&hidden, caption, caption_mask, nag, attention_budget)?;
        let hidden = (cross + hidden)?;

        // 4. Mix-FFN. norm2 → modulate → un-flatten to NCHW [B,dim,H,W] → GLUMBConv → flatten → gate.
        let norm_h = ln_modulate(&hidden, self.norm_eps, &scale_mlp, &shift_mlp)?;
        // tokens [B,N,dim] → grid [B,H,W,dim] → NCHW [B,dim,H,W] (candle-native; MLX kept NHWC — same
        // spatial order, so the depthwise conv sees identical neighbourhoods).
        let grid = norm_h
            .reshape((b, h, w, dim))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let ff = self.ff.forward(&grid)?; // [B,dim,H,W]
        let ff = ff.permute((0, 2, 3, 1))?.reshape((b, n, dim))?; // [B,N,dim]
        hidden + gate_mlp.broadcast_mul(&ff)?
    }
}

// ----------------------------------------------------------------------------------------------
// Full trunk.
// ----------------------------------------------------------------------------------------------

/// SANA Linear-DiT trunk (`SanaTransformer2DModel`).
pub struct SanaTransformer {
    cfg: SanaTransformerConfig,
    patch_embed: Conv2d, // proj: in → inner (kernel/stride = patch_size)
    // timestep path (AdaLayerNormSingle.emb + .linear, or — Sprint — the combined
    // timestep+guidance embedder).
    ts_embedder_1: QLinear,
    ts_embedder_2: QLinear,
    time_linear: QLinear, // → 6·inner
    /// Sprint: the extra guidance embedder (`SanaCombinedTimestepGuidanceEmbeddings`). `None` for base.
    guidance_embedder: Option<(QLinear, QLinear)>,
    // caption path
    caption_proj_1: Proj,
    caption_proj_2: Proj,
    caption_norm: Tensor, // RMSNorm weight [inner]
    blocks: Vec<SanaBlock>,
    window_source: Option<WindowSource>,
    scale_shift_table: Tensor, // [2, inner] (output modulated norm)
    proj_out: Proj,
}

struct WindowSource {
    files: Vec<PathBuf>,
    pins: Vec<candle_gen::gen_core::PinnedWeightsFile>,
    digests: Vec<[u8; 32]>,
    device: Device,
    window: usize,
}

fn block_windows(total: usize, window: usize) -> Vec<(usize, usize)> {
    (0..total)
        .step_by(window)
        .map(|first| (first, window.min(total - first)))
        .collect()
}

impl SanaTransformer {
    /// Load the trunk with every projection **dense f32** — the original, byte-unchanged path.
    pub fn from_weights(w: &Weights, cfg: SanaTransformerConfig) -> candle_gen::Result<Self> {
        Self::from_weights_planned(w, cfg, &DitPlan::dense())
    }

    /// Load the trunk under a [`DitPlan`] (sc-11045) — dense f32, or with the q/k/v/out,
    /// `caption_projection` and `proj_out` projections served through the NVFP4 packed-forward path.
    ///
    /// `DitPlan::dense()` is exactly [`Self::from_weights`]. An NVFP4 plan on a non-`sm_120` device (or
    /// a non-cuda build) still loads and runs — each [`Nvfp4Linear`] falls back to dequant→bf16 on its
    /// own — so this entry point is backend-safe; [`Self::nvfp4_report`] reports whether the FP4 cores
    /// were actually lit.
    pub fn from_weights_planned(
        w: &Weights,
        cfg: SanaTransformerConfig,
        plan: &DitPlan,
    ) -> candle_gen::Result<Self> {
        Self::from_weights_planned_inner(w, cfg, plan, None)
    }

    fn from_weights_planned_inner(
        w: &Weights,
        cfg: SanaTransformerConfig,
        plan: &DitPlan,
        window_source: Option<WindowSource>,
    ) -> candle_gen::Result<Self> {
        if let Some(bits) = validate_packed_tier(w, &cfg)? {
            if plan.is_nvfp4() {
                return Err(candle_gen::CandleError::Msg(format!(
                    "SANA Q{bits} MLX-affine tier cannot use the NVFP4 plan: select the packed Q{bits} \
                     route, because NVFP4 is a distinct weight format"
                )));
            }
        }
        // sc-12274: build ONE cuBLASLt handle for this trunk and thread it to every NVFP4 projection
        // via the plan. A handle eagerly allocates a 32 MiB workspace held for life and nothing on it
        // is per-layer, so one per layer meant 163 × 32 MiB ≈ 5.1 GiB of duplicated scratch — invisible
        // to the weights-only SC#6 sum. Skipped for a dense plan, which builds no `Nvfp4Linear`.
        let plan = &match (plan.is_nvfp4(), w.device()) {
            (true, Some(d)) => plan.clone().with_nvfp4_context(Nvfp4Context::new(d)?),
            _ => plan.clone(),
        };
        let p = cfg.patch_size as usize;
        let patch_embed = conv(w, "patch_embed.proj", p, 0, 1, true)?;
        let mut blocks = Vec::with_capacity(if window_source.is_some() {
            0
        } else {
            cfg.num_layers as usize
        });
        let last = cfg.num_layers - 1;
        if window_source.is_none() {
            for i in 0..cfg.num_layers {
                // The spike sc-11038 outlier class includes the FIRST and LAST DiT blocks. sc-11045's real
                // activation capture showed block **1**'s self-attention also measures Dense-outlier on a
                // live Sana-1.6B denoise (min benign fraction 0.969, crush 176×) — the residual stream is
                // still outlier-carrying two blocks in — so the leading edge covers blocks 0 AND 1.
                let edge = i <= 1 || i == last;
                blocks.push(SanaBlock::load(
                    w,
                    &format!("transformer_blocks.{i}"),
                    &cfg,
                    plan,
                    edge,
                )?);
            }
        }
        // The Sprint guidance variant (`SanaCombinedTimestepGuidanceEmbeddings`) drops the `.emb.`
        // nesting AdaLayerNormSingle introduces and adds a parallel `guidance_embedder`.
        let (ts1_key, ts2_key, guidance_embedder) = if cfg.guidance_embeds {
            (
                "time_embed.timestep_embedder.linear_1",
                "time_embed.timestep_embedder.linear_2",
                Some((
                    linear(w, "time_embed.guidance_embedder.linear_1", true)?,
                    linear(w, "time_embed.guidance_embedder.linear_2", true)?,
                )),
            )
        } else {
            (
                "time_embed.emb.timestep_embedder.linear_1",
                "time_embed.emb.timestep_embedder.linear_2",
                None,
            )
        };
        // `caption_projection` is classified by the shared policy on its name alone; `proj_out` is the
        // trunk's final head and states so explicitly (sc-11045 review, MAJOR 1).
        let interior = LayerRole::interior();
        Ok(Self {
            patch_embed,
            ts_embedder_1: linear(w, ts1_key, true)?,
            ts_embedder_2: linear(w, ts2_key, true)?,
            time_linear: linear(w, "time_embed.linear", true)?,
            guidance_embedder,
            caption_proj_1: proj(w, "caption_projection.linear_1", true, plan, interior)?,
            caption_proj_2: proj(w, "caption_projection.linear_2", true, plan, interior)?,
            caption_norm: w.require("caption_norm.weight")?.to_dtype(DType::F32)?,
            blocks,
            window_source,
            scale_shift_table: w.require("scale_shift_table")?.to_dtype(DType::F32)?,
            proj_out: proj(w, "proj_out", true, plan, LayerRole::final_proj())?,
            cfg,
        })
    }

    /// Build a host-backed 20-block trunk. Common projections are resident; each denoise forward
    /// reopens and materializes only the selected consecutive block window.
    pub fn from_files_windowed(
        files: &[PathBuf],
        cfg: SanaTransformerConfig,
        window: usize,
        device: &Device,
    ) -> candle_gen::Result<Self> {
        if window == 0
            || !crate::memory_strategy::TRANSFORMER_WINDOW_SIZES.contains(&(window as u32))
        {
            return Err(candle_gen::CandleError::Msg(format!(
                "unsupported SANA transformer window {window}"
            )));
        }
        let pins = files
            .iter()
            .map(candle_gen::gen_core::PinnedWeightsFile::pin)
            .collect::<candle_gen::gen_core::Result<Vec<_>>>()
            .map_err(candle_gen::CandleError::from)?;
        let digests = pins
            .iter()
            .map(|pin| {
                pin.read_unchanged(candle_gen::gen_core::snapshot_inventory::sha256_file)
                    .map_err(candle_gen::CandleError::from)
            })
            .collect::<candle_gen::Result<Vec<_>>>()?;
        let common = Weights::from_files_filtered(
            files,
            device,
            DType::F32,
            &[
                "patch_embed.",
                "time_embed.",
                "caption_projection.",
                "caption_norm.",
                "scale_shift_table",
                "proj_out.",
            ],
        )?;
        Self::from_weights_planned_inner(
            &common,
            cfg,
            &DitPlan::dense(),
            Some(WindowSource {
                files: files.to_vec(),
                pins,
                digests,
                device: device.clone(),
                window,
            }),
        )
    }

    /// Every quantizable projection in the trunk, in a stable order.
    fn projections(&self) -> impl Iterator<Item = &Proj> {
        self.blocks
            .iter()
            .flat_map(|b| {
                [
                    &b.attn1.to_q,
                    &b.attn1.to_k,
                    &b.attn1.to_v,
                    &b.attn1.to_out,
                    &b.attn2.to_q,
                    &b.attn2.to_k,
                    &b.attn2.to_v,
                    &b.attn2.to_out,
                ]
            })
            .chain([&self.caption_proj_1, &self.caption_proj_2, &self.proj_out])
    }

    /// Model-level NVFP4 accounting (sc-11045): how many projections are quantized, how many actually
    /// light the FP4 tensor cores (the SC#4 gate, observed), and the resident NVFP4 vs dense-bf16
    /// weight footprint (the SC#6 gate). All-zero for a dense trunk.
    pub fn nvfp4_report(&self) -> Nvfp4Report {
        report_over(self.projections())
    }

    #[cfg(test)]
    fn mlx_packed_projection_count(&self) -> usize {
        let timestep = self.ts_embedder_1.is_quantized() as usize
            + self.ts_embedder_2.is_quantized() as usize
            + self.time_linear.is_quantized() as usize;
        let guidance = self
            .guidance_embedder
            .as_ref()
            .map(|(a, b)| a.is_quantized() as usize + b.is_quantized() as usize)
            .unwrap_or_default();
        timestep
            + guidance
            + self.caption_proj_1.is_mlx_packed() as usize
            + self.caption_proj_2.is_mlx_packed() as usize
            + self.proj_out.is_mlx_packed() as usize
            + self
                .blocks
                .iter()
                .flat_map(|block| {
                    [
                        &block.attn1.to_q,
                        &block.attn1.to_k,
                        &block.attn1.to_v,
                        &block.attn1.to_out,
                        &block.attn2.to_q,
                        &block.attn2.to_k,
                        &block.attn2.to_v,
                        &block.attn2.to_out,
                    ]
                })
                .filter(|projection| projection.is_mlx_packed())
                .count()
    }

    /// Forward one denoise step.
    ///
    /// * `latent_nchw` — `[B, in_channels, H, W]` (channels-first, diffusers-native).
    /// * `caption` — `[B, M, caption_channels]` caption embedding (M = 300 for SANA-1.6B).
    /// * `timestep` — `[B]` scalar timestep(s).
    ///
    /// Returns the noise prediction `[B, out_channels, H, W]` (channels-first), where
    /// `out_channels == 32` matches the DC-AE f32c32 latent so the output feeds
    /// [`crate::dc_ae::DcAeDecoder::decode`] directly.
    pub fn forward(
        &self,
        latent_nchw: &Tensor,
        caption: &Tensor,
        timestep: &Tensor,
    ) -> Result<Tensor> {
        self.forward_with_guidance_mask_memory(
            latent_nchw,
            caption,
            timestep,
            None,
            None,
            None,
            None,
        )
    }

    /// [`Self::forward`] with an optional **embedded guidance scalar** (SANA-Sprint).
    ///
    /// * `guidance` — `[B]` the CFG-free guidance scalar (already multiplied by `guidance_embeds_scale`
    ///   by the caller). `Some` only for a Sprint-config trunk (`guidance_embeds = true`); `None` runs
    ///   the base AdaLN-single path. Sprint feeds the scale as an embedded conditioning input — it is
    ///   NOT classifier-free guidance (no uncond forward).
    pub fn forward_with_guidance(
        &self,
        latent_nchw: &Tensor,
        caption: &Tensor,
        timestep: &Tensor,
        guidance: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_guidance_mask_memory(
            latent_nchw,
            caption,
            timestep,
            guidance,
            None,
            None,
            None,
        )
    }

    /// Backward-compatible mask-free memory-aware entrypoint. SANA production routes call
    /// [`Self::forward_with_guidance_mask_memory`] with their gathered caption masks; PiD-style and
    /// low-level callers that intentionally omit one retain the prior behavior here.
    pub fn forward_with_guidance_memory(
        &self,
        latent_nchw: &Tensor,
        caption: &Tensor,
        timestep: &Tensor,
        guidance: Option<&Tensor>,
        attention_budget: Option<usize>,
    ) -> Result<Tensor> {
        self.forward_with_guidance_mask_memory(
            latent_nchw,
            caption,
            timestep,
            guidance,
            None,
            attention_budget,
            None,
        )
    }

    /// [`Self::forward_with_guidance_memory`] with the diffusers SANA caption padding mask and, when
    /// `nag` is set, the NAG negative caption every block's cross-attention is guided against.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_guidance_mask_memory(
        &self,
        latent_nchw: &Tensor,
        caption: &Tensor,
        timestep: &Tensor,
        guidance: Option<&Tensor>,
        caption_mask: Option<&Tensor>,
        attention_budget: Option<usize>,
        nag: Option<&SanaNagCaption>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let dim = cfg.inner_dim() as usize;
        let (b, _c, height, width) = latent_nchw.dims4()?;
        let p = cfg.patch_size as usize;
        let (ph, pw) = (height / p, width / p);
        let n = ph * pw;

        // 1. Patch embed (NCHW, candle-native). [B,C,H,W] → conv → [B,dim,ph,pw] → tokens [B,N,dim].
        let x = self
            .patch_embed
            .forward(&latent_nchw.to_dtype(DType::F32)?)?; // [B,dim,ph,pw]
        let mut hidden = x.reshape((b, dim, n))?.transpose(1, 2)?.contiguous()?; // [B,N,dim]

        // 2. Timestep embedding → embedded_timestep emb [B,dim] and modulation temb [B,6·dim].
        let ts_proj = timestep_sincos(timestep, 256, 10_000.0, 0.0)?; // [B,256]
        let timesteps_emb = self
            .ts_embedder_2
            .forward(&silu(&self.ts_embedder_1.forward(&ts_proj)?)?)?; // [B,dim]
        let emb = match (&self.guidance_embedder, guidance) {
            (Some((g1, g2)), Some(g)) => {
                // Sprint: conditioning = timesteps_emb + guidance_emb (the guidance scalar through the
                // same sincos(256) projection + a parallel MLP), exactly as diffusers
                // `SanaCombinedTimestepGuidanceEmbeddings`.
                let g_proj = timestep_sincos(g, 256, 10_000.0, 0.0)?;
                let guidance_emb = g2.forward(&silu(&g1.forward(&g_proj)?)?)?;
                (timesteps_emb + guidance_emb)?
            }
            _ => timesteps_emb,
        };
        let temb = self.time_linear.forward(&silu(&emb)?)?; // [B,6·dim]

        // 3. Caption projection + RMSNorm (and the same for a NAG negative caption).
        let caption = self.project_caption(caption)?;
        let nag = nag
            .map(|nag| -> Result<ProjectedNag<'_>> {
                Ok(ProjectedNag {
                    caption: batch_rows(&self.project_caption(&nag.caption)?, b)?,
                    mask: nag.mask.as_ref().map(|m| batch_rows(m, b)).transpose()?,
                    config: &nag.config,
                })
            })
            .transpose()?;

        // 4. Transformer blocks.
        if let Some(source) = &self.window_source {
            let total = cfg.num_layers as usize;
            for (first, count) in block_windows(total, source.window) {
                for (pin, digest) in source.pins.iter().zip(&source.digests) {
                    pin.ensure_unchanged()
                        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                    let current = pin
                        .read_unchanged(candle_gen::gen_core::snapshot_inventory::sha256_file)
                        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                    if current != *digest {
                        return Err(candle_gen::candle_core::Error::Msg(format!(
                            "SANA transformer source changed before lazy window load: {}",
                            pin.loader_path().display()
                        )));
                    }
                }
                let prefixes = (first..first + count)
                    .map(|index| format!("transformer_blocks.{index}."))
                    .collect::<Vec<_>>();
                let refs = prefixes.iter().map(String::as_str).collect::<Vec<_>>();
                let weights =
                    Weights::from_files_filtered(&source.files, &source.device, DType::F32, &refs)
                        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                for index in first..first + count {
                    let edge = index <= 1 || index + 1 == total;
                    let block = SanaBlock::load(
                        &weights,
                        &format!("transformer_blocks.{index}"),
                        cfg,
                        &DitPlan::dense(),
                        edge,
                    )
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                    hidden = block.forward(
                        &hidden,
                        &caption,
                        caption_mask,
                        &temb,
                        ph,
                        pw,
                        attention_budget,
                        nag.as_ref(),
                    )?;
                }
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(source.device.clone()),
                )
                .map_err(|err| match err {
                    candle_gen::CandleError::Candle(ce) => ce,
                    other => candle_gen::candle_core::Error::Msg(other.to_string()),
                })?;
            }
        } else {
            for block in &self.blocks {
                hidden = block.forward(
                    &hidden,
                    &caption,
                    caption_mask,
                    &temb,
                    ph,
                    pw,
                    attention_budget,
                    nag.as_ref(),
                )?;
            }
        }

        // 5. Output: SanaModulatedNorm(embedded_timestep) → proj_out → unpatchify.
        let ss = self.scale_shift_table.reshape((1, 2, dim))?;
        let modg = ss.broadcast_add(&emb.reshape((b, 1, dim))?)?; // [B,2,dim]
        let shift = modg.narrow(1, 0, 1)?; // [B,1,dim]
        let scale = modg.narrow(1, 1, 1)?; // [B,1,dim]
        let hidden = ln_modulate(&hidden, cfg.norm_eps as f64, &scale, &shift)?;

        let out = self.proj_out.forward(&hidden)?; // [B,N, p·p·out_channels]
                                                   // unpatchify: [B,ph,pw,p,p,oc] → permute(0,5,1,3,2,4) → [B,oc,ph·p,pw·p].
        let oc = cfg.out_channels as usize;
        out.reshape((b, ph, pw, p, p, oc))?
            .permute((0, 5, 1, 3, 2, 4))?
            .reshape((b, oc, ph * p, pw * p))
    }

    pub fn config(&self) -> &SanaTransformerConfig {
        &self.cfg
    }

    /// `caption_projection` (Linear → GELU-tanh → Linear) then the caption RMSNorm.
    fn project_caption(&self, caption: &Tensor) -> Result<Tensor> {
        let cap = self.caption_proj_1.forward(caption)?;
        let cap = self.caption_proj_2.forward(&cap.gelu()?)?; // GELU(approximate="tanh")
        rms_norm_last(&cap, &self.caption_norm, self.cfg.caption_norm_eps as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4_dit::{ActProbe, Nvfp4Quant};
    use candle_gen::candle_core::Device;
    use std::collections::HashMap;

    /// Deterministic pseudo-random fill (LCG) — reproducible on any backend, no rand dep. Matches the
    /// convention of the DC-AE spike's tests.
    fn det(shape: &[usize], seed: u64, dev: &Device) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
            v.push(u as f32);
        }
        Tensor::from_vec(v, shape, dev).unwrap()
    }

    #[test]
    fn timestep_sincos_matches_reference() {
        // Independent hand computation of diffusers `Timesteps(256, flip_sin_to_cos=True,
        // downscale_freq_shift=0)`: freq[i] = exp(-ln(10000)·i/128), emb = [cos(t·freq) | sin(t·freq)].
        let dev = Device::Cpu;
        let t_val = 0.6f32;
        let t = Tensor::from_vec(vec![t_val], (1,), &dev).unwrap();
        let dim = 256usize;
        let got = timestep_sincos(&t, dim, 10_000.0, 0.0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let half = dim / 2;
        let neg_log = -(10_000f32.ln());
        let mut want = vec![0f32; dim];
        for i in 0..half {
            let freq = (neg_log * i as f32 / half as f32).exp();
            want[i] = (t_val * freq).cos();
            want[half + i] = (t_val * freq).sin();
        }
        let max_d = got
            .iter()
            .zip(want.iter())
            .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
        assert!(max_d < 1e-6, "timestep_sincos mismatch; max|Δ|={max_d}");
    }

    // -- synthetic weight-map builder (covers every key the base trunk's `from_weights` requires) ---

    struct Emit<'a> {
        map: HashMap<String, Tensor>,
        seed: u64,
        dev: &'a Device,
    }
    impl<'a> Emit<'a> {
        fn new(dev: &'a Device) -> Self {
            Self {
                map: HashMap::new(),
                seed: 1,
                dev,
            }
        }
        fn t(&mut self, shape: &[usize], key: String) {
            self.seed += 1;
            // scale down so a deep stack of matmuls stays in a sane range (finiteness smoke, not parity)
            let base = det(shape, self.seed, self.dev);
            self.map.insert(key, base.affine(0.2, 0.0).unwrap());
        }
        fn linear(&mut self, p: &str, out: usize, inn: usize, bias: bool) {
            self.t(&[out, inn], format!("{p}.weight"));
            if bias {
                self.t(&[out], format!("{p}.bias"));
            }
        }
        fn conv(&mut self, p: &str, o: usize, i_over_g: usize, k: usize, bias: bool) {
            self.t(&[o, i_over_g, k, k], format!("{p}.weight"));
            if bias {
                self.t(&[o], format!("{p}.bias"));
            }
        }
    }

    /// Build a synthetic (deterministic) weight map covering every key the BASE trunk requires for
    /// `cfg`, then load it through the real [`Weights`] path.
    fn synthetic_trunk_map(cfg: &SanaTransformerConfig, dev: &Device) -> HashMap<String, Tensor> {
        let inner = cfg.inner_dim() as usize;
        let cross_inner = (cfg.num_cross_attention_heads * cfg.cross_attention_head_dim) as usize;
        let p = cfg.patch_size as usize;
        let hidden = (cfg.mlp_ratio * inner as f32) as usize;
        let oc = cfg.out_channels as usize;
        let mut e = Emit::new(dev);

        e.conv("patch_embed.proj", inner, cfg.in_channels as usize, p, true);
        let (ts1, ts2) = if cfg.guidance_embeds {
            (
                "time_embed.timestep_embedder.linear_1",
                "time_embed.timestep_embedder.linear_2",
            )
        } else {
            (
                "time_embed.emb.timestep_embedder.linear_1",
                "time_embed.emb.timestep_embedder.linear_2",
            )
        };
        e.linear(ts1, inner, 256, true);
        e.linear(ts2, inner, inner, true);
        if cfg.guidance_embeds {
            e.linear("time_embed.guidance_embedder.linear_1", inner, 256, true);
            e.linear("time_embed.guidance_embedder.linear_2", inner, inner, true);
        }
        e.linear("time_embed.linear", 6 * inner, inner, true);
        e.linear(
            "caption_projection.linear_1",
            inner,
            cfg.caption_channels as usize,
            true,
        );
        e.linear("caption_projection.linear_2", inner, inner, true);
        e.t(&[inner], "caption_norm.weight".to_string());
        e.t(&[2, inner], "scale_shift_table".to_string());
        e.linear("proj_out", p * p * oc, inner, true);

        for i in 0..cfg.num_layers {
            let bp = format!("transformer_blocks.{i}");
            e.t(&[6, inner], format!("{bp}.scale_shift_table"));
            // attn1 (linear self-attn): q/k/v no bias, to_out.0 bias.
            e.linear(&format!("{bp}.attn1.to_q"), inner, inner, false);
            e.linear(&format!("{bp}.attn1.to_k"), inner, inner, false);
            e.linear(&format!("{bp}.attn1.to_v"), inner, inner, false);
            e.linear(&format!("{bp}.attn1.to_out.0"), inner, inner, true);
            // attn2 (cross): all bias; KV projected from the caption (dim = inner).
            e.linear(&format!("{bp}.attn2.to_q"), cross_inner, inner, true);
            e.linear(&format!("{bp}.attn2.to_k"), cross_inner, inner, true);
            e.linear(&format!("{bp}.attn2.to_v"), cross_inner, inner, true);
            e.linear(&format!("{bp}.attn2.to_out.0"), inner, cross_inner, true);
            if cfg.qk_norm {
                e.t(&[inner], format!("{bp}.attn1.norm_q.weight"));
                e.t(&[inner], format!("{bp}.attn1.norm_k.weight"));
                e.t(&[cross_inner], format!("{bp}.attn2.norm_q.weight"));
                e.t(&[cross_inner], format!("{bp}.attn2.norm_k.weight"));
            }
            // ff (GLUMBConv Mix-FFN): conv_inverted 1×1 → 2·hidden, conv_depth 3×3 depthwise,
            // conv_point 1×1 hidden → inner (no bias).
            e.conv(
                &format!("{bp}.ff.conv_inverted"),
                2 * hidden,
                inner,
                1,
                true,
            );
            e.conv(&format!("{bp}.ff.conv_depth"), 2 * hidden, 1, 3, true);
            e.conv(&format!("{bp}.ff.conv_point"), inner, hidden, 1, false);
        }
        e.map
    }

    fn synthetic_trunk_weights(cfg: &SanaTransformerConfig, dev: &Device) -> Weights {
        Weights::from_map(synthetic_trunk_map(cfg, dev))
    }

    fn packed_trunk_weights(cfg: &SanaTransformerConfig, bits: usize, dev: &Device) -> Weights {
        let mut map = synthetic_trunk_map(cfg, dev);
        for (base, _) in packed_linear_bases(cfg) {
            let weight = map
                .remove(&format!("{base}.weight"))
                .expect("synthetic packed projection weight");
            let (wq, scales, biases) =
                candle_gen::quant::pack_mlx_affine(&weight, bits, MLX_PACKED_GROUP)
                    .expect("pack synthetic affine triple");
            map.insert(format!("{base}.weight"), wq);
            map.insert(format!("{base}.scales"), scales);
            map.insert(format!("{base}.biases"), biases);
        }
        Weights::from_map(map)
    }

    fn small_cfg() -> SanaTransformerConfig {
        SanaTransformerConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 8, // inner = 16
            num_layers: 2,
            num_cross_attention_heads: 2,
            cross_attention_head_dim: 8, // cross inner = 16
            caption_channels: 6,
            mlp_ratio: 2.5,
            patch_size: 1,
            norm_eps: 1e-6,
            caption_norm_eps: 1e-5,
            attn_qk_norm_eps: 1e-5,
            attn_eps: 1e-15,
            guidance_embeds: false,
            guidance_embeds_scale: 0.1,
            qk_norm: false,
            stored_widths: None,
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn trunk_forward_shape_finite_cpu() {
        // A random-weight forward through every trunk primitive (patch embed → ReLU linear self-attn →
        // cross-attn → GLUMBConv Mix-FFN → adaLN-single → output modnorm → unpatchify): finite, right
        // shape, non-degenerate. The CPU analogue of the GPU SANA-res smoke. (Real numeric parity lives
        // in tests/transformer_parity.rs against the committed diffusers golden.)
        let dev = Device::Cpu;
        let cfg = small_cfg();
        let w = synthetic_trunk_weights(&cfg, &dev);
        let model = SanaTransformer::from_weights(&w, cfg.clone()).unwrap();

        let (h, wd) = (4usize, 4usize);
        let latent = det(&[1, cfg.in_channels as usize, h, wd], 101, &dev);
        let caption = det(&[1, 3, cfg.caption_channels as usize], 202, &dev);
        let timestep = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();

        let out = model.forward(&latent, &caption, &timestep).unwrap();
        assert_eq!(out.dims(), &[1, cfg.out_channels as usize, h, wd]);
        let flat = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            flat.iter().all(|v| v.is_finite()),
            "non-finite trunk forward"
        );
        let (lo, hi) = flat
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(
            hi - lo > 1e-5,
            "trunk output is constant — graph degenerate: [{lo}, {hi}]"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::trunk_forward_shape_finite_cpu"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn bounded_caption_cross_attention_preserves_the_full_row_domain() {
        let dev = Device::Cpu;
        let cfg = small_cfg();
        let model =
            SanaTransformer::from_weights(&synthetic_trunk_weights(&cfg, &dev), cfg.clone())
                .unwrap();
        let latent = det(&[1, cfg.in_channels as usize, 4, 4], 101, &dev);
        let caption = det(&[1, 3, cfg.caption_channels as usize], 202, &dev);
        let timestep = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();
        let full = model
            .forward(&latent, &caption, &timestep)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let chunked = model
            .forward_with_guidance_memory(&latent, &caption, &timestep, None, Some(12))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(full.len(), chunked.len());
        let max_error = full
            .iter()
            .zip(&chunked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_error < 1e-5,
            "query-row chunking changed caption attention by {max_error}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::bounded_caption_cross_attention_preserves_the_full_row_domain");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn caption_mask_excludes_padding_keys_for_full_and_chunked_attention() {
        let dev = Device::Cpu;
        let cfg = small_cfg();
        let model =
            SanaTransformer::from_weights(&synthetic_trunk_weights(&cfg, &dev), cfg.clone())
                .unwrap();
        let latent = det(&[1, cfg.in_channels as usize, 4, 4], 101, &dev);
        let caption = det(&[1, 3, cfg.caption_channels as usize], 202, &dev);
        let mut changed = caption.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for value in &mut changed[cfg.caption_channels as usize..] {
            *value += 25.0;
        }
        let changed =
            Tensor::from_vec(changed, (1, 3, cfg.caption_channels as usize), &dev).unwrap();
        let mask = Tensor::from_vec(vec![1.0f32, 0.0, 0.0], (1, 3), &dev).unwrap();
        let timestep = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();

        let run = |caption: &Tensor, budget| {
            model
                .forward_with_guidance_mask_memory(
                    &latent,
                    caption,
                    &timestep,
                    None,
                    Some(&mask),
                    budget,
                    None,
                )
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let masked = run(&caption, None);
        let masked_changed = run(&changed, None);
        let masked_chunked = run(&changed, Some(12));
        let unmasked_changed = model
            .forward(&latent, &changed, &timestep)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_error = |left: &[f32], right: &[f32]| {
            left.iter()
                .zip(right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        };

        assert!(
            max_error(&masked, &masked_changed) < 1e-5,
            "masked padding embeddings must not affect cross-attention"
        );
        assert!(
            max_error(&masked, &masked_chunked) < 1e-5,
            "query chunking must preserve the same caption mask"
        );
        assert!(
            max_error(&masked, &unmasked_changed) > 1e-4,
            "dropping the mask must be mutation-observable"
        );

        let wrong = Tensor::ones((1, 2), DType::F32, &dev).unwrap();
        let error = model
            .forward_with_guidance_mask_memory(
                &latent,
                &caption,
                &timestep,
                None,
                Some(&wrong),
                None,
                None,
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("caption mask shape"),
            "unexpected error: {error}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::caption_mask_excludes_padding_keys_for_full_and_chunked_attention");
    }

    #[test]
    fn every_published_window_visits_the_real_twenty_block_stack_once_in_order() {
        for window in crate::memory_strategy::TRANSFORMER_WINDOW_SIZES {
            let ranges = block_windows(
                crate::memory_strategy::TRANSFORMER_BLOCKS as usize,
                *window as usize,
            );
            assert_eq!(ranges.first(), Some(&(0, (*window as usize).min(20))));
            let visited = ranges
                .iter()
                .flat_map(|(first, count)| *first..*first + *count)
                .collect::<Vec<_>>();
            assert_eq!(visited, (0..20).collect::<Vec<_>>());
            let (last, count) = ranges.last().copied().unwrap();
            assert_eq!(last + count, 20);
        }
    }

    /// NVFP4-eligible small config: `inner = 64` (K % 32 == 0, N % 16 == 0 — the cuBLASLt FP4 shape
    /// gate), 3 blocks so block 1 is a non-edge block the mixed policy sends to W4A4.
    fn nvfp4_eligible_cfg() -> SanaTransformerConfig {
        SanaTransformerConfig {
            num_attention_heads: 8,
            attention_head_dim: 8, // inner = 64
            num_layers: 3,
            num_cross_attention_heads: 8,
            cross_attention_head_dim: 8, // cross inner = 64
            caption_channels: 64,
            ..small_cfg()
        }
    }

    #[test]
    fn hosted_mlx_q4_and_q8_base_and_sprint_trunks_load_packed_without_dense_fallback() {
        // All linear in-dimensions are group-64 aligned, matching the published SANA/Sprint tier
        // schema. Both fixtures replace every exact converter target with MLX U32 affine parts.
        let dev = Device::Cpu;
        let base = nvfp4_eligible_cfg();
        let sprint = SanaTransformerConfig {
            guidance_embeds: true,
            qk_norm: true,
            ..base.clone()
        };
        for (variant, cfg) in [("base", base), ("sprint", sprint)] {
            let expected = packed_linear_bases(&cfg).len();
            for bits in [4, 8] {
                let weights = packed_trunk_weights(&cfg, bits, &dev);
                assert_eq!(validate_packed_tier(&weights, &cfg).unwrap(), Some(bits));
                let trunk =
                    SanaTransformer::from_weights(&weights, cfg.clone()).unwrap_or_else(|error| {
                        panic!("{variant} Q{bits} packed trunk must load: {error}")
                    });
                assert_eq!(
                    trunk.mlx_packed_projection_count(),
                    expected,
                    "{variant} Q{bits} tier must not silently retain a dense DiT projection"
                );
            }
        }
    }

    /// SW-7285: a Candle-native GGML SANA trunk (every converter target stored as GGML blocks, no
    /// affine parts) is the packed tier of its block width — never mistaken for a dense checkpoint —
    /// and a both-forms projection is refused. Validation only; no trunk is built.
    #[test]
    fn stored_ggml_trunk_validates_as_the_packed_tier_of_its_block_width() {
        let dev = Device::Cpu;
        let cfg = nvfp4_eligible_cfg();
        for bits in [4usize, 8] {
            let mut map = synthetic_trunk_map(&cfg, &dev);
            for (base, _) in packed_linear_bases(&cfg) {
                let weight = map.remove(&format!("{base}.weight")).unwrap();
                let (wq, s, b) =
                    candle_gen::quant::pack_mlx_affine(&weight, bits, MLX_PACKED_GROUP).unwrap();
                let qt = candle_gen::quant::repack_packed_weight_uncached(
                    &wq,
                    &s,
                    &b,
                    MLX_PACKED_GROUP,
                    &dev,
                )
                .unwrap();
                map.insert(
                    format!("{base}.weight"),
                    candle_gen::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap(),
                );
            }
            assert_eq!(
                validate_packed_tier(&Weights::from_map(map.clone()), &cfg).unwrap(),
                Some(bits)
            );
            let (base, _) = packed_linear_bases(&cfg).into_iter().next().unwrap();
            map.insert(
                format!("{base}.scales"),
                Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            );
            let error = validate_packed_tier(&Weights::from_map(map), &cfg)
                .unwrap_err()
                .to_string();
            assert!(error.contains("never both"), "{error}");
        }

        // SW-7285 review: one Q8_0 projection a q4 marker declares as a `--keep-q8` override is
        // the q4 tier; undeclared (a mixed trunk) or miscounted it is refused.
        let mut map = synthetic_trunk_map(&cfg, &dev);
        let bases = packed_linear_bases(&cfg);
        let kept = bases[0].0.clone();
        for (i, (base, _)) in bases.iter().enumerate() {
            let weight = map.remove(&format!("{base}.weight")).unwrap();
            let bits = if i == 0 { 8 } else { 4 };
            let (wq, s, b) =
                candle_gen::quant::pack_mlx_affine(&weight, bits, MLX_PACKED_GROUP).unwrap();
            let qt = candle_gen::quant::repack_packed_weight_uncached(
                &wq,
                &s,
                &b,
                MLX_PACKED_GROUP,
                &dev,
            )
            .unwrap();
            map.insert(
                format!("{base}.weight"),
                candle_gen::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap(),
            );
        }
        let w = Weights::from_map(map);
        assert!(
            validate_packed_tier(&w, &cfg).is_err(),
            "undeclared mixed widths"
        );
        let declared = |count: usize| SanaTransformerConfig {
            stored_widths: Some(
                candle_gen::quant::stored_ggml::StoredGgmlWidths::new(
                    4,
                    vec![
                        candle_gen::gen_core::stored_ggml::StoredGgmlOverride::parse(
                            &format!("^{}$", kept.replace('.', r"\.")),
                            8,
                            count,
                        )
                        .unwrap(),
                    ],
                )
                .unwrap(),
            ),
            ..cfg.clone()
        };
        assert_eq!(validate_packed_tier(&w, &declared(1)).unwrap(), Some(4));
        assert!(validate_packed_tier(&w, &declared(2)).is_err());
    }

    #[test]
    fn partial_packed_trunk_fails_loudly_instead_of_falling_back_to_dense() {
        let dev = Device::Cpu;
        let cfg = nvfp4_eligible_cfg();
        let mut map = synthetic_trunk_map(&cfg, &dev);
        let base = "caption_projection.linear_1";
        let weight = map.remove(&format!("{base}.weight")).unwrap();
        let (wq, scales, _) =
            candle_gen::quant::pack_mlx_affine(&weight, 4, MLX_PACKED_GROUP).unwrap();
        map.insert(format!("{base}.weight"), wq);
        map.insert(format!("{base}.scales"), scales);
        let error = SanaTransformer::from_weights(&Weights::from_map(map), cfg)
            .err()
            .expect("partial packed tier must fail")
            .to_string();
        assert!(error.contains("packed tier is incomplete"), "got: {error}");
    }

    #[test]
    fn u32_trunk_codes_without_any_sidecars_fail_loudly() {
        let dev = Device::Cpu;
        let cfg = nvfp4_eligible_cfg();
        let mut map = synthetic_trunk_map(&cfg, &dev);
        let base = "caption_projection.linear_1";
        let weight = map.remove(&format!("{base}.weight")).unwrap();
        let (wq, _, _) = candle_gen::quant::pack_mlx_affine(&weight, 4, MLX_PACKED_GROUP).unwrap();
        map.insert(format!("{base}.weight"), wq);
        let error = SanaTransformer::from_weights(&Weights::from_map(map), cfg)
            .err()
            .expect("orphaned U32 codes must not reach a dense linear")
            .to_string();
        assert!(error.contains("packed tier is incomplete"), "got: {error}");
    }

    /// **SC#4 Blackwell-only gate, observed at model level (sc-11045).** An `nvfp4` trunk loaded on a
    /// non-`sm_120` device (here CPU) must still load and forward — every projection transparently
    /// serving the dequant→bf16 fallback, with **zero** FP4 tensor-core layers lit. This is the
    /// negative half of the capability gate and runs on the CPU lane (no CUDA required); the positive
    /// half (`fp4_lit > 0` on real sm_120) is asserted by `tests/nvfp4_sana_dit_gpu.rs`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn nvfp4_plan_falls_back_cleanly_off_blackwell() {
        let dev = Device::Cpu;
        let cfg = nvfp4_eligible_cfg();
        let w = synthetic_trunk_weights(&cfg, &dev);
        let model = SanaTransformer::from_weights_planned(
            &w,
            cfg.clone(),
            &DitPlan::nvfp4(Nvfp4Quant::Mixed),
        )
        .expect("an NVFP4 plan must load on a non-Blackwell device");

        let report = model.nvfp4_report();
        // Every eligible projection is quantized: 3 blocks × 8 + caption_proj_1/2 + proj_out.
        assert_eq!(report.n_quantized, 3 * 8 + 3);
        // ...but NONE lights the FP4 cores off sm_120 — the SC#4 gate.
        assert_eq!(
            report.fp4_lit, 0,
            "no FP4 tensor-core layer may be lit on a non-sm_120 device"
        );
        assert_eq!(report.dequant_bf16, report.n_quantized);

        // What fallback ACTUALLY costs in VRAM: nothing is packed on-device, and every projection
        // holds a full dense bf16 dequant. So the resident footprint is the bf16 one — 1.0×, NOT the
        // ~0.28× NVFP4 ratio.
        //
        // This assertion used to read `footprint_ratio() < 0.35` with the comment "the weights are
        // still carried at the NVFP4 footprint even in fallback". That comment was false for device
        // residency, and the assertion was vacuous: `footprint_ratio()` divided the *host* packed
        // container by bf16, which is regime-independent by construction and could not fail. Both are
        // fixed by the regime-aware report (sc-11045 review, MAJOR 3 / MINOR 6) — and this now
        // genuinely CAN fail: were `footprint_ratio()` still regime-blind it would return ~0.28 here
        // and trip the lower bound below.
        assert_eq!(
            report.resident_fp4_bytes, 0,
            "no FP4 bytes may be resident off sm_120 — nothing was staged to the packed path"
        );
        assert_eq!(
            report.dequant_bf16_bytes, report.bf16_bytes,
            "every fallback projection holds a full dense bf16 weight resident"
        );
        assert!(
            report.footprint_ratio() >= 0.99,
            "fallback resident footprint ratio {:.4} must be ~1.0 (dense bf16 resident) — a value \
             near 0.28 would mean the report is still counting the host packed container instead of \
             what the run actually holds in VRAM",
            report.footprint_ratio()
        );
        // The *format* is still ~4.5 bits/weight — that claim is about the packed container and stays
        // true in fallback. It is simply not a claim about residency.
        assert!(
            report.packed_footprint_ratio() < 0.35,
            "packed NVFP4 format ratio {:.4} should stay ~0.28",
            report.packed_footprint_ratio()
        );

        // And it still produces a finite, correctly-shaped, non-degenerate forward.
        let (h, wd) = (4usize, 4usize);
        let latent = det(&[1, cfg.in_channels as usize, h, wd], 101, &dev);
        let caption = det(&[1, 3, cfg.caption_channels as usize], 202, &dev);
        let timestep = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();
        let out = model.forward(&latent, &caption, &timestep).unwrap();
        assert_eq!(out.dims(), &[1, cfg.out_channels as usize, h, wd]);
        let flat = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            flat.iter().all(|v| v.is_finite()),
            "non-finite NVFP4-fallback trunk forward"
        );
        let (lo, hi) = flat
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(
            hi - lo > 1e-5,
            "NVFP4-fallback trunk output constant: [{lo}, {hi}]"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nvfp4_plan_falls_back_cleanly_off_blackwell");
    }

    /// The activation probe records one measurement per quantizable projection per forward, stamped
    /// with the step the caller set — the mechanism the sc-11045 residual gate reads on a real denoise.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn nvfp4_act_probe_records_every_projection_per_step() {
        use std::sync::Arc;
        let dev = Device::Cpu;
        let cfg = nvfp4_eligible_cfg();
        let w = synthetic_trunk_weights(&cfg, &dev);
        let probe = Arc::new(ActProbe::new());
        // Probe the DENSE trunk — the unperturbed activations the gate wants.
        let model = SanaTransformer::from_weights_planned(
            &w,
            cfg.clone(),
            &DitPlan::dense().with_probe(probe.clone()),
        )
        .unwrap();

        let latent = det(&[1, cfg.in_channels as usize, 4, 4], 101, &dev);
        let caption = det(&[1, 3, cfg.caption_channels as usize], 202, &dev);
        for step in 0..2 {
            probe.set_step(step);
            let t = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();
            model.forward(&latent, &caption, &t).unwrap();
        }
        let records = probe.records();
        let per_step = 3 * 8 + 3;
        assert_eq!(
            records.len(),
            per_step * 2,
            "one record per projection per step"
        );
        assert_eq!(records.iter().filter(|r| r.step == 0).count(), per_step);
        assert_eq!(records.iter().filter(|r| r.step == 1).count(), per_step);
        // Summaries aggregate to one row per layer across both steps.
        let summary = crate::nvfp4_dit::summarize(&records);
        assert_eq!(summary.len(), per_step);
        assert!(summary.iter().all(|s| s.steps == 2));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nvfp4_act_probe_records_every_projection_per_step");
    }

    /// **GPU full-trunk forward at SANA-1.6B config and latent resolution** (32×32 latent = 1024px).
    /// Builds the FULL `sana_1600m` trunk (20 blocks, inner 2240 — real ~1.6B-param footprint) with
    /// synthetic weights on CUDA sm_120, forwards a `[1,32,32,32]` latent + `[1,300,2304]` caption,
    /// and asserts finite / correct shape / non-degenerate while reporting peak VRAM. cuda-gated;
    /// needs `--release` (and an idle GPU for a clean baseline).
    ///
    /// Run:
    ///   cargo test -p candle-gen-sana --lib --features cuda --release -- --ignored --nocapture \
    ///       gpu_trunk_forward_sana1600m
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU SANA-1.6B full-trunk forward — run on CUDA sm_120 with --release"]
    fn gpu_trunk_forward_sana1600m() {
        use candle_gen::testkit::VramProbe;
        let dev = Device::new_cuda(0).expect("cuda device");
        let cfg = SanaTransformerConfig::sana_1600m();

        let mut probe = VramProbe::start_rendered();
        let load = probe.phase();
        let w = synthetic_trunk_weights(&cfg, &dev);
        let model = SanaTransformer::from_weights(&w, cfg.clone()).unwrap();
        probe.end_load(load);

        let latent = det(&[1, cfg.in_channels as usize, 32, 32], 7, &dev);
        let caption = det(&[1, 300, cfg.caption_channels as usize], 8, &dev);
        let timestep = Tensor::from_vec(vec![0.6f32], (1,), &dev).unwrap();

        let run = probe.phase();
        let out = model.forward(&latent, &caption, &timestep).unwrap();
        let _ = out.sum_all().unwrap().to_scalar::<f32>().unwrap(); // force eval
        probe.end_gen(run);

        assert_eq!(out.dims(), &[1, cfg.out_channels as usize, 32, 32]);
        let flat = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            flat.iter().all(|v| v.is_finite()),
            "non-finite SANA-res trunk forward"
        );
        let (lo, hi) = flat
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(
            hi - lo > 1e-4,
            "degenerate SANA-res trunk output: [{lo}, {hi}]"
        );
        let report = probe.report().assert_trustworthy(1.0);
        println!(
            "SANA-1.6B f32 32² trunk forward OK on physical GPU {}: range=[{lo:.4}, {hi:.4}]  VRAM: {report}",
            candle_gen::testkit::probe_gpu()
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::gpu_trunk_forward_sana1600m"
        );
    }

    /// `alpha = 1` and a `tau` that never clips make NAG linear in the two branches' attention:
    /// `(1 + phi) * positive - phi * negative`.
    fn linear_nag() -> candle_gen::gen_core::NagConfig {
        candle_gen::gen_core::NagConfig {
            negative_prompt: "blur".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        }
    }

    fn flat(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        flat(a)
            .iter()
            .zip(flat(b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// NAG guides only the caption cross-attention, against a separately masked negative caption:
    /// a two-branch oracle per cross-attention, padding of either caption never matters, a negative
    /// equal to the positive is the unguided trunk, and NAG off is the ordinary call.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn caption_nag_guides_only_cross_attention_with_both_masks() {
        let dev = Device::Cpu;
        let cfg = small_cfg();
        let model =
            SanaTransformer::from_weights(&synthetic_trunk_weights(&cfg, &dev), cfg.clone())
                .unwrap();
        let channels = cfg.caption_channels as usize;
        let inner = cfg.inner_dim() as usize;

        // One cross-attention against the two-branch oracle, with each branch's own mask.
        let attn = &model.blocks[0].attn2;
        let x = det(&[1, 16, inner], 11, &dev);
        let kv = det(&[1, 3, inner], 12, &dev);
        let kv_mask = Tensor::from_vec(vec![1.0f32, 1.0, 0.0], (1, 3), &dev).unwrap();
        let negative = det(&[1, 4, inner], 13, &dev);
        let negative_mask = Tensor::from_vec(vec![1.0f32, 0.0, 1.0, 1.0], (1, 4), &dev).unwrap();
        let config = linear_nag();
        let projected = ProjectedNag {
            caption: negative.clone(),
            mask: Some(negative_mask.clone()),
            config: &config,
        };
        let positive_only =
            __model_proof_output!(attn.forward(&x, &kv, Some(&kv_mask), None)).unwrap();
        let negative_only = attn
            .forward(&x, &negative, Some(&negative_mask), None)
            .unwrap();
        let guided = __model_proof_output!(attn.forward_nag(
            &x,
            &kv,
            Some(&kv_mask),
            Some(&projected),
            None
        ))
        .unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        assert!(max_abs_diff(&guided, &oracle) < 1e-4, "two-branch oracle");
        assert!(max_abs_diff(&guided, &positive_only) > 1e-3, "NAG moves it");
        let chunked = attn
            .forward_nag(&x, &kv, Some(&kv_mask), Some(&projected), Some(24))
            .unwrap();
        assert!(max_abs_diff(&guided, &chunked) < 1e-5, "query chunking");
        let off = attn
            .forward_nag(&x, &kv, Some(&kv_mask), None, None)
            .unwrap();
        assert_eq!(flat(&off), flat(&positive_only));

        // The whole trunk.
        let latent = det(&[1, cfg.in_channels as usize, 4, 4], 101, &dev);
        let caption = det(&[1, 3, channels], 202, &dev);
        let mask = Tensor::from_vec(vec![1.0f32, 1.0, 0.0], (1, 3), &dev).unwrap();
        let timestep = Tensor::from_vec(vec![0.7f32], (1,), &dev).unwrap();
        let run = |nag: Option<&SanaNagCaption>| {
            model
                .forward_with_guidance_mask_memory(
                    &latent,
                    &caption,
                    &timestep,
                    None,
                    Some(&mask),
                    None,
                    nag,
                )
                .unwrap()
        };
        let unguided = run(None);
        let negative_caption = det(&[1, 4, channels], 303, &dev);
        let nag = SanaNagCaption::new(
            negative_caption.clone(),
            Some(negative_mask.clone()),
            linear_nag(),
        );
        let on = __model_proof_output!(model.forward_with_guidance_mask_memory(
            &latent,
            &caption,
            &timestep,
            None,
            Some(&mask),
            None,
            Some(&nag),
        ))
        .unwrap();
        assert!(max_abs_diff(&on, &unguided) > 1e-4, "NAG moves the trunk");

        // A padded negative row never reaches attention.
        let mut moved = flat(&negative_caption);
        for value in &mut moved[channels..2 * channels] {
            *value += 25.0;
        }
        let moved = Tensor::from_vec(moved, (1, 4, channels), &dev).unwrap();
        let padded = SanaNagCaption::new(moved, Some(negative_mask.clone()), linear_nag());
        assert!(
            max_abs_diff(&run(Some(&padded)), &on) < 1e-5,
            "negative padding"
        );

        // A negative caption equal to the positive one leaves every block's output unguided.
        let same = SanaNagCaption::new(caption.clone(), Some(mask.clone()), linear_nag());
        assert!(
            max_abs_diff(&run(Some(&same)), &unguided) < 1e-4,
            "neutral negative"
        );

        // One negative caption serves every sample of a batch.
        let batch = Tensor::cat(&[&latent, &latent.affine(0.5, 0.1).unwrap()], 0).unwrap();
        let captions = Tensor::cat(&[&caption, &caption], 0).unwrap();
        let masks = Tensor::cat(&[&mask, &mask], 0).unwrap();
        let timesteps = Tensor::from_vec(vec![0.7f32, 0.7], (2,), &dev).unwrap();
        let batched = model
            .forward_with_guidance_mask_memory(
                &batch,
                &captions,
                &timesteps,
                None,
                Some(&masks),
                None,
                Some(&nag),
            )
            .unwrap();
        assert!(
            max_abs_diff(&batched.narrow(0, 0, 1).unwrap(), &on) < 1e-5,
            "batched sample"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::caption_nag_guides_only_cross_attention_with_both_masks");
    }
}

/// SW-6129: the SANA adaLN-single sites are the shared fused composable-chain AdaLN.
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

    /// Runs `run` with the fused AdaLN switch on, then off; asserts `calls` fused calls on, the
    /// same number of `disabled` references off, and bitwise-identical outputs; prints `what`.
    #[cfg(feature = "cuda")]
    fn assert_fused_and_bit_identical(what: &str, calls: u64, run: &dyn Fn() -> Tensor) {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (calls, 0), "{what}: {on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), calls, "{what}: {off}");
        ADALN_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "{what}: {mismatches} of {} elements differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0, "{what}");
    }

    /// CPU: bit-identical to the former `modulate(&layer_norm_affine_free(x, eps)?, ..)` for f32 /
    /// bf16 / f16 at SANA-1.6B's width 2240, narrowed `[B, 1, D]` rows of the `[B, 6, D]` table.
    #[test]
    fn ln_modulate_matches_the_former_layer_norm_and_modulate() {
        let dev = Device::Cpu;
        let d = 2240;
        let x32 = values(&[2, 16, d], 3, 3.0, 0.4, &dev);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let table = values(&[2, 6, d], 5, 0.5, 0.0, &dev)
                .to_dtype(dtype)
                .unwrap();
            let (shift, scale) = (
                table.narrow(1, 0, 1).unwrap(),
                table.narrow(1, 1, 1).unwrap(),
            );
            let want =
                modulate(&layer_norm_affine_free(&x, 1e-6).unwrap(), &scale, &shift).unwrap();
            let got = ln_modulate(&x, 1e-6, &scale, &shift).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// SW-6129 CUDA smoke: SANA `ln_modulate` (bf16, 1024^2 = 32x32 latent tokens, width 2240, and
    /// the 4K 128x128 = 16384-token grid) is fused (2 calls) and bit-identical to the switch-off
    /// chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = 2240;
        let bf = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
        let small = bf(values(&[1, 1024, d], 11, 3.0, 0.3, &dev));
        let large = bf(values(&[1, 16384, d], 12, 3.0, 0.3, &dev));
        let table = bf(values(&[1, 6, d], 13, 0.5, 0.0, &dev));
        let (shift, scale) = (
            table.narrow(1, 0, 1).unwrap(),
            table.narrow(1, 1, 1).unwrap(),
        );
        assert_fused_and_bit_identical(
            "sana ln_modulate (bf16, [1,1024,2240] + [1,16384,2240])",
            2,
            &|| {
                let a = ln_modulate(&small, 1e-6, &scale, &shift).unwrap();
                let b = ln_modulate(&large, 1e-6, &scale, &shift).unwrap();
                Tensor::cat(&[&a, &b], 1).unwrap()
            },
        );
    }
}
