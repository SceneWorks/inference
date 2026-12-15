//! The Chroma DiT (`ChromaTransformer2DModel`) — the candle (Windows/CUDA) port of
//! `mlx-gen-chroma`'s `transformer.rs`, run in candle-native f32.
//!
//! The FLUX MMDiT skeleton (19 dual + 38 single blocks, FluxPosEmbed RoPE, gelu-tanh FFN) with the
//! Chroma deltas:
//! - the distilled-guidance modulation generator —
//!   `ChromaCombinedTimestepTextProjEmbeddings` + `ChromaApproximator` → `pooled_temb [B,
//!   mod_index_len, inner]`. ALL per-block modulation is *sliced* from this table; there is no
//!   per-block modulation linear (**pruned adaLN**).
//! - **T5-XXL-only** conditioning (no CLIP / no pooled), QK-norm RMS eps **1e-6** (NOT FLUX's 1e-5),
//!   gelu-tanh FFN, and the pruned `norm_out` + `proj_out`.
//!
//! **v1 (sc-5484) deliberately omits the MMDiT attention mask.** The mlx provider pads the T5
//! sequence to 512 and masks it; the candle slice instead encodes the prompt at its natural length
//! (candle's `T5EncoderModel` exposes no key-padding mask, and padding-then-unmasked would be *worse*
//! parity than not padding), so every token in the sequence is real and attended — the mask would be
//! all-ones. The cross-backend f32 floor (~1e-3) absorbs the one-extra-pad-token nuance. Matching the
//! candle FLUX slice's "T5 unmasked" choice.
//!
//! LoRA/LoKr adapters and *on-the-fly* Q4/Q8 quantization of a dense tier are NOT wired in this slice
//! (rejected at load), so the `Adaptable*`/`quantize` machinery the mlx provider carries is dropped.
//! **Pre-quantized MLX-packed tiers ARE loaded, though** (sc-9409, `SceneWorks/chroma1-*-mlx` q4/q8):
//! every projection is a [`crate::quant::QLinear`] built via `linear_detect_gs`, which packed-detects
//! the MLX `.scales` sibling and loads straight from the packed parts (no dense staging), or falls back
//! to the plain dense biased load (dense tier, unchanged) — see [`crate::quant`]. The T5-XXL encoder
//! and VAE ship dense in every tier, so only the DiT threads through the packed seam.

use candle_gen::attention::{attend_nag, AttnInputs, AttnPolicy};
use candle_gen::candle_core::{DType, Device, Result, Tensor, D};
use candle_gen::candle_nn::{ops::softmax_last_dim, rms_norm, Module, RmsNorm, VarBuilder};
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::NagConfig;

use crate::config::ChromaTransformerConfig;
use crate::quant::QLinear;
use crate::rope::RopeTable;

/// AdaLayerNorm LayerNorm epsilon (all pruned norms + `norm_out`, `elementwise_affine=False`).
const LN_EPS: f64 = 1e-6;
/// QK-norm RMS epsilon. Chroma's `FluxAttention(eps=1e-6)` — **NOT** FLUX's 1e-5.
const QK_RMS_EPS: f64 = 1e-6;
/// RMSNorm epsilon for the Approximator norms — torch `nn.RMSNorm(hidden)` with `eps=None` resolves
/// to `torch.finfo(float32).eps` (the f32 path).
const APPROX_RMS_EPS: f64 = 1.192_092_9e-7;
/// Sinusoid frequency base (diffusers `get_timestep_embedding` `max_period`).
const MAX_PERIOD: f64 = 10000.0;

// ============================ leaf helpers ============================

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

// adaLN affine `normed·(1+scale) + shift`, broadcasting modulation `[B,1,D]` over `[B,S,D]`: the
// shared composable modulate (SW-6129), the exact body of the private copy it replaced.
#[cfg(test)]
use candle_gen::modulate::modulate;

/// Chroma's AdaLN `LayerNorm(x) · (1 + scale) + shift` — affine-free f32 LayerNorm (eps 1e-6:
/// `to_dtype(f32)`, `mean_keepdim`, sub, `sqr`, `mean_keepdim`, `+ eps`, `sqrt`, div, no cast back)
/// modulated in f32 — through the shared fused AdaLN (SW-6129): `AdaLnChain::layer` with the
/// modulation in f32 is that chain op for op, one launch on CUDA, the chain itself elsewhere.
fn ln_modulate(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(LN_EPS).modulate_in(DType::F32);
    candle_gen::modulate::adaln_chain(x, &spec, scale, shift)
}

/// `x + gate·y`, broadcasting gate `[B,1,D]` over `[B,S,D]`.
fn gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    candle_gen::adaln::gated(x, gate, y)
}

/// The `j`-th modulation row of a `[B,K,inner]` table, as `[B,1,inner]` (broadcastable over seq).
fn row(table: &Tensor, j: usize) -> Result<Tensor> {
    table.narrow(1, j, 1)
}

/// `len` contiguous rows of `[B,K,inner]` from `start`, as `[B,len,inner]`.
fn rows(table: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    table.narrow(1, start, len)
}

/// `get_timestep_embedding(timesteps, dim, flip_sin_to_cos=True, downscale_freq_shift)` (diffusers),
/// in f32, for a vector of `timesteps` `[N]` → `[N, dim]`. `flip_sin_to_cos=True` ⇒ order `[cos, sin]`.
/// `dim` even. Frequencies are computed host-side, then the table is materialized on `device`.
fn timestep_embedding(
    timesteps: &Tensor,
    dim: usize,
    downscale_freq_shift: f64,
    _device: &Device,
) -> Result<Tensor> {
    let n = timesteps.elem_count();
    let flat = timesteps.reshape((n,))?;
    candle_gen::timestep::timestep_sincos(&flat, dim, MAX_PERIOD, downscale_freq_shift)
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

/// SDPA over `[B,H,S,head_dim]` q/k/v → `[B, S, H·head_dim]`. scale = `head_dim^-0.5`. No mask (the
/// natural-length T5 encode leaves no padded positions to mask — see the module docs). Delegates to the
/// shared i32-overflow-safe [`candle_gen::sdpa_budgeted_bhsd`] (sc-9570), which chunks over the query
/// rows once the `[B,H,Sq,Sk]` scores tensor would exceed [`candle_gen::ATTN_SCORES_BUDGET`] (the candle
/// CUDA i32-index limit). The `softmax_last_dim` closure keeps the exact fused softmax; each query row's
/// softmax is over all keys and independent, so the chunked result is *mathematically* equal to the
/// single pass — not bitwise equal, since narrowing the query axis changes the GEMM `M` and so may change
/// the f32 accumulation order (SC-15943). Only the large renders trip it. This crate does the head-merge
/// transpose/reshape here.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    call: AttnCall<'_>,
) -> candle_gen::Result<Tensor> {
    let o = match call.nag {
        // NAG (SW-7519): the shared op runs both prompt branches over the packed rows.
        Some(nag) => attend_nag(
            "chroma",
            AttnInputs::new(q, k, v).with_nag(nag.attn),
            AttnPolicy::dense().with_plan(
                AttentionPlan::budgeted(candle_gen::attention::attention_budget_from_usize(
                    call.scores_budget,
                ))
                .with_cancel(call.cancel),
            ),
        )?,
        None => {
            let scale = (head_dim as f64).powf(-0.5);
            candle_gen::sdpa_budgeted_bhsd(
                q,
                k,
                v,
                scale,
                None,
                softmax_last_dim,
                call.scores_budget,
            )? // [B,H,S,head_dim]
        }
    };
    Ok(candle_gen::qkv::merge_heads(&o)?)
}

/// What one joint attention call of a forward needs besides its operands.
#[derive(Clone, Copy)]
struct AttnCall<'a> {
    scores_budget: usize,
    cancel: &'a candle_gen::gen_core::CancelFlag,
    nag: Option<NagRows<'a>>,
}

/// Normalized Attention Guidance (SW-7519) for one Chroma forward. The text stream carries the
/// positive caption rows followed by the negative caption rows; every joint attention call packs
/// `[positive text, image, negative text]` and declares it with [`nag_layout`].
#[derive(Clone, Copy)]
pub(crate) struct ChromaNag<'a> {
    pub(crate) config: &'a NagConfig,
    /// Rows of the positive caption at the head of the text stream.
    pub(crate) positive_rows: usize,
}

#[derive(Clone, Copy)]
struct NagRows<'a> {
    attn: AttnNag<'a>,
    positive_rows: usize,
}

/// The packed joint rows of a NAG forward: positive caption, generated image (the only guided
/// rows), negative caption. T5 text sits at the RoPE origin, so neither caption needs a shift.
pub(crate) fn nag_layout(positive: usize, image: usize, negative: usize) -> Result<NagLayout> {
    NagLayout::joint([
        NagSpan::positive(positive),
        NagSpan::target(image),
        NagSpan::negative(negative),
    ])
    .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
}

/// Join the text and image rows along `axis` in attention order: `[text, image]`, or with NAG
/// `[positive text, image, negative text]`.
fn join_rows(
    text: &Tensor,
    image: &Tensor,
    axis: usize,
    nag: Option<NagRows<'_>>,
) -> Result<Tensor> {
    match nag {
        None => Tensor::cat(&[text, image], axis),
        Some(nag) => {
            let p = nag.positive_rows;
            let negative = text.dim(axis)? - p;
            Tensor::cat(
                &[
                    &text.narrow(axis, 0, p)?,
                    image,
                    &text.narrow(axis, p, negative)?,
                ],
                axis,
            )
        }
    }
}

/// Inverse of [`join_rows`] on `[B, S, inner]`: `(text, image)`.
fn split_rows(
    joint: &Tensor,
    text_rows: usize,
    image_rows: usize,
    nag: Option<NagRows<'_>>,
) -> Result<(Tensor, Tensor)> {
    match nag {
        None => Ok((
            joint.narrow(1, 0, text_rows)?,
            joint.narrow(1, text_rows, image_rows)?,
        )),
        Some(nag) => {
            let p = nag.positive_rows;
            let text = Tensor::cat(
                &[
                    &joint.narrow(1, 0, p)?,
                    &joint.narrow(1, p + image_rows, text_rows - p)?,
                ],
                1,
            )?;
            Ok((text, joint.narrow(1, p, image_rows)?))
        }
    }
}

/// gelu-tanh feed-forward `lin2(gelu(lin1(x)))` (diffusers FLUX `FeedForward`, `net.0.proj` /
/// `net.2`, `mlp_ratio = 4`).
struct FeedForward {
    lin1: QLinear,
    lin2: QLinear,
}

impl FeedForward {
    fn new(inner: usize, vb: VarBuilder, gs: usize) -> Result<Self> {
        let hidden = 4 * inner;
        Ok(Self {
            lin1: QLinear::linear_detect_gs(inner, hidden, &vb, "net.0.proj", true, gs)?,
            lin2: QLinear::linear_detect_gs(hidden, inner, &vb, "net.2", true, gs)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // candle's `gelu` is the tanh approximation (matches diffusers `gelu-approximate`).
        self.lin2
            .forward(&candle_gen::mlp::gelu_tanh(&self.lin1.forward(x)?)?)
    }

    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        visitor(&format!("{prefix}.net.0.proj"), self.lin1.adaptable_mut())?;
        visitor(&format!("{prefix}.net.2"), self.lin2.adaptable_mut())
    }
}

// ============================ embeddings + Approximator ============================

/// `ChromaCombinedTimestepTextProjEmbeddings` — builds the Approximator input vector (parameter-free
/// apart from the precomputed `mod_proj` index embedding).
struct TimestepTextProj {
    /// `approximator_num_channels / 4` — the per-(time|guidance) embedding width.
    num_channels: usize,
    /// `timestep_embedding(idx·1000, 2·num_channels)` for `idx ∈ 0..mod_index_len`, `[N, 2·nc]`.
    mod_proj: Tensor,
    device: Device,
}

impl TimestepTextProj {
    fn new(cfg: &ChromaTransformerConfig, device: &Device) -> Result<Self> {
        let num_channels = cfg.approximator_num_channels / 4;
        let n = cfg.mod_index_len();
        let idx: Vec<f32> = (0..n).map(|i| (i as f32) * 1000.0).collect();
        let idx = Tensor::from_vec(idx, n, device)?;
        let mod_proj = timestep_embedding(&idx, 2 * num_channels, 0.0, device)?;
        Ok(Self {
            num_channels,
            mod_proj,
            device: device.clone(),
        })
    }

    /// `timestep` already scaled (`t·1000`), shape `[B]`. Returns `input_vec [B, mod_index_len, 4·nc]`.
    fn forward(&self, timestep: &Tensor) -> Result<Tensor> {
        let b = timestep.elem_count();
        let n = self.mod_proj.dim(0)?;
        let nc2 = 2 * self.num_channels;
        let time = timestep_embedding(timestep, self.num_channels, 0.0, &self.device)?; // [B, nc]
        let zeros = Tensor::zeros(b, DType::F32, &self.device)?;
        let guid = timestep_embedding(&zeros, self.num_channels, 0.0, &self.device)?; // [B, nc]
        let tg = Tensor::cat(&[&time, &guid], D::Minus1)?.reshape((b, 1, nc2))?; // [B,1,2nc]
        let tg = tg.broadcast_as((b, n, nc2))?.contiguous()?;
        let mp = self
            .mod_proj
            .reshape((1, n, nc2))?
            .broadcast_as((b, n, nc2))?
            .contiguous()?;
        Tensor::cat(&[&tg, &mp], D::Minus1) // [B, N, 4nc]
    }
}

/// `ChromaApproximator` — `in_proj` then `n_layers` residual blocks
/// `x = x + linear_2(silu(linear_1(rms_norm(x))))`, then `out_proj`.
struct Approximator {
    in_proj: QLinear,
    layers: Vec<(QLinear, QLinear)>,
    norms: Vec<RmsNorm>,
    out_proj: QLinear,
}

impl Approximator {
    fn load(vb: VarBuilder, cfg: &ChromaTransformerConfig, gs: usize) -> Result<Self> {
        let vb = vb.pp("distilled_guidance_layer");
        let in_dim = cfg.approximator_num_channels; // 4·nc = 64
        let hidden = cfg.approximator_hidden_dim; // 5120
        let inner = cfg.inner_dim(); // 3072
                                     // The Approximator ships **dense** even in the packed tiers, so these `linear_detect_gs` calls
                                     // all take the dense arm today; routing them through packed-detect anyway (sc-9486 superset)
                                     // keeps a single, uniform loader across the DiT and makes a future packed-Approximator tier a
                                     // no-op change here.
        let mut layers = Vec::with_capacity(cfg.approximator_layers);
        let mut norms = Vec::with_capacity(cfg.approximator_layers);
        for i in 0..cfg.approximator_layers {
            let lvb = vb.pp("layers").pp(i);
            layers.push((
                QLinear::linear_detect_gs(hidden, hidden, &lvb, "linear_1", true, gs)?,
                QLinear::linear_detect_gs(hidden, hidden, &lvb, "linear_2", true, gs)?,
            ));
            norms.push(rms_norm(hidden, APPROX_RMS_EPS, vb.pp("norms").pp(i))?);
        }
        Ok(Self {
            in_proj: QLinear::linear_detect_gs(in_dim, hidden, &vb, "in_proj", true, gs)?,
            layers,
            norms,
            out_proj: QLinear::linear_detect_gs(hidden, inner, &vb, "out_proj", true, gs)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = self.in_proj.forward(x)?;
        for ((lin1, lin2), norm) in self.layers.iter().zip(self.norms.iter()) {
            let n = norm.forward(&x)?;
            let h = lin2.forward(&lin1.forward(&n)?.silu()?)?;
            x = (x + h)?;
        }
        self.out_proj.forward(&x)
    }

    fn visit_adaptable_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        visitor(
            "distilled_guidance_layer.in_proj",
            self.in_proj.adaptable_mut(),
        )?;
        for (index, (linear_1, linear_2)) in self.layers.iter_mut().enumerate() {
            visitor(
                &format!("distilled_guidance_layer.layers.{index}.linear_1"),
                linear_1.adaptable_mut(),
            )?;
            visitor(
                &format!("distilled_guidance_layer.layers.{index}.linear_2"),
                linear_2.adaptable_mut(),
            )?;
        }
        visitor(
            "distilled_guidance_layer.out_proj",
            self.out_proj.adaptable_mut(),
        )
    }
}

// ============================ blocks ============================

struct DoubleAttn {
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

impl DoubleAttn {
    fn load(vb: VarBuilder, cfg: &ChromaTransformerConfig, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        // Every Chroma DiT projection is biased; `linear_detect_gs` packed-detects the MLX `.scales`
        // sibling (packed tier) or falls back to the dense biased load (dense tier), threading the
        // `config.json` group size. `to_out` nests at `to_out.0` — pass the full base so the
        // `.scales`/`.biases`/`.bias` siblings survive the key nesting (never `.pp("0")` past scales).
        let lin = |name: &str| QLinear::linear_detect_gs(inner, inner, &vb, name, true, gs);
        Ok(Self {
            to_q: lin("to_q")?,
            to_k: lin("to_k")?,
            to_v: lin("to_v")?,
            to_out: lin("to_out.0")?,
            add_q: lin("add_q_proj")?,
            add_k: lin("add_k_proj")?,
            add_v: lin("add_v_proj")?,
            to_add_out: lin("to_add_out")?,
            norm_q: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_q"))?,
            norm_k: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_k"))?,
            norm_added_q: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_added_q"))?,
            norm_added_k: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_added_k"))?,
            heads: cfg.num_attention_heads,
            head_dim: hd,
        })
    }

    /// Joint attention over `cat([text, image])`. Returns `(image_attn [B,Si,inner], text_attn
    /// [B,St,inner])`.
    fn forward(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        rope: &RopeTable,
        call: AttnCall<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        let (h, hd) = (self.heads, self.head_dim);
        let q = to_heads(&self.to_q.forward(hidden)?, h, hd, Some(&self.norm_q))?;
        let k = to_heads(&self.to_k.forward(hidden)?, h, hd, Some(&self.norm_k))?;
        let v = to_heads(&self.to_v.forward(hidden)?, h, hd, None)?;
        let eq = to_heads(
            &self.add_q.forward(encoder)?,
            h,
            hd,
            Some(&self.norm_added_q),
        )?;
        let ek = to_heads(
            &self.add_k.forward(encoder)?,
            h,
            hd,
            Some(&self.norm_added_k),
        )?;
        let ev = to_heads(&self.add_v.forward(encoder)?, h, hd, None)?;
        // Concatenate [text, image] along the sequence axis (matches the RoPE id order); with NAG
        // `[positive text, image, negative text]`.
        let q = rope.apply(&join_rows(&eq, &q, 2, call.nag)?)?;
        let k = rope.apply(&join_rows(&ek, &k, 2, call.nag)?)?;
        let v = join_rows(&ev, &v, 2, call.nag)?;
        let out = attention(&q, &k, &v, hd, call)?; // [B, St+Si, inner]
        let (txt, img) = split_rows(&out, encoder.dim(1)?, hidden.dim(1)?, call.nag)?;
        Ok((
            self.to_out.forward(&img.contiguous()?)?,
            self.to_add_out.forward(&txt.contiguous()?)?,
        ))
    }

    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        for (name, linear) in [
            ("to_q", &mut self.to_q),
            ("to_k", &mut self.to_k),
            ("to_v", &mut self.to_v),
            ("to_out.0", &mut self.to_out),
            ("add_q_proj", &mut self.add_q),
            ("add_k_proj", &mut self.add_k),
            ("add_v_proj", &mut self.add_v),
            ("to_add_out", &mut self.to_add_out),
        ] {
            visitor(&format!("{prefix}.{name}"), linear.adaptable_mut())?;
        }
        Ok(())
    }
}

struct DoubleBlock {
    attn: DoubleAttn,
    ff: FeedForward,
    ff_context: FeedForward,
}

impl DoubleBlock {
    fn load(vb: VarBuilder, cfg: &ChromaTransformerConfig, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        Ok(Self {
            attn: DoubleAttn::load(vb.pp("attn"), cfg, gs)?,
            ff: FeedForward::new(inner, vb.pp("ff"), gs)?,
            ff_context: FeedForward::new(inner, vb.pp("ff_context"), gs)?,
        })
    }

    /// `temb` is the 12-row modulation slice `[B,12,inner]` (`[:6]` image, `[6:]` text). Each stream's
    /// rows are `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`. Returns `(encoder,
    /// hidden)`.
    fn forward(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        temb: &Tensor,
        rope: &RopeTable,
        call: AttnCall<'_>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        let norm_hidden = ln_modulate(hidden, &row(temb, 1)?, &row(temb, 0)?)?;
        let norm_encoder = ln_modulate(encoder, &row(temb, 7)?, &row(temb, 6)?)?;

        let (attn_img, attn_txt) = self.attn.forward(&norm_hidden, &norm_encoder, rope, call)?;

        // image stream.
        let hidden = gated(hidden, &row(temb, 2)?, &attn_img)?;
        let nh = ln_modulate(&hidden, &row(temb, 4)?, &row(temb, 3)?)?;
        let hidden = gated(&hidden, &row(temb, 5)?, &self.ff.forward(&nh)?)?;

        // text stream.
        let encoder = gated(encoder, &row(temb, 8)?, &attn_txt)?;
        let ne = ln_modulate(&encoder, &row(temb, 10)?, &row(temb, 9)?)?;
        let encoder = gated(&encoder, &row(temb, 11)?, &self.ff_context.forward(&ne)?)?;

        Ok((encoder, hidden))
    }

    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        self.attn
            .visit_adaptable_mut(&format!("{prefix}.attn"), visitor)?;
        self.ff
            .visit_adaptable_mut(&format!("{prefix}.ff"), visitor)?;
        self.ff_context
            .visit_adaptable_mut(&format!("{prefix}.ff_context"), visitor)
    }
}

struct SingleAttn {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    heads: usize,
    head_dim: usize,
}

impl SingleAttn {
    fn load(vb: VarBuilder, cfg: &ChromaTransformerConfig, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        let hd = cfg.attention_head_dim;
        let lin = |name: &str| QLinear::linear_detect_gs(inner, inner, &vb, name, true, gs);
        Ok(Self {
            to_q: lin("to_q")?,
            to_k: lin("to_k")?,
            to_v: lin("to_v")?,
            norm_q: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_q"))?,
            norm_k: rms_norm(hd, QK_RMS_EPS, vb.pp("norm_k"))?,
            heads: cfg.num_attention_heads,
            head_dim: hd,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: &RopeTable,
        call: AttnCall<'_>,
    ) -> candle_gen::Result<Tensor> {
        let (q, k, v) = (
            self.to_q.forward(x)?,
            self.to_k.forward(x)?,
            self.to_v.forward(x)?,
        );
        let tables = candle_gen::qkv::RopeTables::new(&rope.cos, &rope.sin);
        let spec = candle_gen::qkv::AttnPrepSpec::new(self.heads, self.head_dim)
            .with_qk_norm(
                candle_gen::qkv::QkNormSpec::per_head(
                    self.norm_q.weight(),
                    self.norm_k.weight(),
                    QK_RMS_EPS,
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
        let heads = candle_gen::qkv::prepare(
            candle_gen::qkv::QkvSource::Separate {
                q: &q,
                k: &k,
                v: &v,
            },
            &spec,
        )?;
        attention(&heads.q, &heads.k, &heads.v, self.head_dim, call)
    }

    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        visitor(&format!("{prefix}.to_q"), self.to_q.adaptable_mut())?;
        visitor(&format!("{prefix}.to_k"), self.to_k.adaptable_mut())?;
        visitor(&format!("{prefix}.to_v"), self.to_v.adaptable_mut())
    }
}

struct SingleBlock {
    attn: SingleAttn,
    proj_mlp: QLinear,
    proj_out: QLinear,
}

impl SingleBlock {
    fn load(vb: VarBuilder, cfg: &ChromaTransformerConfig, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        let mlp_hidden = 4 * inner;
        Ok(Self {
            attn: SingleAttn::load(vb.pp("attn"), cfg, gs)?,
            proj_mlp: QLinear::linear_detect_gs(inner, mlp_hidden, &vb, "proj_mlp", true, gs)?,
            proj_out: QLinear::linear_detect_gs(
                inner + mlp_hidden,
                inner,
                &vb,
                "proj_out",
                true,
                gs,
            )?,
        })
    }

    /// `temb` is the 3-row modulation slice `[B,3,inner]` (shift, scale, gate). `hidden` is the joint
    /// `[text|image]` stream.
    fn forward(
        &self,
        hidden: &Tensor,
        temb: &Tensor,
        rope: &RopeTable,
        call: AttnCall<'_>,
    ) -> candle_gen::Result<Tensor> {
        let norm_hidden = ln_modulate(hidden, &row(temb, 1)?, &row(temb, 0)?)?;
        let mlp = self.proj_mlp.forward(&norm_hidden)?.gelu()?;
        let attn = self.attn.forward(&norm_hidden, rope, call)?;
        let proj = self
            .proj_out
            .forward(&Tensor::cat(&[&attn, &mlp], D::Minus1)?)?;
        Ok(gated(hidden, &row(temb, 2)?, &proj)?)
    }

    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        self.attn
            .visit_adaptable_mut(&format!("{prefix}.attn"), visitor)?;
        visitor(&format!("{prefix}.proj_mlp"), self.proj_mlp.adaptable_mut())?;
        visitor(&format!("{prefix}.proj_out"), self.proj_out.adaptable_mut())
    }
}

// ============================ the transformer ============================

struct StreamedChromaBlocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    files: Vec<std::path::PathBuf>,
    device: Device,
    gs: usize,
    window_size: usize,
}

pub struct ChromaTransformer {
    cfg: ChromaTransformerConfig,
    x_embedder: QLinear,
    context_embedder: QLinear,
    time_text_embed: TimestepTextProj,
    approximator: Approximator,
    double_blocks: Vec<DoubleBlock>,
    single_blocks: Vec<SingleBlock>,
    streamed_blocks: Option<StreamedChromaBlocks>,
    proj_out: QLinear,
}

impl ChromaTransformer {
    /// Build from a diffusers `transformer/` VarBuilder (f32) at an explicit MLX `group_size` read from
    /// the packed `transformer/config.json`'s `quantization.group_size` (sc-9409; a **dense** snapshot
    /// passes the default 64). The block counts come from the config (the VarBuilder errors loudly on a
    /// key mismatch, so a wrong checkpoint fails at load).
    ///
    /// Every packed projection is loaded via [`crate::quant::QLinear::linear_detect_gs`], which
    /// packed-detects the `.scales` sibling (packed tier) or falls back to the dense biased load
    /// unchanged (dense tier — and the still-dense `x_embedder`/`context_embedder`/`proj_out` +
    /// Approximator inside a packed tier). `x_embedder`/`context_embedder`/`proj_out` are dense in every
    /// shipped tier but route through the same detect loader for a single uniform seam.
    pub fn new_gs(cfg: ChromaTransformerConfig, vb: VarBuilder, gs: usize) -> Result<Self> {
        let inner = cfg.inner_dim();
        let device = vb.device().clone();
        let double_blocks = (0..cfg.num_layers)
            .map(|i| DoubleBlock::load(vb.pp("transformer_blocks").pp(i), &cfg, gs))
            .collect::<Result<Vec<_>>>()?;
        let single_blocks = (0..cfg.num_single_layers)
            .map(|i| SingleBlock::load(vb.pp("single_transformer_blocks").pp(i), &cfg, gs))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            x_embedder: QLinear::linear_detect_gs(
                cfg.in_channels,
                inner,
                &vb,
                "x_embedder",
                true,
                gs,
            )?,
            context_embedder: QLinear::linear_detect_gs(
                cfg.joint_attention_dim,
                inner,
                &vb,
                "context_embedder",
                true,
                gs,
            )?,
            time_text_embed: TimestepTextProj::new(&cfg, &device)?,
            approximator: Approximator::load(vb.clone(), &cfg, gs)?,
            double_blocks,
            single_blocks,
            streamed_blocks: None,
            proj_out: QLinear::linear_detect_gs(inner, cfg.in_channels, &vb, "proj_out", true, gs)?,
            cfg,
        })
    }

    /// Build a block-streamed Chroma transformer backed by [`candle_gen::block_stack::CandleBlockStack`].
    pub fn new_streamed_gs(
        cfg: ChromaTransformerConfig,
        files: Vec<std::path::PathBuf>,
        device: &Device,
        gs: usize,
        window_size: usize,
    ) -> candle_gen::Result<Self> {
        let inner = cfg.inner_dim();
        let layout = candle_gen::block_stack::BlockStackLayout::new(
            "chroma_dit",
            vec![
                candle_gen::block_stack::BlockGroupLayout::new(
                    "transformer_blocks",
                    "transformer_blocks.",
                    candle_gen::block_stack::BlockGroupKind::DoubleStream,
                    cfg.num_layers,
                )
                .with_streamable(true),
                candle_gen::block_stack::BlockGroupLayout::new(
                    "single_transformer_blocks",
                    "single_transformer_blocks.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    cfg.num_single_layers,
                )
                .with_streamable(true),
            ],
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        let vb = candle_gen::mmap_var_builder(&files, DType::F32, device)?;
        Ok(Self {
            x_embedder: QLinear::linear_detect_gs(
                cfg.in_channels,
                inner,
                &vb,
                "x_embedder",
                true,
                gs,
            )?,
            context_embedder: QLinear::linear_detect_gs(
                cfg.joint_attention_dim,
                inner,
                &vb,
                "context_embedder",
                true,
                gs,
            )?,
            time_text_embed: TimestepTextProj::new(&cfg, device)?,
            approximator: Approximator::load(vb.clone(), &cfg, gs)?,
            double_blocks: Vec::new(),
            single_blocks: Vec::new(),
            streamed_blocks: Some(StreamedChromaBlocks {
                stack,
                files,
                device: device.clone(),
                gs,
                window_size: window_size.max(1),
            }),
            proj_out: QLinear::linear_detect_gs(inner, cfg.in_channels, &vb, "proj_out", true, gs)?,
            cfg,
        })
    }

    pub fn visit_adaptable_mut(
        &mut self,
        visitor: &mut dyn FnMut(&str, &mut candle_gen::quant::AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        if self.streamed_blocks.is_some() {
            candle_gen::candle_core::bail!(
                "chroma: runtime adapters are unsupported on a block-streamed transformer"
            );
        }
        visitor("x_embedder", self.x_embedder.adaptable_mut())?;
        visitor("context_embedder", self.context_embedder.adaptable_mut())?;
        self.approximator.visit_adaptable_mut(visitor)?;
        for (index, block) in self.double_blocks.iter_mut().enumerate() {
            block.visit_adaptable_mut(&format!("transformer_blocks.{index}"), visitor)?;
        }
        for (index, block) in self.single_blocks.iter_mut().enumerate() {
            block.visit_adaptable_mut(&format!("single_transformer_blocks.{index}"), visitor)?;
        }
        visitor("proj_out", self.proj_out.adaptable_mut())
    }

    /// `pooled_temb [B, mod_index_len, inner]` for a **raw** (unscaled) timestep `[B]`. Depends only
    /// on the timestep, so the denoise loop computes it once per step and shares it across both CFG
    /// branches.
    pub fn pooled_temb(&self, timestep: &Tensor) -> Result<Tensor> {
        let scaled = (timestep.to_dtype(DType::F32)? * 1000.0)?;
        self.approximator
            .forward(&self.time_text_embed.forward(&scaled)?)
    }

    /// Run the MMDiT given the pre-built step-invariant tensors. `hidden [B, Si, in_channels]` packed
    /// image latent tokens, `encoder [B, St, joint_attention_dim]` T5 embeddings, `pooled` the
    /// Approximator modulation table, `rope` the table over `cat(txt_ids, img_ids)`. Returns the
    /// predicted velocity `[B, Si, in_channels]`.
    #[allow(dead_code)]
    pub fn forward_prepared(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        pooled: &Tensor,
        rope: &RopeTable,
    ) -> Result<Tensor> {
        self.forward_prepared_with_memory(
            hidden,
            encoder,
            pooled,
            rope,
            None,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
    }

    pub fn forward_prepared_with_memory(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        pooled: &Tensor,
        rope: &RopeTable,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_guided(
            hidden,
            encoder,
            pooled,
            rope,
            attn_scores_budget,
            cancel,
            None,
        )
    }

    /// [`Self::forward_prepared_with_memory`] with optional NAG (SW-7519). With `nag`, `encoder`
    /// holds the positive caption rows followed by the negative ones and `rope` covers
    /// `[positive text, image, negative text]` ([`crate::rope::build_for_nag`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        pooled: &Tensor,
        rope: &RopeTable,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
        nag: Option<ChromaNag<'_>>,
    ) -> candle_gen::Result<Tensor> {
        let scores_budget = attn_scores_budget.unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        let mut hidden = self.x_embedder.forward(&hidden.to_dtype(DType::F32)?)?;
        let mut encoder = self
            .context_embedder
            .forward(&encoder.to_dtype(DType::F32)?)?;

        let st = encoder.dim(1)?;
        let si = hidden.dim(1)?;
        let layout = nag
            .map(|nag| {
                let negative = st.checked_sub(nag.positive_rows).ok_or_else(|| {
                    candle_gen::CandleError::Msg(
                        "chroma: NAG positive caption rows exceed the text stream".into(),
                    )
                })?;
                Ok::<_, candle_gen::CandleError>(nag_layout(nag.positive_rows, si, negative)?)
            })
            .transpose()?;
        let call = AttnCall {
            scores_budget,
            cancel,
            nag: nag.zip(layout.as_ref()).map(|(nag, layout)| NagRows {
                attn: AttnNag {
                    layout,
                    config: nag.config,
                },
                positive_rows: nag.positive_rows,
            }),
        };
        let n_single = self.cfg.num_single_layers;
        let img_offset = 3 * n_single;
        let txt_offset = img_offset + 6 * self.cfg.num_layers;

        let joint = if let Some(streamed) = &self.streamed_blocks {
            let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
            let ((enc_out, hid_out), _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &streamed.device,
                0,
                &config,
                cancel,
                (encoder, hidden),
                &mut candle_gen::block_stack::NoopBlockHooks,
                || candle_gen::mmap_var_builder(&streamed.files, DType::F32, &streamed.device),
                |vb, idx| {
                    Ok(DoubleBlock::load(
                        vb.pp("transformer_blocks").pp(idx),
                        &self.cfg,
                        streamed.gs,
                    )?)
                },
                |block, (cur_enc, cur_hid), _kv, ctx| {
                    let i = ctx.local_index;
                    let img = rows(pooled, img_offset + 6 * i, 6)?;
                    let txt = rows(pooled, txt_offset + 6 * i, 6)?;
                    let temb = Tensor::cat(&[&img, &txt], 1)?;
                    block.forward(&cur_hid, &cur_enc, &temb, rope, call)
                },
            )?;
            let joint_in = join_rows(&enc_out, &hid_out, 1, call.nag)?;
            let (joint_out, _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &streamed.device,
                1,
                &config,
                cancel,
                joint_in,
                &mut candle_gen::block_stack::NoopBlockHooks,
                || candle_gen::mmap_var_builder(&streamed.files, DType::F32, &streamed.device),
                |vb, idx| {
                    Ok(SingleBlock::load(
                        vb.pp("single_transformer_blocks").pp(idx),
                        &self.cfg,
                        streamed.gs,
                    )?)
                },
                |block, cur_joint, _kv, ctx| {
                    let temb = rows(pooled, 3 * ctx.local_index, 3)?;
                    block.forward(&cur_joint, &temb, rope, call)
                },
            )?;
            joint_out
        } else {
            for (i, block) in self.double_blocks.iter().enumerate() {
                let img = rows(pooled, img_offset + 6 * i, 6)?;
                let txt = rows(pooled, txt_offset + 6 * i, 6)?;
                let temb = Tensor::cat(&[&img, &txt], 1)?; // [B,12,inner]
                let (e, h) = block.forward(&hidden, &encoder, &temb, rope, call)?;
                encoder = e;
                hidden = h;
            }

            let mut joint = join_rows(&encoder, &hidden, 1, call.nag)?; // [B, St+Si, inner]
            for (i, block) in self.single_blocks.iter().enumerate() {
                let temb = rows(pooled, 3 * i, 3)?;
                joint = block.forward(&joint, &temb, rope, call)?;
            }
            joint
        };

        // Drop the text tokens; pruned `norm_out` (shift, scale = pooled[-2:]); proj_out.
        let (_, hidden) = split_rows(&joint, st, si, call.nag)?;
        let n = self.cfg.mod_index_len();
        let no = rows(pooled, n - 2, 2)?;
        let hidden = ln_modulate(&hidden, &row(&no, 1)?, &row(&no, 0)?)?;
        Ok(self.proj_out.forward(&hidden)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_embedding_is_cos_then_sin() {
        // t=0 → all args 0 → cos 1 (first half), sin 0 (second half).
        let t = Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap();
        let emb = timestep_embedding(&t, 32, 0.0, &Device::Cpu).unwrap();
        assert_eq!(emb.dims(), &[1, 32]);
        let v = emb.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for c in &v[..16] {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for s in &v[16..] {
            assert!(s.abs() < 1e-6);
        }
    }

    #[test]
    fn chunked_attention_matches_single_pass() {
        // Per-query-row softmax is independent, so chunking over query rows (forced via a tiny budget)
        // must match the single pass bit-for-bit — the guard for the i32-overflow fix (sc-8983,
        // ported from FLUX.2's sc-5487). Retargeted onto the shared `candle_gen::sdpa_budgeted_bhsd`
        // (sc-9570) with this crate's exact `softmax_last_dim` closure and no mask.
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 7usize, 4usize);
        let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let scale = (d as f64).powf(-0.5);
        let sm = |x: &Tensor| softmax_last_dim(x);
        // Huge budget → single pass; tiny budget (1) → single-row chunks; a MID-SIZE budget forces
        // multi-row chunks + a remainder (block=3 over s=7 → 3,3,1) — the sc-9116 test-hardening ask.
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
        for x in out.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!((x - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn row_and_rows_slice_the_modulation_table() {
        // [B=1, K=4, inner=2]
        let t = Tensor::arange(0f32, 8f32, &Device::Cpu)
            .unwrap()
            .reshape((1, 4, 2))
            .unwrap();
        assert_eq!(row(&t, 2).unwrap().dims(), &[1, 1, 2]);
        assert_eq!(rows(&t, 1, 3).unwrap().dims(), &[1, 3, 2]);
        let r2 = row(&t, 2)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(r2, vec![4.0, 5.0]);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_dit_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let cfg = ChromaTransformerConfig {
            in_channels: 8,
            num_layers: 2,
            num_single_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            joint_attention_dim: 12,
            axes_dims_rope: [4, 6, 6],
            approximator_num_channels: 8,
            approximator_hidden_dim: 16,
            approximator_layers: 2,
        };
        let vm = candle_gen::candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let resident = ChromaTransformer::new_gs(cfg, vb, 64).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chroma_tiny.safetensors");
        vm.save(&path).unwrap();

        let streamed = ChromaTransformer::new_streamed_gs(cfg, vec![path], &dev, 64, 1).unwrap();
        let (st, h2, w2) = (4usize, 2usize, 2usize);
        let hidden = Tensor::randn(0f32, 0.5f32, (1, h2 * w2, cfg.in_channels), &dev).unwrap();
        let encoder = Tensor::randn(0f32, 0.5f32, (1, st, cfg.joint_attention_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();
        let pooled_res = resident.pooled_temb(&t).unwrap();
        let pooled_str = streamed.pooled_temb(&t).unwrap();
        let rope = crate::rope::build_for(&cfg, st, h2, w2, &dev).unwrap();

        let want = resident
            .forward_prepared(&hidden, &encoder, &pooled_res, &rope)
            .unwrap();
        let got = streamed
            .forward_prepared_with_memory(
                &hidden,
                &encoder,
                &pooled_str,
                &rope,
                Some(32),
                &candle_gen::gen_core::CancelFlag::default(),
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
            "chroma resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_streamed_dit_and_chunked_attention_parity");
    }
}

/// SW-6129: Chroma's AdaLN sites are the shared fused composable-chain AdaLN ([`ln_modulate`]).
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

    /// CPU: bit-identical to the former `modulate(&layer_norm(x)?, row, row)` (f32 modulation, the
    /// strided `[B, 1, D]` rows of the `[B, 12, D]` table) for an f32 / bf16 / f16 stream, D 3072.
    #[test]
    fn ln_modulate_matches_the_former_layer_norm_and_modulate() {
        let dev = Device::Cpu;
        let d = 3072;
        let x32 = values(&[2, 16, d], 3, 3.0, 0.4, &dev);
        let temb = values(&[2, 12, d], 5, 0.5, 0.0, &dev);
        let (scale, shift) = (row(&temb, 1).unwrap(), row(&temb, 0).unwrap());
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let want = modulate(&layer_norm(&x).unwrap(), &scale, &shift).unwrap();
            let got = ln_modulate(&x, &scale, &shift).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// SW-6129 CUDA smoke: Chroma `ln_modulate` in f32 (the DiT's compute dtype) at 1024^2 (the
    /// joint `[1, 4608, 3072]` stream, strided `[1, 12, 3072]` modulation rows) and the image-only
    /// output head is fused (2 calls) and bit-identical to the switch-off chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = 3072;
        let joint = values(&[1, 512 + 4096, d], 11, 3.0, 0.3, &dev);
        let image = values(&[1, 4096, d], 12, 3.0, 0.3, &dev);
        let temb = values(&[1, 12, d], 13, 0.5, 0.0, &dev);
        assert_fused_and_bit_identical(
            "chroma ln_modulate (f32, [1,4608,3072] + [1,4096,3072])",
            2,
            &|| {
                let a = ln_modulate(&joint, &row(&temb, 1).unwrap(), &row(&temb, 0).unwrap());
                let b = ln_modulate(&image, &row(&temb, 4).unwrap(), &row(&temb, 3).unwrap());
                Tensor::cat(&[&a.unwrap(), &b.unwrap()], 1).unwrap()
            },
        );
    }
}

/// Normalized Attention Guidance (SW-7519): Chroma declares its packed rows and calls the shared op.
#[cfg(test)]
mod nag_tests {
    use super::*;
    use candle_gen::gen_core::nag::NagLayout;

    fn config(phi: f32) -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            phi,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    fn values(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1().unwrap()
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
            .to_scalar()
            .unwrap()
    }

    #[test]
    fn nag_layout_labels_caption_branches() {
        assert_eq!(
            nag_layout(5, 16, 3).unwrap(),
            NagLayout::joint([
                NagSpan::positive(5),
                NagSpan::target(16),
                NagSpan::negative(3),
            ])
            .unwrap()
        );
        assert_eq!(nag_layout(5, 16, 3).unwrap().target_rows(), 16);
        // No negative rows is not a NAG call.
        assert!(nag_layout(5, 16, 0).is_err());
    }

    #[test]
    fn nag_rope_keeps_each_caption_at_the_origin_and_the_image_grid() {
        let cfg = ChromaTransformerConfig::default();
        let (p, n, h2, w2) = (3, 2, 2, 3);
        let dev = Device::Cpu;
        let nag = crate::rope::build_for_nag(&cfg, p, n, h2, w2, &dev).unwrap();
        let alone = crate::rope::build_for(&cfg, p, h2, w2, &dev).unwrap();
        let negative = crate::rope::build_for(&cfg, n, h2, w2, &dev).unwrap();
        assert_eq!(nag.cos.dims(), &[p + h2 * w2 + n, 64]);
        for (table, own_p, own_n) in [
            (&nag.cos, &alone.cos, &negative.cos),
            (&nag.sin, &alone.sin, &negative.sin),
        ] {
            assert_eq!(
                values(&table.narrow(0, 0, p + h2 * w2).unwrap()),
                values(own_p)
            );
            assert_eq!(
                values(&table.narrow(0, p + h2 * w2, n).unwrap()),
                values(&own_n.narrow(0, 0, n).unwrap())
            );
        }
    }

    #[test]
    fn joined_rows_split_back_into_streams() {
        let dev = Device::Cpu;
        let text = Tensor::arange(0f32, 5.0 * 2.0, &dev)
            .unwrap()
            .reshape((1, 5, 2))
            .unwrap();
        let image = Tensor::arange(100f32, 104.0, &dev)
            .unwrap()
            .reshape((1, 2, 2))
            .unwrap();
        let layout = nag_layout(3, 2, 2).unwrap();
        let cfg = config(4.0);
        let nag = NagRows {
            attn: AttnNag {
                layout: &layout,
                config: &cfg,
            },
            positive_rows: 3,
        };
        let joint = join_rows(&text, &image, 1, Some(nag)).unwrap();
        assert_eq!(
            values(&joint),
            [0., 1., 2., 3., 4., 5., 100., 101., 102., 103., 6., 7., 8., 9.]
        );
        let (t, i) = split_rows(&joint, 5, 2, Some(nag)).unwrap();
        assert_eq!(values(&t), values(&text));
        assert_eq!(values(&i), values(&image));
        let plain = join_rows(&text, &image, 1, None).unwrap();
        assert_eq!(
            values(&plain),
            values(&Tensor::cat(&[&text, &image], 1).unwrap())
        );
    }

    /// Random tensors through the shared op as Chroma calls it: identical captions reproduce the
    /// ordinary positive attention on every row.
    #[test]
    fn equal_captions_reproduce_ordinary_attention() {
        let dev = Device::Cpu;
        let (h, hd, p, si) = (2, 8, 3, 5);
        let text = Tensor::randn(0f32, 1.0, (1, h, p, hd), &dev).unwrap();
        let image = Tensor::randn(0f32, 1.0, (1, h, si, hd), &dev).unwrap();
        let both = Tensor::cat(&[&text, &text], 2).unwrap();
        let layout = nag_layout(p, si, p).unwrap();
        let cfg = config(4.0);
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let call = |nag| AttnCall {
            scores_budget: usize::MAX,
            cancel: &cancel,
            nag,
        };
        let nag = NagRows {
            attn: AttnNag {
                layout: &layout,
                config: &cfg,
            },
            positive_rows: p,
        };
        let joint = join_rows(&both, &image, 2, Some(nag)).unwrap();
        let guided = attention(&joint, &joint, &joint, hd, call(Some(nag))).unwrap();
        let plain = Tensor::cat(&[&text, &image], 2).unwrap();
        let ordinary = attention(&plain, &plain, &plain, hd, call(None)).unwrap();
        let (_, guided_image) = split_rows(&guided, 2 * p, si, Some(nag)).unwrap();
        assert!(max_diff(&guided_image, &ordinary.narrow(1, p, si).unwrap()) < 1e-4);
        assert!(
            max_diff(
                &guided.narrow(1, 0, p).unwrap(),
                &ordinary.narrow(1, 0, p).unwrap()
            ) < 1e-6
        );
    }

    fn tiny() -> (ChromaTransformerConfig, ChromaTransformer, Device) {
        let dev = Device::Cpu;
        let cfg = ChromaTransformerConfig {
            in_channels: 8,
            num_layers: 2,
            num_single_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            joint_attention_dim: 12,
            axes_dims_rope: [4, 6, 6],
            approximator_num_channels: 8,
            approximator_hidden_dim: 16,
            approximator_layers: 2,
        };
        let vm = candle_gen::candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = ChromaTransformer::new_gs(cfg, vb, 64).unwrap();
        (cfg, model, dev)
    }

    /// The learned proof: NAG off is the ordinary forward bit for bit; identical captions reproduce
    /// it through every block; a real negative caption moves only the image rows of a block, each
    /// caption reading exactly the keys it would alone.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_image_rows_of_a_tiny_chroma_dit() {
        let (cfg, model, dev) = tiny();
        let (p, n, h2, w2) = (4usize, 3usize, 2usize, 2usize);
        let si = h2 * w2;
        let hidden = Tensor::randn(0f32, 0.5, (1, si, cfg.in_channels), &dev).unwrap();
        let pos = Tensor::randn(0f32, 0.5, (1, p, cfg.joint_attention_dim), &dev).unwrap();
        let neg = Tensor::randn(0f32, 0.5, (1, n, cfg.joint_attention_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();
        let pooled = model.pooled_temb(&t).unwrap();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let rope = crate::rope::build_for(&cfg, p, h2, w2, &dev).unwrap();
        let cfg_on = config(4.0);

        // NAG off: the guided entry without a declaration is the ordinary forward.
        let ordinary = __model_proof_output!(
            model.forward_prepared_with_memory(&hidden, &pos, &pooled, &rope, None, &cancel)
        )
        .unwrap();
        let off = model
            .forward_guided(&hidden, &pos, &pooled, &rope, None, &cancel, None)
            .unwrap();
        assert_eq!(values(&off), values(&ordinary));

        // Identical captions: every guided row equals its positive row.
        let rope_same = crate::rope::build_for_nag(&cfg, p, p, h2, w2, &dev).unwrap();
        let same = model
            .forward_guided(
                &hidden,
                &Tensor::cat(&[&pos, &pos], 1).unwrap(),
                &pooled,
                &rope_same,
                None,
                &cancel,
                Some(ChromaNag {
                    config: &cfg_on,
                    positive_rows: p,
                }),
            )
            .unwrap();
        assert!(max_diff(&same, &ordinary) < 1e-4, "identical captions");

        // A real negative caption changes the prediction; a bounded score budget gives the same.
        let rope_nag = crate::rope::build_for_nag(&cfg, p, n, h2, w2, &dev).unwrap();
        let text = Tensor::cat(&[&pos, &neg], 1).unwrap();
        let guide = Some(ChromaNag {
            config: &cfg_on,
            positive_rows: p,
        });
        let guided = model
            .forward_guided(&hidden, &text, &pooled, &rope_nag, None, &cancel, guide)
            .unwrap();
        assert!(
            max_diff(&guided, &ordinary) > 1e-4,
            "NAG must move the image"
        );
        let bounded = model
            .forward_guided(&hidden, &text, &pooled, &rope_nag, Some(17), &cancel, guide)
            .unwrap();
        assert!(max_diff(&bounded, &guided) < 1e-5, "bounded NAG");

        // Block level: only image rows are guided; each caption reads its own branch.
        let inner = cfg.inner_dim();
        let x = Tensor::randn(0f32, 0.5, (1, si, inner), &dev).unwrap();
        let ep = Tensor::randn(0f32, 0.5, (1, p, inner), &dev).unwrap();
        let en = Tensor::randn(0f32, 0.5, (1, n, inner), &dev).unwrap();
        let temb = rows(&pooled, 3 * cfg.num_single_layers, 12).unwrap();
        let layout = nag_layout(p, si, n).unwrap();
        let rows_nag = NagRows {
            attn: AttnNag {
                layout: &layout,
                config: &cfg_on,
            },
            positive_rows: p,
        };
        let call = |nag| AttnCall {
            scores_budget: usize::MAX,
            cancel: &cancel,
            nag,
        };
        let rope_n = crate::rope::build_for(&cfg, n, h2, w2, &dev).unwrap();
        let block = &model.double_blocks[0];
        let (enc, img) = block
            .forward(
                &x,
                &Tensor::cat(&[&ep, &en], 1).unwrap(),
                &temb,
                &rope_nag,
                call(Some(rows_nag)),
            )
            .unwrap();
        let (enc_p, img_p) = block.forward(&x, &ep, &temb, &rope, call(None)).unwrap();
        let (enc_n, _) = block.forward(&x, &en, &temb, &rope_n, call(None)).unwrap();
        let (dp, dn) = (
            max_diff(&enc.narrow(1, 0, p).unwrap(), &enc_p),
            max_diff(&enc.narrow(1, p, n).unwrap(), &enc_n),
        );
        assert!(dp < 1e-4 && dn < 1e-4, "caption rows: {dp} {dn}");
        assert!(max_diff(&img, &img_p) > 1e-4, "image rows are guided");

        let single = &model.single_blocks[0];
        let stemb = rows(&pooled, 0, 3).unwrap();
        let joint =
            join_rows(&Tensor::cat(&[&ep, &en], 1).unwrap(), &x, 1, Some(rows_nag)).unwrap();
        let out = single
            .forward(&joint, &stemb, &rope_nag, call(Some(rows_nag)))
            .unwrap();
        let out_p = single
            .forward(
                &Tensor::cat(&[&ep, &x], 1).unwrap(),
                &stemb,
                &rope,
                call(None),
            )
            .unwrap();
        let out_n = single
            .forward(
                &Tensor::cat(&[&en, &x], 1).unwrap(),
                &stemb,
                &rope_n,
                call(None),
            )
            .unwrap();
        assert!(
            max_diff(
                &out.narrow(1, 0, p).unwrap(),
                &out_p.narrow(1, 0, p).unwrap()
            ) < 1e-4
        );
        assert!(
            max_diff(
                &out.narrow(1, p + si, n).unwrap(),
                &out_n.narrow(1, 0, n).unwrap()
            ) < 1e-4
        );
        assert!(
            max_diff(
                &out.narrow(1, p, si).unwrap(),
                &out_p.narrow(1, p, si).unwrap()
            ) > 1e-4
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::nag_tests::nag_guides_only_image_rows_of_a_tiny_chroma_dit");
    }
}
