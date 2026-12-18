//! The SD3.5 **MMDiT** (joint / double-stream) transformer (sc-7876, epic 7982).
//!
//! Port of the public diffusers `SD3Transformer2DModel` to candle, in f32. Adapted from the
//! candle-gen-flux2 MMDiT template (`candle_gen_flux2`'s `transformer.rs`) with the FLUX-specific
//! pieces swapped for SD3.5's:
//!  - **NO RoPE.** This is the #1 parity risk vs FLUX. SD3.5 adds a **learned 2D positional
//!    embedding** to the image tokens at patchify (cropped from a `pos_embed_max_size` grid) and the
//!    attention then runs *without* any rotary embedding. We do not build or apply any RoPE table.
//!  - **AdaLN-Zero modulation** derived from `temb = timestep_emb + pooled_proj` (the
//!    `CombinedTimestepTextProjEmbeddings`). Each joint block's image stream gets a 6-chunk
//!    modulation `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` from its own
//!    `norm1.linear`; the text stream gets the same from `norm1_context.linear` — EXCEPT the LAST
//!    block, whose context stream is `context_pre_only` (2-chunk, no gate, no ff_context) — that one
//!    is diffusers `AdaLayerNormContinuous`, so its chunk order is **scale, shift** (scale FIRST),
//!    unlike the shift-first 6-chunk AdaLN-Zero (sc-8981).
//!  - **Modulation application order** (the mlx-port bug magnet, epic 7841): the AdaLN-Zero chunk
//!    split is `chunk(6) -> [shift, scale, gate_msa, shift, scale, gate_mlp]` and the apply is
//!    `x * (1 + scale) + shift` then `x + gate * sublayer(...)`. Pinned by `tests`.
//!
//! Shape anchors (Large): `inner_dim = 2432`, `num_heads = 38`, `head_dim = 64`, 38 joint blocks,
//! `in/out_channels = 16`, `patch_size = 2`, `joint_attention_dim = 4096`. The joint attention runs
//! over the concatenated `[context(text), hidden(image)]` sequence (diffusers concats text-first in
//! `JointTransformerBlock`), splitting back after.
//!
//! The forward predicts the flow-match velocity in patchified space and unpatchifies to the
//! 16-channel latent. C1 builds the FULL Large forward at real shapes; C2 drives it from a pipeline.

use candle_gen::attention::{attend_nag, AttnInputs, AttnPolicy};
use candle_gen::candle_core::{DType, Device, Module, Result, Tensor, TensorId, D};
use candle_gen::candle_nn::{self, RmsNorm, VarBuilder};
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::{NagConfig, Quant};
use candle_gen::quant::ComponentFold;

use crate::config::Sd3Config;
// The dense-leaf helpers stay the crate's shared `quant` seam; the residual-capable projection type is
// the shared [`candle_gen::quant::AdaptLinear`] (sc-11105), aliased to `QLinear` so every `linear_detect`
// / `quantize` / `quantize_dequant_onto` call site below stays unchanged. It carries an optional
// forward-time additive LoRA/LoKr residual so a user LoRA applies on a **packed q4/q8** tier with the
// base kept packed ([`crate::adapters::install_additive`]) — the deltas ride unmerged, never folded into
// u32 codes. `AdaptLinear::quantize` no-ops on a packed base, so the dense→Q4/Q8 fold path is unchanged
// and the residuals survive it. With no adapter the forward is byte-identical to the bare base.
use crate::quant::{conv2d_to, linear_detect_dense, rms_norm_to};
use candle_gen::quant::AdaptLinear as QLinear;
use candle_gen::train::projection::FrozenProjectionPack;

/// Affine-free LayerNorm eps (diffusers `elementwise_affine=False, eps=1e-6` on the AdaLN norms).
const LN_EPS: f64 = 1e-6;
/// Per-head QK RMSNorm eps (diffusers `qk_norm="rms_norm"`, eps 1e-6).
const RMS_EPS: f64 = 1e-6;

/// Affine-free LayerNorm over the last axis (eps 1e-6) — the base norm inside every AdaLN. The
/// mean/variance reduction is computed in **f32** for numerical stability, then the normalized output
/// is cast **back to the input dtype** so the downstream modulation + projections all run in one
/// consistent dtype (the loaded weight dtype). On real bf16 weights, forcing the output to stay f32
/// produced an `F32 × BF16` matmul mismatch in the very first block (sc-7881, C6); the parameterless
/// reduction stays f32 but must not leak its dtype into the rest of the block.
#[cfg(test)]
fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let in_dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + LN_EPS)?.sqrt()?)?
        .to_dtype(in_dtype)
}

// AdaLN-continuous / AdaLN-Zero apply: `(1 + scale) * norm + shift`, broadcasting modulation
// `[B,1,D]` over `[B,S,D]`. **This is the order the SD3.5 port must use** (epic 7841 flagged the
// `(1+scale)` vs `scale` and the chunk-order as the bug magnet). The shared composable modulate
// (SW-6129), the exact body of the private copy it replaced.
#[cfg(test)]
use candle_gen::modulate::modulate;

/// The AdaLN `(1 + scale) · LN(x) + shift` over the `layer_norm` chain (f32 `mean_keepdim` / sub /
/// `sqr` / `mean_keepdim` / `+ eps` / `sqrt` / div, cast back to `x`'s dtype, modulated there):
/// the shared fused AdaLN (SW-6129) — `AdaLnChain::layer(LN_EPS)` is that chain op for op, one
/// launch on CUDA, the chain itself elsewhere.
fn ln_modulate(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    candle_gen::modulate::adaln_chain(
        x,
        &candle_gen::modulate::AdaLnChain::layer(LN_EPS),
        scale,
        shift,
    )
}

/// `x + gate * y`, broadcasting gate `[B,1,D]`.
fn gated(x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
    x + y.broadcast_mul(gate)?
}

/// Sinusoidal timestep embedding `[B, dim]` from a `[B]` timestep vector. diffusers
/// `get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0)`: `[cos(args) | sin(args)]`,
/// `args = t * exp(-ln(10000) * i / half)`. SD3 scales the timestep by 1000 before embedding (handled
/// by the caller).
fn timestep_embedding(t: &Tensor, dim: usize) -> Result<Tensor> {
    candle_gen::timestep::timestep_sincos(t, dim, 10_000.0, 0.0)
}

/// `timestep_embedding -> linear_1 -> silu -> linear_2`. Used by the timestep branch and the pooled
/// text-projection branch of [`CombinedTimestepTextEmbed`].
struct MlpEmbed {
    linear_1: QLinear,
    linear_2: QLinear,
    /// The loaded (dense) weight dtype — the model compute dtype (`vb.dtype()`); the sinusoid/pooled
    /// inputs arrive f32 and are cast to it. Stored (not read off `.weight()`) since the projections are
    /// now the shared [`QLinear`]/`AdaptLinear`, which does not expose the base weight.
    dtype: DType,
}

impl MlpEmbed {
    /// **Packed-detecting** (sc-9414): on a packed MLX tier the two embedder linears carry a `.scales`
    /// sibling and are dequantized to full-precision dense leaves via [`linear_detect_dense`]; on a
    /// dense tier they are plain dense reads (unchanged). Kept **dense** either way — never quantized —
    /// but wrapped as the residual-capable [`QLinear`] so a user LoRA over the embedders applies
    /// additively (sc-11105).
    fn new(in_dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            linear_1: QLinear::from_dense(
                linear_detect_dense(in_dim, hidden, &vb, "linear_1", true)?,
                in_dim,
                hidden,
            ),
            linear_2: QLinear::from_dense(
                linear_detect_dense(hidden, hidden, &vb, "linear_2", true)?,
                hidden,
                hidden,
            ),
            dtype: vb.dtype(),
        })
    }

    /// CPU-stage migration (sc-8504): move both dense leaves (+ any residual) to `device`.
    fn migrate_to(&mut self, device: &Device) -> Result<()> {
        self.linear_1.to_device(device)?;
        self.linear_2.to_device(device)?;
        Ok(())
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // The sinusoid / pooled inputs arrive in f32; cast to the loaded weight dtype so the matmul
        // dtypes agree on real bf16 weights (sc-7881, C6).
        let x = x.to_dtype(self.dtype)?;
        self.linear_2.forward(&self.linear_1.forward(&x)?.silu()?)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear_1
            .base_weight_bytes()
            .saturating_add(self.linear_2.base_weight_bytes())
    }

    /// Visit the two embedder projections (`{prefix}.linear_1`, `{prefix}.linear_2`) — sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.linear_1"), &mut self.linear_1)?;
        f(&format!("{prefix}.linear_2"), &mut self.linear_2)?;
        Ok(())
    }
}

/// `CombinedTimestepTextProjEmbeddings`: `temb = time_mlp(sinusoid(σ·1000)) + text_mlp(pooled)`.
/// `pooled` is the 2048-wide aggregator output. Both MLPs project into `inner_dim`.
struct CombinedTimestepTextEmbed {
    timestep: MlpEmbed,
    text: MlpEmbed,
    timestep_channels: usize,
}

impl CombinedTimestepTextEmbed {
    fn new(cfg: &Sd3Config, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim;
        Ok(Self {
            // `timestep_embedder.*` consumes the `timestep_channels` (256) sinusoid.
            timestep: MlpEmbed::new(cfg.timestep_channels, inner, vb.pp("timestep_embedder"))?,
            // `text_embedder.*` projects the pooled 2048 vector.
            text: MlpEmbed::new(cfg.pooled_dim, inner, vb.pp("text_embedder"))?,
            timestep_channels: cfg.timestep_channels,
        })
    }

    /// CPU-stage migration (sc-8504): move both dense MLP embedders to `device`.
    fn migrate_to(&mut self, device: &Device) -> Result<()> {
        self.timestep.migrate_to(device)?;
        self.text.migrate_to(device)
    }

    /// Visit both embedders' projections (`{prefix}.timestep_embedder.*`, `{prefix}.text_embedder.*`) —
    /// sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.timestep
            .visit_adaptable_mut(&format!("{prefix}.timestep_embedder"), f)?;
        self.text
            .visit_adaptable_mut(&format!("{prefix}.text_embedder"), f)?;
        Ok(())
    }

    /// `timesteps` `[B]` (already ×1000), `pooled` `[B, pooled_dim]` → `temb [B, inner]`.
    fn forward(&self, timesteps: &Tensor, pooled: &Tensor) -> Result<Tensor> {
        let sin = timestep_embedding(timesteps, self.timestep_channels)?;
        let t_emb = self.timestep.forward(&sin)?;
        let p_emb = self.text.forward(&pooled.to_dtype(DType::F32)?)?;
        t_emb + p_emb
    }

    fn base_weight_bytes(&self) -> u64 {
        self.timestep
            .base_weight_bytes()
            .saturating_add(self.text.base_weight_bytes())
    }
}

/// The learned-positional-embedding patch embedder (`pos_embed`): a conv2d patchify (kernel =
/// stride = patch_size) projecting the 16-ch latent into `inner_dim` tokens, then **adds** the
/// learned 2D positional embedding cropped from a `pos_embed_max_size` grid.
///
/// The `pos_embed` parameter is stored flattened `[1, max^2, inner]`; for an `h×w` patch grid the
/// crop is the centred `h×w` window of the `max×max` grid (diffusers `cropped_pos_embed`). Cropping
/// (not interpolating) is the SD3.5 behaviour.
struct PatchEmbed {
    proj: candle_nn::Conv2d,
    pos_embed: Tensor,
    max_size: usize,
    inner: usize,
}

impl PatchEmbed {
    fn new(cfg: &Sd3Config, vb: VarBuilder) -> Result<Self> {
        let conv_cfg = candle_nn::Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let proj = candle_nn::conv2d(
            cfg.in_channels,
            cfg.inner_dim,
            cfg.patch_size,
            conv_cfg,
            vb.pp("proj"),
        )?;
        // `[1, max_size*max_size, inner_dim]`.
        let pos_embed = vb.get(
            (
                1,
                cfg.pos_embed_max_size * cfg.pos_embed_max_size,
                cfg.inner_dim,
            ),
            "pos_embed",
        )?;
        Ok(Self {
            proj,
            pos_embed,
            max_size: cfg.pos_embed_max_size,
            inner: cfg.inner_dim,
        })
    }

    /// CPU-stage migration (sc-8504): move the patchify conv + the learned pos-embed table to `device`.
    fn migrate_to(&mut self, device: &Device) -> Result<()> {
        self.proj = conv2d_to(&self.proj, device)?;
        self.pos_embed = self.pos_embed.to_device(device)?;
        Ok(())
    }

    /// Centre-crop the `[1, max², inner]` table to an `h×w` token grid → `[1, h*w, inner]`. Mirrors
    /// diffusers `cropped_pos_embed`: reshape to `[1, max, max, inner]`, slice `[top:top+h,
    /// left:left+w]`, flatten.
    fn cropped_pos_embed(&self, h: usize, w: usize) -> Result<Tensor> {
        let top = (self.max_size - h) / 2;
        let left = (self.max_size - w) / 2;
        let grid = self
            .pos_embed
            .reshape((1, self.max_size, self.max_size, self.inner))?;
        grid.narrow(1, top, h)?
            .narrow(2, left, w)?
            .reshape((1, h * w, self.inner))
    }

    /// `latent [B, C, H, W]` → image tokens `[B, h*w, inner]` with the learned pos-embed added.
    /// `(h, w)` is the patchified grid (`H/patch_size`, `W/patch_size`).
    fn forward(&self, latent: &Tensor) -> Result<(Tensor, usize, usize)> {
        // Cast the latent to the conv weight dtype (the loaded weight dtype, e.g. bf16) so the
        // patchify conv + the learned-pos-embed add run in one consistent dtype (sc-7881, C6).
        let latent = latent.to_dtype(self.proj.weight().dtype())?;
        // conv2d patchify -> [B, inner, h, w]
        let x = __model_proof_output!(self.proj.forward(&latent))?;
        let (b, _c, h, w) = x.dims4()?;
        // -> [B, h*w, inner]
        let x = x.flatten_from(2)?.transpose(1, 2)?.contiguous()?;
        let pos = self.cropped_pos_embed(h, w)?;
        let x = x.broadcast_add(&pos)?;
        Ok((x.reshape((b, h * w, self.inner))?, h, w))
    }

    fn base_weight_bytes(&self) -> u64 {
        candle_gen::train::block_swap::conv2d_bytes(&self.proj)
            .saturating_add(candle_gen::train::block_swap::tensor_bytes(&self.pos_embed))
    }
}

/// AdaLN-Zero: `silu(temb) -> linear -> n_chunks × [B,1,inner]`. The image norm uses 6 chunks; the
/// non-final context norm uses 6; the final context norm uses 2 (scale, shift; `context_pre_only`).
struct AdaLayerNormZero {
    linear: QLinear,
    n_chunks: usize,
}

impl AdaLayerNormZero {
    fn new(inner: usize, n_chunks: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            // Packed-detecting dense (sc-9414): on a packed tier `linear.{scales,biases}` is present
            // (the converter packs every DiT Linear) and dequantized to a dense leaf; on a dense tier a
            // plain read. Kept **dense** (never quantized — the chaos-sensitive modulation linear stays
            // full precision) but wrapped as the residual-capable [`QLinear`] so a user LoRA over the
            // AdaLN modulation applies additively (sc-11105).
            linear: QLinear::from_dense(
                linear_detect_dense(inner, n_chunks * inner, &vb, "linear", true)?,
                inner,
                n_chunks * inner,
            ),
            n_chunks,
        })
    }

    /// CPU-stage migration (sc-8504): move the dense modulation leaf (+ any residual) to `device`.
    fn migrate_to(&mut self, device: &Device) -> Result<()> {
        self.linear.to_device(device)
    }

    /// Visit the AdaLN modulation projection (`{prefix}.linear`) — sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.linear"), &mut self.linear)
    }

    /// Returns the `n_chunks` modulation slices, each `[B,1,inner]`.
    fn forward(&self, temb: &Tensor) -> Result<Vec<Tensor>> {
        let m = self.linear.forward(&temb.silu()?)?.unsqueeze(1)?; // [B,1,n*inner]
        let inner = m.dim(D::Minus1)? / self.n_chunks;
        (0..self.n_chunks)
            .map(|i| m.narrow(D::Minus1, i * inner, inner))
            .collect()
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear.base_weight_bytes()
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.linear.offload_frozen_base_to_host()
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            linear: self.linear.copy_base_to_device(device)?,
            n_chunks: self.n_chunks,
        })
    }
}

/// Reshape `[B,S,inner]` → `[B,H,S,head_dim]`, applying per-head RMSNorm (over head_dim) when given
/// (q/k), none for v.
fn to_heads(x: &Tensor, heads: usize, head_dim: usize, norm: Option<&RmsNorm>) -> Result<Tensor> {
    let x = candle_gen::qkv::split_heads(x, heads, head_dim)?;
    let x = match norm {
        Some(n) if x.track_op() || n.weight().track_op() => {
            candle_gen::train::profile::cohort_reuse("sd3:differentiable-QK-RMS");
            candle_gen::train::norm::rms_norm_cast_before_weight(&x, n.weight(), n.eps())?
        }
        Some(n) => n.forward(&x)?,
        None => x,
    };
    candle_gen::qkv::transpose_heads(&x)?.contiguous() // [B,H,S,head_dim]
}

/// SDPA over `[B,H,S,D]` q/k/v → `[B, S, H·D]`, scale `head_dim^-0.5`. No RoPE (SD3.5 uses learned
/// pos-embed only). Composable softmax so the math is portable.
///
/// i32-overflow guard (sc-9116): the joint `[text, image]` scores `[B,H,S,S]` reach `~38·16717² ≈
/// 1.06e10 > i32::MAX` at a 2048² render, silently corrupting the tail rows on the candle CUDA kernels.
/// The shared budgeted helper chunks over the query rows (byte-identical for the common sizes); the
/// softmax closure preserves the exact composable `softmax(_, D::Minus1)`.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    scores_budget: usize,
) -> Result<Tensor> {
    let scale = (head_dim as f64).powf(-0.5);
    let o = candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
        q,
        k,
        v,
        scale,
        None,
        |sc| candle_nn::ops::softmax(sc, D::Minus1),
        scores_budget,
    )?; // [B,H,S,D]
    candle_gen::qkv::merge_heads(&o)
}

/// Normalized Attention Guidance (SW-7519) for one SD3.5 forward. The text stream carries the
/// positive context rows followed by the negative context rows; every joint attention packs
/// `[positive text, image, negative text]` and declares it with [`nag_layout`]. The pooled CLIP
/// conditioning (AdaLN) stays the positive prompt's: NAG guides attention, not modulation.
#[derive(Clone, Copy)]
pub(crate) struct Sd3Nag<'a> {
    pub(crate) config: &'a NagConfig,
    /// Rows of the positive context at the head of the text stream.
    pub(crate) positive_rows: usize,
}

/// The NAG declaration one joint attention call carries.
#[derive(Clone, Copy)]
struct NagCall<'a> {
    attn: AttnNag<'a>,
    positive_rows: usize,
    cancel: &'a candle_gen::gen_core::CancelFlag,
}

/// The packed joint rows of a NAG forward: positive context, image (the only guided rows), negative
/// context. SD3.5 has no RoPE, so neither branch needs a position shift.
pub(crate) fn nag_layout(positive: usize, image: usize, negative: usize) -> Result<NagLayout> {
    NagLayout::joint([
        NagSpan::positive(positive),
        NagSpan::target(image),
        NagSpan::negative(negative),
    ])
    .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
}

/// Join the text and image rows of `[B, H, S, D]` in attention order: `[text, image]`, or with NAG
/// `[positive text, image, negative text]`.
fn join_rows(text: &Tensor, image: &Tensor, positive: Option<usize>) -> Result<Tensor> {
    match positive {
        None => Tensor::cat(&[text, image], 2),
        Some(p) => {
            let negative = text.dim(2)? - p;
            Tensor::cat(
                &[&text.narrow(2, 0, p)?, image, &text.narrow(2, p, negative)?],
                2,
            )
        }
    }
}

/// Keep a Candle op error as it was; anything else becomes a message.
fn into_candle_core<T>(result: candle_gen::Result<T>) -> Result<T> {
    result.map_err(|err| match err {
        candle_gen::CandleError::Candle(err) => err,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    })
}

fn project_qkv(
    pack: Option<&FrozenProjectionPack>,
    x: &Tensor,
    layers: [&QLinear; 3],
) -> Result<Vec<Tensor>> {
    match pack {
        Some(pack) => {
            let output = pack.forward_adapt(x, &layers)?;
            candle_gen::train::profile::cohort_reuse("sd3:actual-frozen-QKV-pack");
            Ok(output)
        }
        None => layers.iter().map(|p| p.forward(x)).collect(),
    }
}

/// Joint attention for a SD3.5 joint block: separate image (`to_q/k/v`) and text (`add_q/k/v_proj`)
/// projections with per-head q/k RMSNorm, attention over the concatenated `[text, image]` sequence
/// (NO RoPE), split back. Returns `(image_out, text_out)`; `text_out` is `None` when the block is
/// `context_pre_only` (the final block has no `to_add_out`).
struct JointAttention {
    qkv_pack: Option<FrozenProjectionPack>,
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    added_qkv_pack: Option<FrozenProjectionPack>,
    add_q: QLinear,
    add_k: QLinear,
    add_v: QLinear,
    to_add_out: Option<QLinear>,
    norm_q: Option<RmsNorm>,
    norm_k: Option<RmsNorm>,
    norm_added_q: Option<RmsNorm>,
    norm_added_k: Option<RmsNorm>,
    heads: usize,
    head_dim: usize,
}

impl JointAttention {
    fn new(cfg: &Sd3Config, context_pre_only: bool, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim;
        let hd = cfg.head_dim;
        let (norm_q, norm_k, norm_added_q, norm_added_k) = if cfg.qk_norm {
            (
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_q"))?),
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_k"))?),
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_added_q"))?),
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_added_k"))?),
            )
        } else {
            (None, None, None, None)
        };
        // Packed-detecting (sc-9414): each projection loads `Packed` straight from the MLX tier when its
        // `.scales` sibling is present (no dense staging), else dense (unchanged). `base` is the full
        // dotted prefix so `.scales`/`.biases` survive the `to_out.0` nesting (the key-remap trap).
        // The image-stream output projection lives at `to_out.0`.
        let to_out = QLinear::linear_detect(inner, inner, &vb, "to_out.0", true)?;
        // The text-stream output projection is absent on the `context_pre_only` (final) block.
        let to_add_out = if context_pre_only {
            None
        } else {
            Some(QLinear::linear_detect(
                inner,
                inner,
                &vb,
                "to_add_out",
                true,
            )?)
        };
        Ok(Self {
            qkv_pack: None,
            to_q: QLinear::linear_detect(inner, inner, &vb, "to_q", true)?,
            to_k: QLinear::linear_detect(inner, inner, &vb, "to_k", true)?,
            to_v: QLinear::linear_detect(inner, inner, &vb, "to_v", true)?,
            to_out,
            added_qkv_pack: None,
            add_q: QLinear::linear_detect(inner, inner, &vb, "add_q_proj", true)?,
            add_k: QLinear::linear_detect(inner, inner, &vb, "add_k_proj", true)?,
            add_v: QLinear::linear_detect(inner, inner, &vb, "add_v_proj", true)?,
            to_add_out,
            norm_q,
            norm_k,
            norm_added_q,
            norm_added_k,
            heads: cfg.num_heads,
            head_dim: hd,
        })
    }

    fn prepare_training(&mut self) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        self.qkv_pack = FrozenProjectionPack::prepare_adapt(&mut [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
        ])?;
        self.added_qkv_pack = FrozenProjectionPack::prepare_adapt(&mut [
            &mut self.add_q,
            &mut self.add_k,
            &mut self.add_v,
        ])?;
        Ok(())
    }

    /// Fold every projection (image q/k/v/out + text add_q/k/v + to_add_out) to `Q4_0`/`Q8_0`
    /// **in place** on the weights' current device (the original on-device build path).
    fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.to_q
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_k
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_v
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_out
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.add_q
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.add_k
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.add_v
            .quantize_component(quant, ComponentFold::DequantDense)?;
        if let Some(p) = &mut self.to_add_out {
            p.quantize_component(quant, ComponentFold::DequantDense)?;
        }
        Ok(())
    }

    /// Visit the joint-attention projections under `{prefix}` (`to_q/to_k/to_v/to_out.0` image stream +
    /// `add_q_proj/add_k_proj/add_v_proj/to_add_out` text stream) — the surface a user LoRA/LoKr adapts
    /// (sc-11105). The q/k/v are the SPLIT diffusers projections; a fused-QKV kohya LoRA is row-sliced
    /// onto them by the installer. The per-head q/k RMSNorms are not projections.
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
        if let Some(p) = &mut self.to_add_out {
            f(&format!("{prefix}.to_add_out"), p)?;
        }
        Ok(())
    }

    /// CPU-stage path (sc-8504): quantize every projection **onto `device`** (dense never lands on the
    /// GPU) and migrate the dense-kept per-head q/k RMSNorms there too.
    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.to_q
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_k
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_v
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_out
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.add_q
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.add_k
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.add_v
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        if let Some(p) = &mut self.to_add_out {
            p.quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        }
        self.migrate_norms_to(device)
    }

    /// Move the dense per-head q/k RMSNorms (image + text streams) to `device`.
    fn migrate_norms_to(&mut self, device: &Device) -> Result<()> {
        for rn in [
            &mut self.norm_q,
            &mut self.norm_k,
            &mut self.norm_added_q,
            &mut self.norm_added_k,
        ]
        .into_iter()
        .flatten()
        {
            *rn = rms_norm_to(rn, RMS_EPS, device)?;
        }
        Ok(())
    }

    /// `norm_img` / `norm_txt`: the modulated, normed streams. Returns `(img_out, Option<txt_out>)`.
    /// With `nag`, `norm_txt` holds the positive rows followed by the negative rows.
    fn forward(
        &self,
        norm_img: &Tensor,
        norm_txt: &Tensor,
        scores_budget: usize,
        nag: Option<NagCall<'_>>,
    ) -> candle_gen::Result<(Tensor, Option<Tensor>)> {
        let (h, hd) = (self.heads, self.head_dim);
        let txt_seq = norm_txt.dim(1)?;

        let image = project_qkv(
            self.qkv_pack.as_ref(),
            norm_img,
            [&self.to_q, &self.to_k, &self.to_v],
        )?;
        let iq = to_heads(&image[0], h, hd, self.norm_q.as_ref())?;
        let ik = to_heads(&image[1], h, hd, self.norm_k.as_ref())?;
        let iv = to_heads(&image[2], h, hd, None)?;
        let text = project_qkv(
            self.added_qkv_pack.as_ref(),
            norm_txt,
            [&self.add_q, &self.add_k, &self.add_v],
        )?;
        let tq = to_heads(&text[0], h, hd, self.norm_added_q.as_ref())?;
        let tk = to_heads(&text[1], h, hd, self.norm_added_k.as_ref())?;
        let tv = to_heads(&text[2], h, hd, None)?;

        // Concat [txt, img] along the sequence axis (NO RoPE); with NAG
        // `[positive text, image, negative text]`.
        let positive = nag.map(|nag| nag.positive_rows);
        let q = join_rows(&tq, &iq, positive)?;
        let k = join_rows(&tk, &ik, positive)?;
        let v = join_rows(&tv, &iv, positive)?;

        let (txt_out, img_out) = match nag {
            None => {
                let o = attention(&q, &k, &v, hd, scores_budget)?; // [B, txt_seq+img_seq, inner]
                let txt_out = o.narrow(1, 0, txt_seq)?.contiguous()?;
                let img_out = o.narrow(1, txt_seq, o.dim(1)? - txt_seq)?.contiguous()?;
                (txt_out, img_out)
            }
            Some(nag) => {
                let o = attend_nag(
                    "sd3",
                    AttnInputs::new(&q, &k, &v).with_nag(nag.attn),
                    AttnPolicy::dense().with_plan(
                        AttentionPlan::budgeted(
                            candle_gen::attention::attention_budget_from_usize(scores_budget),
                        )
                        .with_cancel(nag.cancel),
                    ),
                )?;
                let o = candle_gen::qkv::merge_heads(&o)?;
                let (p, img_seq) = (nag.positive_rows, iq.dim(2)?);
                let txt_out = Tensor::cat(
                    &[&o.narrow(1, 0, p)?, &o.narrow(1, p + img_seq, txt_seq - p)?],
                    1,
                )?;
                (txt_out, o.narrow(1, p, img_seq)?.contiguous()?)
            }
        };

        let img_out = self.to_out.forward(&img_out)?;
        let txt_out = match &self.to_add_out {
            Some(p) => Some(p.forward(&txt_out)?),
            None => None,
        };
        Ok((img_out, txt_out))
    }

    fn base_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::rms_norm_bytes;
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
            .saturating_add(self.add_q.base_weight_bytes())
            .saturating_add(self.add_k.base_weight_bytes())
            .saturating_add(self.add_v.base_weight_bytes())
            .saturating_add(
                self.to_add_out
                    .as_ref()
                    .map_or(0, QLinear::base_weight_bytes),
            )
            .saturating_add(self.norm_q.as_ref().map_or(0, rms_norm_bytes))
            .saturating_add(self.norm_k.as_ref().map_or(0, rms_norm_bytes))
            .saturating_add(self.norm_added_q.as_ref().map_or(0, rms_norm_bytes))
            .saturating_add(self.norm_added_k.as_ref().map_or(0, rms_norm_bytes))
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.qkv_pack = None;
        self.added_qkv_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        self.add_q.offload_frozen_base_to_host()?;
        self.add_k.offload_frozen_base_to_host()?;
        self.add_v.offload_frozen_base_to_host()?;
        if let Some(p) = &mut self.to_add_out {
            p.offload_frozen_base_to_host()?;
        }
        self.migrate_norms_to(&Device::Cpu)
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            qkv_pack: None,
            added_qkv_pack: None,
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            add_q: self.add_q.copy_base_to_device(device)?,
            add_k: self.add_k.copy_base_to_device(device)?,
            add_v: self.add_v.copy_base_to_device(device)?,
            to_add_out: self
                .to_add_out
                .as_ref()
                .map(|p| p.copy_base_to_device(device))
                .transpose()?,
            norm_q: self
                .norm_q
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            norm_k: self
                .norm_k
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            norm_added_q: self
                .norm_added_q
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            norm_added_k: self
                .norm_added_k
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            heads: self.heads,
            head_dim: self.head_dim,
        })
    }
}

/// The **MMDiT-X** second attention (`attn2`): an image-token-ONLY self-attention (diffusers
/// `Attention(cross_attention_dim=None, added_kv_proj_dim=None)`) present on the dual-attention
/// blocks. Same per-head q/k RMSNorm and `to_out.0` projection as the joint attention's image side,
/// but it does NOT touch the text stream and runs over the image sequence alone (NO RoPE, like the
/// rest of SD3.5). Only constructed for `dual_attention_layers` blocks.
struct SelfAttention {
    qkv_pack: Option<FrozenProjectionPack>,
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    norm_q: Option<RmsNorm>,
    norm_k: Option<RmsNorm>,
    heads: usize,
    head_dim: usize,
}

impl SelfAttention {
    fn new(cfg: &Sd3Config, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim;
        let hd = cfg.head_dim;
        let (norm_q, norm_k) = if cfg.qk_norm {
            (
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_q"))?),
                Some(candle_nn::rms_norm(hd, RMS_EPS, vb.pp("norm_k"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            // Packed-detecting `attn2` projections (sc-9414); `to_out.0` base preserves the nested key.
            qkv_pack: None,
            to_q: QLinear::linear_detect(inner, inner, &vb, "to_q", true)?,
            to_k: QLinear::linear_detect(inner, inner, &vb, "to_k", true)?,
            to_v: QLinear::linear_detect(inner, inner, &vb, "to_v", true)?,
            to_out: QLinear::linear_detect(inner, inner, &vb, "to_out.0", true)?,
            norm_q,
            norm_k,
            heads: cfg.num_heads,
            head_dim: hd,
        })
    }

    fn prepare_training(&mut self) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        self.qkv_pack = FrozenProjectionPack::prepare_adapt(&mut [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
        ])?;
        Ok(())
    }

    /// Fold the image-only `attn2` projections (q/k/v/out) to `Q4_0`/`Q8_0` in place.
    fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.to_q
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_k
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_v
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.to_out
            .quantize_component(quant, ComponentFold::DequantDense)?;
        Ok(())
    }

    /// Visit the image-only `attn2` projections under `{prefix}` (`to_q/to_k/to_v/to_out.0`) — sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.to_q"), &mut self.to_q)?;
        f(&format!("{prefix}.to_k"), &mut self.to_k)?;
        f(&format!("{prefix}.to_v"), &mut self.to_v)?;
        f(&format!("{prefix}.to_out.0"), &mut self.to_out)?;
        Ok(())
    }

    /// CPU-stage path (sc-8504): quantize the `attn2` projections **onto `device`** + migrate q/k norms.
    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.to_q
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_k
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_v
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.to_out
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        for rn in [&mut self.norm_q, &mut self.norm_k].into_iter().flatten() {
            *rn = rms_norm_to(rn, RMS_EPS, device)?;
        }
        Ok(())
    }

    /// `norm_img2`: the modulated, normed image stream (from the `shift_msa2/scale_msa2` chunks).
    /// Returns the image-only attention output `[B, img_seq, inner]` (before the `gate_msa2` gate).
    fn forward(&self, norm_img2: &Tensor, scores_budget: usize) -> Result<Tensor> {
        let (h, hd) = (self.heads, self.head_dim);
        let projected = project_qkv(
            self.qkv_pack.as_ref(),
            norm_img2,
            [&self.to_q, &self.to_k, &self.to_v],
        )?;
        let q = to_heads(&projected[0], h, hd, self.norm_q.as_ref())?;
        let k = to_heads(&projected[1], h, hd, self.norm_k.as_ref())?;
        let v = to_heads(&projected[2], h, hd, None)?;
        let o = attention(&q, &k, &v, hd, scores_budget)?; // [B, img_seq, inner]
        self.to_out.forward(&o)
    }

    fn base_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::rms_norm_bytes;
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
            .saturating_add(self.norm_q.as_ref().map_or(0, rms_norm_bytes))
            .saturating_add(self.norm_k.as_ref().map_or(0, rms_norm_bytes))
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.qkv_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        for rn in [&mut self.norm_q, &mut self.norm_k].into_iter().flatten() {
            *rn = rms_norm_to(rn, RMS_EPS, &Device::Cpu)?;
        }
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            qkv_pack: None,
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            norm_q: self
                .norm_q
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            norm_k: self
                .norm_k
                .as_ref()
                .map(|n| rms_norm_to(n, RMS_EPS, device))
                .transpose()?,
            heads: self.heads,
            head_dim: self.head_dim,
        })
    }
}

/// GELU feed-forward (diffusers `FeedForward` with `gelu` activation): `proj -> gelu -> out`.
struct FeedForward {
    proj: QLinear,
    out: QLinear,
}

impl FeedForward {
    fn new(in_dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        // diffusers FeedForward nests the input projection at `net.0.proj` and the output at `net.2`.
        // Packed-detecting (sc-9414): the full dotted bases keep `.scales`/`.biases` under the nesting.
        Ok(Self {
            proj: QLinear::linear_detect(in_dim, hidden, &vb, "net.0.proj", true)?,
            out: QLinear::linear_detect(hidden, in_dim, &vb, "net.2", true)?,
        })
    }

    /// Fold both projections to `Q4_0`/`Q8_0` in place (the MLP is the largest per-block footprint).
    fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.proj
            .quantize_component(quant, ComponentFold::DequantDense)?;
        self.out
            .quantize_component(quant, ComponentFold::DequantDense)?;
        Ok(())
    }

    /// Visit the two GELU-MLP projections under `{prefix}` (`net.0.proj`, `net.2`) — sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.net.0.proj"), &mut self.proj)?;
        f(&format!("{prefix}.net.2"), &mut self.out)?;
        Ok(())
    }

    /// CPU-stage path (sc-8504): quantize both projections **onto `device`** (no dense GPU transient).
    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.proj
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        self.out
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        Ok(())
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.proj.forward(x)?.gelu()?)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.proj
            .base_weight_bytes()
            .saturating_add(self.out.base_weight_bytes())
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.proj.offload_frozen_base_to_host()?;
        self.out.offload_frozen_base_to_host()?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            proj: self.proj.copy_base_to_device(device)?,
            out: self.out.copy_base_to_device(device)?,
        })
    }
}

/// One SD3.5 joint (double-stream) block. The image stream is always a full AdaLN-Zero block; the
/// text stream is full unless `context_pre_only` (the final block), where it only emits scale/shift
/// for its norm and has no attention output projection / ff_context.
///
/// **MMDiT-X dual-attention blocks** (the diffusers `dual_attention_layers`, SD3.5 Medium blocks
/// 0..=12) additionally carry [`attn2`](SelfAttention) — a second, image-only self-attention. Their
/// `norm1` is a 9-chunk `SD35AdaLayerNormZeroX` (the usual 6 + `shift_msa2/scale_msa2/gate_msa2`),
/// and the block adds `gate_msa2 · attn2(modulate(LN(img), shift2, scale2))` to the image stream
/// *before* the joint-attn + mlp residuals (diffusers adds it right after computing the norms).
struct JointBlock {
    norm1: AdaLayerNormZero,
    norm1_context: AdaLayerNormZero,
    attn: JointAttention,
    /// The MMDiT-X second (image-only) attention; `Some` only on `dual_attention_layers` blocks.
    attn2: Option<SelfAttention>,
    ff: FeedForward,
    ff_context: Option<FeedForward>,
    context_pre_only: bool,
}

impl JointBlock {
    fn new(cfg: &Sd3Config, context_pre_only: bool, dual: bool, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim;
        let ff_hidden = cfg.ff_hidden();
        // Image norm: 6 chunks normally; 9 on a dual (MMDiT-X) block — the extra 3 are
        // shift_msa2/scale_msa2/gate_msa2 for the `attn2` path (diffusers `SD35AdaLayerNormZeroX`).
        let norm1 = AdaLayerNormZero::new(inner, if dual { 9 } else { 6 }, vb.pp("norm1"))?;
        // Context norm: 6 chunks normally; 2 (scale, shift) when context_pre_only.
        let norm1_context = AdaLayerNormZero::new(
            inner,
            if context_pre_only { 2 } else { 6 },
            vb.pp("norm1_context"),
        )?;
        let attn = JointAttention::new(cfg, context_pre_only, vb.pp("attn"))?;
        // The second image-only attention lives at `attn2.*` on dual blocks only.
        let attn2 = if dual {
            Some(SelfAttention::new(cfg, vb.pp("attn2"))?)
        } else {
            None
        };
        let ff = FeedForward::new(inner, ff_hidden, vb.pp("ff"))?;
        let ff_context = if context_pre_only {
            None
        } else {
            Some(FeedForward::new(inner, ff_hidden, vb.pp("ff_context"))?)
        };
        Ok(Self {
            norm1,
            norm1_context,
            attn,
            attn2,
            ff,
            ff_context,
            context_pre_only,
        })
    }

    /// Fold the block's compute-heavy projections (joint attention, the GELU MLP, the dual `attn2`,
    /// and the text-stream `ff_context`) to `Q4_0`/`Q8_0`. The small AdaLN modulation linears
    /// (`norm1.linear` / `norm1_context.linear`) stay dense — their footprint is negligible and they
    /// drive the chaos-sensitive modulation chunks.
    fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.attn.quantize(quant)?;
        if let Some(a2) = &mut self.attn2 {
            a2.quantize(quant)?;
        }
        self.ff.quantize(quant)?;
        if let Some(ffc) = &mut self.ff_context {
            ffc.quantize(quant)?;
        }
        Ok(())
    }

    /// Visit every adaptable projection in the block under `{prefix}` — the joint attention, the dual
    /// `attn2` (if present), the GELU MLP, the text-stream `ff_context` (if present), and the AdaLN
    /// modulation linears (`norm1.linear` / `norm1_context.linear` — kept dense but residual-capable).
    /// sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.attn
            .visit_adaptable_mut(&format!("{prefix}.attn"), f)?;
        if let Some(a2) = &mut self.attn2 {
            a2.visit_adaptable_mut(&format!("{prefix}.attn2"), f)?;
        }
        self.ff.visit_adaptable_mut(&format!("{prefix}.ff"), f)?;
        if let Some(ffc) = &mut self.ff_context {
            ffc.visit_adaptable_mut(&format!("{prefix}.ff_context"), f)?;
        }
        self.norm1
            .visit_adaptable_mut(&format!("{prefix}.norm1"), f)?;
        self.norm1_context
            .visit_adaptable_mut(&format!("{prefix}.norm1_context"), f)?;
        Ok(())
    }

    /// CPU-stage path (sc-8504): quantize the block's compute-heavy projections **onto `device`** and
    /// migrate the block's dense-kept leaves (the AdaLN modulation linears) there too. After this the
    /// whole block resides on `device` with NO dense projection ever having touched the GPU.
    fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        self.attn.quantize_onto(quant, device)?;
        if let Some(a2) = &mut self.attn2 {
            a2.quantize_onto(quant, device)?;
        }
        self.ff.quantize_onto(quant, device)?;
        if let Some(ffc) = &mut self.ff_context {
            ffc.quantize_onto(quant, device)?;
        }
        // Dense-kept leaves: the chaos-sensitive AdaLN modulation linears.
        self.norm1.migrate_to(device)?;
        self.norm1_context.migrate_to(device)?;
        Ok(())
    }

    /// The context (text) stream's AdaLN: returns `(norm_txt, chunks)` where `norm_txt` is the
    /// modulated `LN(txt)` fed to the joint attention and `chunks` are the raw modulation slices
    /// (the non-final path also consumes chunks 2..=5 for its gate/mlp modulation).
    ///
    /// **Chunk order differs between the two block kinds** (sc-8981, the epic-7841 AdaLN bug
    /// magnet):
    ///  - non-final blocks: diffusers `AdaLayerNormZero` — 6 chunks `(shift_msa, scale_msa,
    ///    gate_msa, shift_mlp, scale_mlp, gate_mlp)`, **shift FIRST** → `scale = cm[1]`,
    ///    `shift = cm[0]`;
    ///  - the final (`context_pre_only`) block: diffusers `AdaLayerNormContinuous` — 2 chunks
    ///    `scale, shift = chunk(2)`, **scale FIRST** → `scale = cm[0]`, `shift = cm[1]` (the same
    ///    order as `norm_out`, pinned by sc-7881).
    ///
    /// Pinned by [`tests::context_adaln_chunk_order_per_block_kind`].
    fn context_modulation(&self, txt: &Tensor, temb: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let cm = self.norm1_context.forward(temb)?;
        let norm_txt = if self.context_pre_only {
            // AdaLayerNormContinuous order: scale = cm[0], shift = cm[1].
            ln_modulate(txt, &cm[0], &cm[1])?
        } else {
            // AdaLayerNormZero order: shift = cm[0], scale = cm[1].
            ln_modulate(txt, &cm[1], &cm[0])?
        };
        Ok((norm_txt, cm))
    }

    /// `(image, text, temb)` → updated `(image, text)`. For the final (`context_pre_only`) block the
    /// returned `text` is unchanged (only `image` matters downstream). On a dual (MMDiT-X) block the
    /// image-only `attn2` residual is added before the joint-attn residual.
    fn forward(
        &self,
        img: &Tensor,
        txt: &Tensor,
        temb: &Tensor,
        scores_budget: usize,
    ) -> Result<(Tensor, Tensor)> {
        into_candle_core(self.forward_guided(img, txt, temb, scores_budget, None))
    }

    /// [`Self::forward`] with optional NAG (SW-7519); `txt` then holds both contexts' rows.
    fn forward_guided(
        &self,
        img: &Tensor,
        txt: &Tensor,
        temb: &Tensor,
        scores_budget: usize,
        nag: Option<NagCall<'_>>,
    ) -> candle_gen::Result<(Tensor, Tensor)> {
        // Image AdaLN-Zero: 6 chunks (standard) or 9 (dual / MMDiT-X). The first 6 are always
        // shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
        let im = self.norm1.forward(temb)?;
        let (shift_msa, scale_msa, gate_msa) = (&im[0], &im[1], &im[2]);
        let (shift_mlp, scale_mlp, gate_mlp) = (&im[3], &im[4], &im[5]);
        // diffusers modulates one LayerNorm output twice on a dual block; the fused AdaLN recomputes
        // the (deterministic) norm per modulation, the same values.
        let norm_img = ln_modulate(img, scale_msa, shift_msa)?;

        // Context norm.
        let (norm_txt, cm) = self.context_modulation(txt, temb)?;

        let (img_attn, txt_attn) = self
            .attn
            .forward(&norm_img, &norm_txt, scores_budget, nag)?;

        // MMDiT-X dual attention: a second, image-only self-attention. diffusers modulates the SAME
        // LayerNorm output with the (shift_msa2, scale_msa2) chunks, runs `attn2`, gates by
        // `gate_msa2`, and adds it to the image stream *before* the joint-attn residual.
        let mut img = img.clone();
        if let Some(attn2) = &self.attn2 {
            let (shift_msa2, scale_msa2, gate_msa2) = (&im[6], &im[7], &im[8]);
            let norm_img2 = ln_modulate(&img, scale_msa2, shift_msa2)?;
            let img_attn2 = attn2.forward(&norm_img2, scores_budget)?;
            img = gated(&img, gate_msa2, &img_attn2)?;
        }

        // Image stream residual + ff.
        let mut img = gated(&img, gate_msa, &img_attn)?;
        let norm_img2 = ln_modulate(&img, scale_mlp, shift_mlp)?;
        let img_ff = self.ff.forward(&norm_img2)?;
        img = gated(&img, gate_mlp, &img_ff)?;

        // Text stream: only on non-final blocks (final has no attn out + no ff_context).
        let txt = if self.context_pre_only {
            txt.clone()
        } else {
            let txt_attn = txt_attn.expect("non-final block produces a text attention output");
            let (c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp) =
                (&cm[2], &cm[3], &cm[4], &cm[5]);
            let mut txt = gated(txt, c_gate_msa, &txt_attn)?;
            let norm_txt2 = ln_modulate(&txt, c_scale_mlp, c_shift_mlp)?;
            let txt_ff = self
                .ff_context
                .as_ref()
                .expect("non-final block has ff_context")
                .forward(&norm_txt2)?;
            txt = gated(&txt, c_gate_mlp, &txt_ff)?;
            txt
        };

        Ok((img, txt))
    }
}

impl candle_gen::train::block_swap::SwappableBlock for JointBlock {
    fn base_weight_bytes(&self) -> u64 {
        self.norm1
            .base_weight_bytes()
            .saturating_add(self.norm1_context.base_weight_bytes())
            .saturating_add(self.attn.base_weight_bytes())
            .saturating_add(
                self.attn2
                    .as_ref()
                    .map_or(0, SelfAttention::base_weight_bytes),
            )
            .saturating_add(self.ff.base_weight_bytes())
            .saturating_add(
                self.ff_context
                    .as_ref()
                    .map_or(0, FeedForward::base_weight_bytes),
            )
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        self.norm1.offload_base_to_host()?;
        self.norm1_context.offload_base_to_host()?;
        self.attn.offload_base_to_host()?;
        if let Some(a2) = &mut self.attn2 {
            a2.offload_base_to_host()?;
        }
        self.ff.offload_base_to_host()?;
        if let Some(ffc) = &mut self.ff_context {
            ffc.offload_base_to_host()?;
        }
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        Ok(Self {
            norm1: self.norm1.stage_to_device(device)?,
            norm1_context: self.norm1_context.stage_to_device(device)?,
            attn: self.attn.stage_to_device(device)?,
            attn2: self
                .attn2
                .as_ref()
                .map(|a2| a2.stage_to_device(device))
                .transpose()?,
            ff: self.ff.stage_to_device(device)?,
            ff_context: self
                .ff_context
                .as_ref()
                .map(|ffc| ffc.stage_to_device(device))
                .transpose()?,
            context_pre_only: self.context_pre_only,
        })
    }
}

/// AdaLayerNormContinuous output head (the diffusers `norm_out`): `emb = linear(silu(temb))`, then
/// `scale, shift = emb.chunk(2)` — **scale is the first half, shift the second** — and the result is
/// `(1 + scale)·LN(x) + shift`. This chunk order is the one diffusers `AdaLayerNormContinuous` uses
/// (`scale, shift = torch.chunk(emb, 2)`); getting it backwards swaps every output token's scale and
/// shift and scrambles the predicted velocity into spatial noise (sc-7881, C6 — the epic-7841 AdaLN
/// bug magnet, caught against real weights). Pinned by [`tests`].
struct AdaLayerNormContinuous {
    linear: QLinear,
}

impl AdaLayerNormContinuous {
    fn new(inner: usize, vb: VarBuilder) -> Result<Self> {
        // diffusers `norm_out.norm` is an affine-free LayerNorm, so there are no norm weights to
        // load — `forward` runs the parameterless `layer_norm` then applies the AdaLN scale/shift.
        // Packed-detecting dense (sc-9414): dequantized to a dense leaf on a packed tier, plain read
        // otherwise; kept **dense** (never quantized — the chaos-sensitive AdaLN-continuous head) but
        // wrapped as the residual-capable [`QLinear`] so a user LoRA applies additively (sc-11105).
        let linear = QLinear::from_dense(
            linear_detect_dense(inner, 2 * inner, &vb, "linear", true)?,
            inner,
            2 * inner,
        );
        Ok(Self { linear })
    }

    /// CPU-stage migration (sc-8504): move the dense AdaLN-continuous leaf (+ any residual) to `device`.
    fn migrate_to(&mut self, device: &Device) -> Result<()> {
        self.linear.to_device(device)
    }

    /// Visit the AdaLN-continuous projection (`{prefix}.linear`) — sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.linear"), &mut self.linear)
    }

    fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let emb = self.linear.forward(&temb.silu()?)?.unsqueeze(1)?; // [B,1,2*inner]
        let inner = emb.dim(D::Minus1)? / 2;
        // diffusers `AdaLayerNormContinuous`: `scale, shift = emb.chunk(2)` — scale is the FIRST
        // half, shift the second; result is `(1 + scale)·LN(x) + shift`.
        let scale = emb.narrow(D::Minus1, 0, inner)?;
        let shift = emb.narrow(D::Minus1, inner, inner)?;
        ln_modulate(x, &scale, &shift)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear.base_weight_bytes()
    }
}

struct StreamedSd3Blocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    files: Vec<std::path::PathBuf>,
    dtype: DType,
    device: Device,
    quant: Option<Quant>,
    packed_tier: bool,
    window_size: usize,
}

/// The SD3.5 MMDiT transformer (Large by default; geometry from [`Sd3Config`]).
pub struct Sd3Transformer {
    pos_embed: PatchEmbed,
    time_text_embed: CombinedTimestepTextEmbed,
    context_embedder: QLinear,
    blocks: Vec<JointBlock>,
    streamed_blocks: Option<StreamedSd3Blocks>,
    norm_out: AdaLayerNormContinuous,
    proj_out: QLinear,
    cfg: Sd3Config,
    prepared_context_ids: Vec<(TensorId, TensorId)>,
}

impl Sd3Transformer {
    pub fn new(cfg: &Sd3Config, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.inner_dim;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            // The LAST block is context_pre_only when the config flags it (SD3.5 default).
            let pre_only = cfg.context_pre_only_last && i == cfg.num_layers - 1;
            // MMDiT-X: the early `dual_attention_layers` blocks carry the image-only `attn2`.
            let dual = cfg.is_dual_block(i);
            blocks.push(JointBlock::new(
                cfg,
                pre_only,
                dual,
                vb.pp("transformer_blocks").pp(i),
            )?);
        }
        Ok(Self {
            pos_embed: PatchEmbed::new(cfg, vb.pp("pos_embed"))?,
            time_text_embed: CombinedTimestepTextEmbed::new(cfg, vb.pp("time_text_embed"))?,
            // Packed-detecting (sc-9414): `context_embedder` / `proj_out` load `Packed` on a packed
            // tier (no dense staging), else dense (unchanged).
            context_embedder: QLinear::linear_detect(
                cfg.joint_attention_dim,
                inner,
                &vb,
                "context_embedder",
                true,
            )?,
            blocks,
            streamed_blocks: None,
            norm_out: AdaLayerNormContinuous::new(inner, vb.pp("norm_out"))?,
            proj_out: QLinear::linear_detect(inner, cfg.patch_dim(), &vb, "proj_out", true)?,
            cfg: cfg.clone(),
            prepared_context_ids: Vec::new(),
        })
    }

    /// Build a block-streamed SD3.5 transformer backed by [`candle_gen::block_stack::CandleBlockStack`].
    ///
    /// Only the non-block stem/head leaves are kept resident; `transformer_blocks.{i}` are loaded
    /// in windows of `window_size` blocks from `files` on each forward pass and synchronized before
    /// release.
    pub fn new_streamed(
        cfg: &Sd3Config,
        files: Vec<std::path::PathBuf>,
        dtype: DType,
        device: &Device,
        quant: Option<Quant>,
        packed_tier: bool,
        window_size: usize,
    ) -> candle_gen::Result<Self> {
        let inner = cfg.inner_dim;
        let layout = candle_gen::block_stack::BlockStackLayout::single_group(
            "sd3_mmdit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                candle_gen::block_stack::BlockGroupKind::DoubleStream,
                cfg.num_layers,
            )
            .with_streamable(true),
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        let vb_device = if quant.is_some() && !packed_tier {
            Device::Cpu
        } else {
            device.clone()
        };
        let vb = candle_gen::mmap_var_builder(&files, dtype, &vb_device)?;
        let mut pos_embed = PatchEmbed::new(cfg, vb.pp("pos_embed"))?;
        let mut time_text_embed = CombinedTimestepTextEmbed::new(cfg, vb.pp("time_text_embed"))?;
        let mut context_embedder = QLinear::linear_detect(
            cfg.joint_attention_dim,
            inner,
            &vb,
            "context_embedder",
            true,
        )?;
        let mut norm_out = AdaLayerNormContinuous::new(inner, vb.pp("norm_out"))?;
        let mut proj_out = QLinear::linear_detect(inner, cfg.patch_dim(), &vb, "proj_out", true)?;
        if let Some(q) = quant {
            context_embedder.quantize_component(q, ComponentFold::DequantDenseOnto(device))?;
            proj_out.quantize_component(q, ComponentFold::DequantDenseOnto(device))?;
            pos_embed.migrate_to(device)?;
            time_text_embed.migrate_to(device)?;
            norm_out.migrate_to(device)?;
        }
        Ok(Self {
            pos_embed,
            time_text_embed,
            context_embedder,
            blocks: Vec::new(),
            streamed_blocks: Some(StreamedSd3Blocks {
                stack,
                files,
                dtype,
                device: device.clone(),
                quant,
                packed_tier,
                window_size: window_size.max(1),
            }),
            norm_out,
            proj_out,
            cfg: cfg.clone(),
            prepared_context_ids: Vec::new(),
        })
    }

    /// Replace a frozen initial caption projection in the run cache. The caller drops the
    /// unprojected caption, so preparation retains only the smaller projected stream. Joint
    /// block text states and adapted context embedders always stay live.
    pub fn prepare_training_context(&mut self, context: &Tensor) -> Result<Tensor> {
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(context.clone());
        }
        let Some(base) = self.context_embedder.dense_base() else {
            return Ok(context.clone());
        };
        if self.context_embedder.is_adapted() || base.weight().track_op() || context.track_op() {
            return Ok(context.clone());
        }
        let base_id = base.weight().id();
        let projected = self
            .context_embedder
            .forward(&context.to_dtype(base.weight().dtype())?)?;
        self.prepared_context_ids.push((projected.id(), base_id));
        Ok(projected)
    }

    /// Prepare the job-owned dense bases after adapter installation. Packs share storage with
    /// their source projections; packed and full-trainable bases retain their original route.
    pub fn prepare_training(&mut self) -> Result<()> {
        for block in &mut self.blocks {
            block.attn.prepare_training()?;
            if let Some(attn) = &mut block.attn2 {
                attn.prepare_training()?;
            }
        }
        Ok(())
    }

    /// Fold every compute-heavy MMDiT projection to `Q4_0`/`Q8_0` **in place** — uniform across the
    /// `context_embedder`, every joint block (attention + GELU MLP + dual `attn2` + `ff_context`),
    /// and the `proj_out` head. Call **after** the dense weights load. Uniform Q4 is the sc-7702
    /// dequant-on-forward design: the int8 `QMatMul` activation-quant path is avoided so coarse Q4
    /// stays coherent. The small AdaLN/timestep/patch-embed leaves stay dense (negligible footprint).
    /// Mirrors `LensTransformer::quantize` (sc-5117).
    pub fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.context_embedder
            .quantize_component(quant, ComponentFold::DequantDense)?;
        for block in &mut self.blocks {
            block.quantize(quant)?;
        }
        self.proj_out
            .quantize_component(quant, ComponentFold::DequantDense)?;
        Ok(())
    }

    /// **CPU-stage → quantize_onto (sc-8504, FLUX.2-dev pattern).** Build the dense MMDiT on a CPU
    /// VarBuilder, then call this with the GPU `device`: every compute-heavy projection is quantized
    /// *onto* the GPU (so the dense projection weight never lands on the GPU at all — only the small
    /// `Q4_0`/`Q8_0` blocks do), and the dense-kept leaves (the patch-embed conv + learned pos-embed
    /// table, the timestep/text embedders, every block's AdaLN modulation linears + per-head q/k
    /// norms, the AdaLN-continuous head) are migrated to the GPU alongside. Afterwards the whole
    /// transformer resides on `device`.
    ///
    /// Numerically identical to the in-place [`Self::quantize`] (the quantizer routes through the CPU
    /// either way, so the blocks are bit-for-bit the same); the only difference is the dense on-device
    /// transient — and thus the load-time peak — is gone. Mirrors `Flux2Transformer::quantize`
    /// (sc-7457). Idempotent per `QLinear`.
    pub fn quantize_onto(&mut self, quant: Quant, device: &Device) -> Result<()> {
        // Quantized projections onto the GPU (dequant-dense, sc-7702-safe).
        self.context_embedder
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        for block in &mut self.blocks {
            block.quantize_onto(quant, device)?;
        }
        self.proj_out
            .quantize_component(quant, ComponentFold::DequantDenseOnto(device))?;
        // Dense-kept leaves migrated to the GPU.
        self.pos_embed.migrate_to(device)?;
        self.time_text_embed.migrate_to(device)?;
        self.norm_out.migrate_to(device)?;
        Ok(())
    }

    /// The device the DiT weights live on — the forward-time residual factors are read on the CPU and
    /// moved here at install (else the residual matmul is a device mismatch). sc-11105. Read off the
    /// dense-kept learned pos-embed table (always present, on the model device).
    pub fn device(&self) -> &Device {
        self.pos_embed.pos_embed.device()
    }

    /// Whether the DiT loaded from a packed MLX tier (any projection is quantized) — the gate the loader
    /// uses to route adapters to the additive install vs the dense fold (sc-11105). Probes `proj_out`, a
    /// projection packed in every quantized tier.
    pub fn is_packed(&self) -> bool {
        self.proj_out.is_packed()
    }

    /// Walk every adaptable projection, invoking `f(path, &mut QLinear)` once each with the projection's
    /// canonical diffusers dotted path — the same paths `crate::adapters::resolve_targets` resolves an
    /// adapter module to: `context_embedder`, `proj_out`, the `time_text_embed.{timestep,text}_embedder.
    /// linear_{1,2}` + `norm_out.linear` dense-kept leaves, and each `transformer_blocks.{i}` joint/dual
    /// attention + GELU-MLP + AdaLN projection. The additive installer
    /// ([`crate::adapters::install_additive`]) pushes a resolved LoRA/LoKr residual onto each matched
    /// projection so a user adapter applies on any tier with the base kept unmutated (sc-11105).
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f("context_embedder", &mut self.context_embedder)?;
        self.time_text_embed
            .visit_adaptable_mut("time_text_embed", f)?;
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("transformer_blocks.{i}"), f)?;
        }
        self.norm_out.visit_adaptable_mut("norm_out", f)?;
        f("proj_out", &mut self.proj_out)?;
        Ok(())
    }

    /// Unpatchify image tokens `[B, h*w, patch_dim]` back to a `[B, C, H, W]` latent (the inverse of
    /// the conv2d patchify). `patch_dim = patch_size² · out_channels`.
    fn unpatchify(&self, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let p = self.cfg.patch_size;
        let c = self.cfg.in_channels;
        candle_gen::patchify::unpatchify_2d(
            x,
            h,
            w,
            p,
            c,
            candle_gen::patchify::PatchOrder::ChannelLast,
        )
    }

    /// Predict the flow-match velocity. `latent` `[B, C, H, W]`, `context` `[B, ctx_seq, joint]`,
    /// `pooled` `[B, pooled_dim]`, `timesteps` `[B]` (the caller scales by 1000). Returns `[B, C, H,
    /// W]`.
    pub fn forward(
        &self,
        latent: &Tensor,
        context: &Tensor,
        pooled: &Tensor,
        timesteps: &Tensor,
    ) -> Result<Tensor> {
        self.forward_with_memory(
            latent,
            context,
            pooled,
            timesteps,
            None,
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
    }

    /// Forward pass with optional bounded-attention score budget and cancellation support for
    /// [`candle_gen::block_stack::CandleBlockStack`] block streaming.
    pub fn forward_with_memory(
        &self,
        latent: &Tensor,
        context: &Tensor,
        pooled: &Tensor,
        timesteps: &Tensor,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Tensor> {
        self.forward_guided(
            latent,
            context,
            pooled,
            timesteps,
            attn_scores_budget,
            cancel,
            None,
        )
    }

    /// [`Self::forward_with_memory`] with optional NAG (SW-7519). With `nag`, `context` holds the
    /// positive context rows followed by the negative ones and `pooled` is the positive prompt's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        latent: &Tensor,
        context: &Tensor,
        pooled: &Tensor,
        timesteps: &Tensor,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
        nag: Option<Sd3Nag<'_>>,
    ) -> candle_gen::Result<Tensor> {
        let scores_budget = attn_scores_budget.unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        let temb = self.time_text_embed.forward(timesteps, pooled)?; // [B, inner]
        let (mut img, h, w) = self.pos_embed.forward(latent)?; // [B, h*w, inner]
                                                               // Run the whole DiT in the image stream's (loaded weight) dtype so every joint matmul agrees
                                                               // — the context arrives in f32 (aggregator) and must be cast to match (sc-7881, C6).
        let txt = if let Some((_, base_id)) = self
            .prepared_context_ids
            .iter()
            .find(|(id, _)| *id == context.id())
        {
            if self.context_embedder.is_adapted()
                || self.context_embedder.dense_base().map(|b| b.weight().id()) != Some(*base_id)
            {
                return Err(candle_gen::CandleError::Msg(
                    "prepared SD3 context invalidated by context embedder change".into(),
                ));
            }
            candle_gen::train::profile::cohort_reuse("sd3:frozen-context-storage-hit");
            context.to_dtype(img.dtype())?
        } else {
            self.context_embedder
                .forward(&context.to_dtype(img.dtype())?)?
        }; // [B, ctx_seq, inner]
        let layout = nag
            .map(|nag| {
                let negative = txt.dim(1)?.checked_sub(nag.positive_rows).ok_or_else(|| {
                    candle_gen::CandleError::Msg(
                        "sd3: NAG positive context rows exceed the text stream".into(),
                    )
                })?;
                Ok::<_, candle_gen::CandleError>(nag_layout(
                    nag.positive_rows,
                    img.dim(1)?,
                    negative,
                )?)
            })
            .transpose()?;
        let call = nag.zip(layout.as_ref()).map(|(nag, layout)| NagCall {
            attn: AttnNag {
                layout,
                config: nag.config,
            },
            positive_rows: nag.positive_rows,
            cancel,
        });

        if let Some(streamed) = &self.streamed_blocks {
            let vb_device = if streamed.quant.is_some() && !streamed.packed_tier {
                Device::Cpu
            } else {
                streamed.device.clone()
            };
            let mut hooks = candle_gen::step_cache::StepCachePairFirstBlockHooks::new(
                candle_gen::block_stack::NoopBlockHooks,
            );
            let ((out_img, _out_txt), _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &streamed.device,
                0,
                &candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size),
                cancel,
                (img, txt),
                &mut hooks,
                || candle_gen::mmap_var_builder(&streamed.files, streamed.dtype, &vb_device),
                |vb, idx| {
                    let pre_only = self.cfg.context_pre_only_last && idx == self.cfg.num_layers - 1;
                    let dual = self.cfg.is_dual_block(idx);
                    let mut block = JointBlock::new(
                        &self.cfg,
                        pre_only,
                        dual,
                        vb.pp("transformer_blocks").pp(idx),
                    )?;
                    if let Some(q) = streamed.quant {
                        block.quantize_onto(q, &streamed.device)?;
                    }
                    Ok(block)
                },
                |block, (cur_img, cur_txt), _kv, _ctx| {
                    block.forward_guided(&cur_img, &cur_txt, &temb, scores_budget, call)
                },
            )?;
            img = out_img;
        } else if let Some((first_block, rest_blocks)) = self.blocks.split_first() {
            img = candle_gen::step_cache::run_pair_primary(
                self.blocks.len(),
                img,
                txt,
                |cur_img, cur_txt| {
                    first_block.forward_guided(&cur_img, &cur_txt, &temb, scores_budget, call)
                },
                |mut cur_img, mut cur_txt| {
                    for block in rest_blocks {
                        let (i, t) =
                            block.forward_guided(&cur_img, &cur_txt, &temb, scores_budget, call)?;
                        cur_img = i;
                        cur_txt = t;
                    }
                    Ok(cur_img)
                },
                candle_gen::CandleError::from,
            )?;
        }

        let img = self.norm_out.forward(&img, &temb)?;
        let img = self.proj_out.forward(&img)?; // [B, h*w, patch_dim]
        Ok(self.unpatchify(&img, h, w)?)
    }

    /// Frozen trunk (non-swapped) weight bytes for `SW-7433` block-residency planning.
    pub fn trunk_weight_bytes(&self) -> u64 {
        self.pos_embed
            .base_weight_bytes()
            .saturating_add(self.time_text_embed.base_weight_bytes())
            .saturating_add(self.context_embedder.base_weight_bytes())
            .saturating_add(self.norm_out.base_weight_bytes())
            .saturating_add(self.proj_out.base_weight_bytes())
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub fn block_residency_plan(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> candle_gen::Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        candle_gen::train::block_swap::plan_swappable_blocks(
            &self.blocks,
            cfg,
            self.trunk_weight_bytes(),
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Offload frozen joint-block base weights to host (`Device::Cpu`), keeping trainable adapter
    /// `Var`s resident on device (`SW-7433`).
    pub fn offload_blocks_to_host(&mut self) -> candle_gen::Result<u64> {
        candle_gen::train::block_swap::offload_blocks_to_host(&mut self.blocks)
    }

    /// Per-block gradient-checkpointed backward with optional 1-block-window streaming (`SW-7433`).
    #[allow(clippy::too_many_arguments)]
    pub fn checkpointed_backward_with_residency(
        &self,
        latent: &Tensor,
        context: &Tensor,
        pooled: &Tensor,
        timesteps: &Tensor,
        residency: gen_core_train::block_residency::ResolvedBlockResidency,
        vars: &[candle_gen::candle_core::Var],
        compute_loss: impl Fn(&Tensor) -> candle_gen::Result<Tensor>,
    ) -> candle_gen::Result<(
        f32,
        candle_gen::candle_core::backprop::GradStore,
        candle_gen::train::block_swap::BlockSwapDiagnostics,
    )> {
        use candle_gen::train::block_swap::{
            checkpointed_backward_with_block_swap, HostBlockWindow,
        };
        use candle_gen::train::gradient_checkpoint::Segment;

        let temb = self.time_text_embed.forward(timesteps, pooled)?;
        let (img0, h, w) = self.pos_embed.forward(latent)?;
        let txt0 = if let Some((_, base_id)) = self
            .prepared_context_ids
            .iter()
            .find(|(id, _)| *id == context.id())
        {
            if self.context_embedder.is_adapted()
                || self.context_embedder.dense_base().map(|b| b.weight().id()) != Some(*base_id)
            {
                return Err(candle_gen::CandleError::Msg(
                    "prepared SD3 context invalidated by context embedder change".into(),
                ));
            }
            candle_gen::train::profile::cohort_reuse("sd3:frozen-context-storage-hit");
            context.to_dtype(img0.dtype())?
        } else {
            self.context_embedder
                .forward(&context.to_dtype(img0.dtype())?)?
        };

        let window = HostBlockWindow::new(&self.blocks, latent.device().clone(), residency);
        let mut segments: Vec<Segment<'_>> = Vec::with_capacity(self.blocks.len() + 1);
        for i in 0..self.blocks.len() {
            let window = &window;
            segments.push(Box::new(move |state: &[Tensor]| {
                let block = window
                    .stage_block(i)
                    .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                let (next_img, next_txt) = block.forward(
                    &state[0],
                    &state[1],
                    &state[2],
                    candle_gen::ATTN_SCORES_BUDGET,
                )?;
                Ok(vec![next_img, next_txt, state[2].clone()])
            }));
        }
        segments.push(Box::new(|state: &[Tensor]| {
            let img = self.norm_out.forward(&state[0], &state[2])?;
            let img = self.proj_out.forward(&img)?;
            let pred = self.unpatchify(&img, h, w)?;
            let loss = compute_loss(&pred)
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            Ok(vec![loss])
        }));

        let (loss, mut grads, input_cotangents, diag) = checkpointed_backward_with_block_swap(
            &window,
            &segments,
            &[img0.clone(), txt0.clone(), temb.clone()],
            vars,
        )?;

        // Stitch cotangents back into upstream trunk embedders if any trunk linear was adapted.
        let mut upstream_terms: Vec<Tensor> = Vec::new();
        for (tensor, cot) in [&img0, &txt0, &temb].into_iter().zip(&input_cotangents) {
            if tensor.track_op() {
                upstream_terms.push(tensor.mul(&cot.detach())?.sum_all()?);
            }
        }
        if let Some(first) = upstream_terms
            .into_iter()
            .reduce(|acc, t| acc.add(&t).unwrap())
        {
            let up_grads = first.backward()?;
            for v in vars {
                if let Some(g) = up_grads.get(v.as_tensor()) {
                    if let Some(existing) = grads.get(v.as_tensor()) {
                        let sum = existing.add(g)?;
                        grads.insert(v.as_tensor(), sum);
                    } else {
                        grads.insert(v.as_tensor(), g.clone());
                    }
                }
            }
        }

        Ok((loss, grads, diag))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;
    use candle_gen::candle_nn::{Linear, VarBuilder, VarMap};
    use candle_gen::testkit::tensor_cosine;

    /// A tiny SD3.5-shaped config: 1 head at head_dim 8 (inner 8), a couple of joint blocks, small
    /// CLIP/T5 dims — enough to exercise every vendored path cheaply on CPU.
    fn tiny_cfg() -> Sd3Config {
        Sd3Config {
            in_channels: 16,
            patch_size: 2,
            pos_embed_max_size: 8,
            inner_dim: 16,
            num_heads: 2,
            head_dim: 8,
            num_layers: 3,
            mlp_ratio: 2.0,
            qk_norm: true,
            context_pre_only_last: true,
            pooled_dim: 2048,
            joint_attention_dim: 4096,
            clip_l_dim: 768,
            clip_g_dim: 1280,
            clip_concat_dim: 2048,
            clip_seq_len: 77,
            t5_seq_len: 8,
            t5_dim: 4096,
            timestep_channels: 16,
            dual_attention_layers: Vec::new(),
        }
    }

    /// A tiny MMDiT-X (Medium-shaped) config: like [`tiny_cfg`] but with the FIRST block flagged as a
    /// dual-attention (`attn2`) block, so the dual path is exercised.
    fn tiny_dual_cfg() -> Sd3Config {
        Sd3Config {
            dual_attention_layers: vec![0],
            ..tiny_cfg()
        }
    }

    /// `modulate` is `(1+scale)·norm + shift` — the order epic 7841 flagged as the bug magnet.
    #[test]
    fn modulate_is_one_plus_scale_then_shift() {
        let dev = Device::Cpu;
        let norm = Tensor::full(2f32, (1, 2, 4), &dev).unwrap();
        let scale = Tensor::full(3f32, (1, 1, 4), &dev).unwrap();
        let shift = Tensor::full(5f32, (1, 1, 4), &dev).unwrap();
        // (1+3)*2 + 5 = 13
        let out = modulate(&norm, &scale, &shift).unwrap();
        for x in out.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!((x - 13.0).abs() < 1e-6, "modulate order wrong: {x}");
        }
    }

    /// AdaLN-Zero produces exactly `n_chunks` modulation slices of width `inner`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn adaln_zero_chunk_count_and_width() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let inner = 16;
        let ada = AdaLayerNormZero::new(inner, 6, vb.pp("norm1")).unwrap();
        let temb = Tensor::randn(0f32, 1f32, (1, inner), &dev).unwrap();
        let chunks = ada.forward(&temb).unwrap();
        assert_eq!(chunks.len(), 6);
        for c in &chunks {
            assert_eq!(c.dims(), &[1, 1, inner]);
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::adaln_zero_chunk_count_and_width"
        );
    }

    /// `AdaLayerNormContinuous` splits the linear output as `scale, shift = chunk(2)` (scale FIRST,
    /// shift second — diffusers order), then applies `(1+scale)·LN(x) + shift`. Drive it with a
    /// hand-built linear so the chunk order is observable: a constant LN(x)=0 input isolates the
    /// shift. Getting this backwards is the sc-7881 real-weight bug (it produced spatial-noise renders).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn adaln_continuous_chunk_order_is_scale_then_shift() {
        let dev = Device::Cpu;
        let inner = 4usize;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut ada = AdaLayerNormContinuous::new(inner, vb.pp("norm_out")).unwrap();
        // Replace the linear with a known one: a zero weight + a bias of [scale(4)=7, shift(4)=2] so
        // emb = bias = [scale..., shift...] regardless of temb.
        let w = Tensor::zeros((2 * inner, inner), DType::F32, &dev).unwrap();
        let b = Tensor::from_vec(vec![7f32, 7., 7., 7., 2., 2., 2., 2.], 2 * inner, &dev).unwrap();
        ada.linear = QLinear::from_dense(Linear::new(w, Some(b)), inner, 2 * inner);
        let temb = Tensor::randn(0f32, 1f32, (1, inner), &dev).unwrap();
        // A single token row of all-1s normalizes to 0 (zero variance) → LN(x)=0, so
        // out = (1+scale)·0 + shift = shift. With scale FIRST, shift is the SECOND half = 2.
        let x = Tensor::ones((1, 1, inner), DType::F32, &dev).unwrap();
        let out = ada.forward(&x, &temb).unwrap();
        for v in out.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(
                (v - 2.0).abs() < 1e-4,
                "shift must be the SECOND chunk (got {v}, expected 2)"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::adaln_continuous_chunk_order_is_scale_then_shift");
    }

    /// The joint block's context AdaLN chunk order depends on the block kind (sc-8981):
    ///  - non-final (`AdaLayerNormZero`, 6 chunks): **shift FIRST** (`shift_msa, scale_msa, …`);
    ///  - final / `context_pre_only` (`AdaLayerNormContinuous`, 2 chunks): **scale FIRST**
    ///    (`scale, shift = chunk(2)` — the same diffusers order sc-7881 pinned for `norm_out`).
    ///
    /// Rig `norm1_context.linear` to a zero weight + a known bias so the chunks are observable, and
    /// feed an all-ones text row so `LN(txt) = 0` and the modulated output isolates the SHIFT chunk.
    /// Before the sc-8981 fix the pre-only branch applied `(1+shift)·LN + scale`, which this test
    /// catches (it would return the scale constant instead of the shift constant).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn context_adaln_chunk_order_per_block_kind() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let inner = cfg.inner_dim;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        // LN of a constant row is 0, so modulate(...) = (1+scale)·0 + shift = shift.
        let txt = Tensor::ones((1, 1, inner), DType::F32, &dev).unwrap();
        let temb = Tensor::randn(0f32, 1f32, (1, inner), &dev).unwrap();

        // Final block: 2 chunks, scale FIRST (7), shift SECOND (2) — expect the shift, 2.
        let mut pre_only =
            JointBlock::new(&cfg, true, false, vb.pp("transformer_blocks").pp(0)).unwrap();
        let w = Tensor::zeros((2 * inner, inner), DType::F32, &dev).unwrap();
        let mut bias = vec![7f32; inner];
        bias.extend(vec![2f32; inner]);
        let b = Tensor::from_vec(bias, 2 * inner, &dev).unwrap();
        pre_only.norm1_context.linear =
            QLinear::from_dense(Linear::new(w, Some(b)), inner, 2 * inner);
        let (norm_txt, cm) = pre_only.context_modulation(&txt, &temb).unwrap();
        assert_eq!(cm.len(), 2);
        for v in norm_txt.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(
                (v - 2.0).abs() < 1e-4,
                "context_pre_only: shift must be the SECOND chunk (AdaLayerNormContinuous, \
                 scale-first); got {v}, expected 2"
            );
        }

        // Non-final block: 6 chunks, shift_msa FIRST (3), scale_msa SECOND (9) — expect the
        // shift, 3.
        let mut std_block =
            JointBlock::new(&cfg, false, false, vb.pp("transformer_blocks").pp(1)).unwrap();
        let w = Tensor::zeros((6 * inner, inner), DType::F32, &dev).unwrap();
        let mut bias = vec![3f32; inner]; // shift_msa
        bias.extend(vec![9f32; inner]); // scale_msa
        bias.extend(vec![0f32; 4 * inner]); // gate_msa, shift_mlp, scale_mlp, gate_mlp
        let b = Tensor::from_vec(bias, 6 * inner, &dev).unwrap();
        std_block.norm1_context.linear =
            QLinear::from_dense(Linear::new(w, Some(b)), inner, 6 * inner);
        let (norm_txt, cm) = std_block.context_modulation(&txt, &temb).unwrap();
        assert_eq!(cm.len(), 6);
        for v in norm_txt.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(
                (v - 3.0).abs() < 1e-4,
                "non-final: shift_msa must be the FIRST chunk (AdaLayerNormZero, shift-first); \
                 got {v}, expected 3"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::context_adaln_chunk_order_per_block_kind");
    }

    /// timestep_embedding: cos first, sin second; t=0 -> [1...1, 0...0].
    #[test]
    fn timestep_embedding_cos_then_sin() {
        let dev = Device::Cpu;
        let t = Tensor::zeros(1, DType::F32, &dev).unwrap();
        let emb = timestep_embedding(&t, 8).unwrap();
        assert_eq!(emb.dims(), &[1, 8]);
        let v = emb.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for c in &v[..4] {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for s in &v[4..] {
            assert!(s.abs() < 1e-6);
        }
    }

    /// patchify -> unpatchify round-trips the spatial geometry: a `[B,C,H,W]` latent yields the
    /// patch grid `(H/p, W/p)`, and unpatchify of a `[B, h*w, patch_dim]` returns `[B,C,H,W]`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn patchify_unpatchify_round_trip_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let pe = PatchEmbed::new(&cfg, vb.pp("pos_embed")).unwrap();
        // latent 16ch, 8x8 -> patch grid 4x4 = 16 tokens.
        let latent = Tensor::randn(0f32, 1f32, (1, 16, 8, 8), &dev).unwrap();
        let (tokens, h, w) = pe.forward(&latent).unwrap();
        assert_eq!((h, w), (4, 4));
        assert_eq!(tokens.dims(), &[1, 16, cfg.inner_dim]);

        // Build a transformer just to use its unpatchify; feed a [B, h*w, patch_dim] tensor.
        let t = Sd3Transformer::new(&cfg, vb).unwrap();
        let patched = Tensor::randn(0f32, 1f32, (1, h * w, cfg.patch_dim()), &dev).unwrap();
        let out = t.unpatchify(&patched, h, w).unwrap();
        assert_eq!(out.dims(), &[1, 16, 8, 8]);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::patchify_unpatchify_round_trip_shape");
    }

    /// The FULL tiny MMDiT forward runs on CPU and produces a velocity with the input latent's shape.
    /// Base weights are randomized (the VarMap is filled with random init by `candle_nn::linear`),
    /// so the patch conv is NOT zero-init — the output is a non-trivial function of the input.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn tiny_mmdit_forward_produces_latent_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = Sd3Transformer::new(&cfg, vb).unwrap();

        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 8, 8), &dev).unwrap();
        // context seq = clip 77 + t5 8 = 85 at the tiny config.
        let ctx_seq = cfg.context_seq_len();
        let context =
            Tensor::randn(0f32, 1f32, (1, ctx_seq, cfg.joint_attention_dim), &dev).unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();

        let v = model.forward(&latent, &context, &pooled, &t).unwrap();
        assert_eq!(v.dims(), latent.dims());
        // Non-vacuous: a randomized base must not yield an all-zero velocity.
        let max = v
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max > 0.0,
            "velocity is vacuously zero — base weights not randomized?"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::tiny_mmdit_forward_produces_latent_shape");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_mmdit_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let resident = Sd3Transformer::new(&cfg, vb).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sd3_tiny.safetensors");
        vm.save(&path).unwrap();

        let streamed =
            Sd3Transformer::new_streamed(&cfg, vec![path], DType::F32, &dev, None, false, 1)
                .unwrap();
        let latent = Tensor::randn(0f32, 0.5f32, (1, cfg.in_channels, 8, 8), &dev).unwrap();
        let ctx_seq = cfg.context_seq_len();
        let context =
            Tensor::randn(0f32, 0.5f32, (1, ctx_seq, cfg.joint_attention_dim), &dev).unwrap();
        let pooled = Tensor::randn(0f32, 0.5f32, (1, cfg.pooled_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();

        let want = resident.forward(&latent, &context, &pooled, &t).unwrap();
        let got = streamed
            .forward_with_memory(
                &latent,
                &context,
                &pooled,
                &t,
                Some(64),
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
            "sd3 resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_streamed_mmdit_and_chunked_attention_parity");
    }

    /// The final block is `context_pre_only`: its attention has no `to_add_out` and the block has no
    /// `ff_context`, so it must still forward (returning the text stream unchanged).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn final_block_context_pre_only_forwards() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let block = JointBlock::new(&cfg, true, false, vb.pp("transformer_blocks").pp(0)).unwrap();
        assert!(block.context_pre_only);
        assert!(block.ff_context.is_none());
        assert!(block.attn.to_add_out.is_none());

        let img = Tensor::randn(0f32, 1f32, (1, 4, cfg.inner_dim), &dev).unwrap();
        let txt = Tensor::randn(0f32, 1f32, (1, 6, cfg.inner_dim), &dev).unwrap();
        let temb = Tensor::randn(0f32, 1f32, (1, cfg.inner_dim), &dev).unwrap();
        let (img_out, txt_out) = block
            .forward(&img, &txt, &temb, candle_gen::ATTN_SCORES_BUDGET)
            .unwrap();
        assert_eq!(img_out.dims(), img.dims());
        // The text stream is returned unchanged on the final block.
        let same = (txt_out - txt)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            same < 1e-6,
            "context_pre_only block must leave text unchanged"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::final_block_context_pre_only_forwards");
    }

    // ---- MMDiT-X dual-attention (sc-7878) -------------------------------------------------------

    /// A dual (MMDiT-X) block's `norm1` is a 9-chunk `SD35AdaLayerNormZeroX`: the usual 6
    /// (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) PLUS shift_msa2, scale_msa2,
    /// gate_msa2 for the `attn2` path. A standard block's `norm1` is 6 chunks.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn dual_block_norm1_emits_nine_chunks() {
        let dev = Device::Cpu;
        let cfg = tiny_dual_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        let dual = JointBlock::new(&cfg, false, true, vb.pp("dual")).unwrap();
        assert_eq!(dual.norm1.n_chunks, 9, "dual norm1 must emit 9 chunks");
        assert!(dual.attn2.is_some(), "dual block must carry attn2");

        let std = JointBlock::new(&cfg, false, false, vb.pp("std")).unwrap();
        assert_eq!(std.norm1.n_chunks, 6, "standard norm1 must emit 6 chunks");
        assert!(std.attn2.is_none(), "standard block must NOT carry attn2");

        // The chunks really are produced in the documented order/width.
        let temb = Tensor::randn(0f32, 1f32, (1, cfg.inner_dim), &dev).unwrap();
        let chunks = dual.norm1.forward(&temb).unwrap();
        assert_eq!(chunks.len(), 9);
        for c in &chunks {
            assert_eq!(c.dims(), &[1, 1, cfg.inner_dim]);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::dual_block_norm1_emits_nine_chunks");
    }

    /// **The dual `attn2` path is NOT a no-op.** Build one dual block, run its forward (which adds the
    /// `gate_msa2 · attn2(...)` residual), then DROP its `attn2` (set to `None`) and run the same
    /// inputs again. The only behavioural difference between the two runs is the `attn2` residual, so
    /// a differing output proves the dual path actually executes and contributes (a vacuous/zero
    /// attn2 would leave the output unchanged). The norm1 9-chunk linear is identical across both
    /// runs (the extra `shift/scale/gate_msa2` chunks are only consumed when `attn2` is present).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn dual_attention_path_changes_output() {
        let dev = Device::Cpu;
        let cfg = tiny_dual_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        // Dual block (9-chunk norm1 + attn2).
        let mut block =
            JointBlock::new(&cfg, false, true, vb.pp("transformer_blocks").pp(0)).unwrap();
        assert!(block.attn2.is_some());

        let img = Tensor::randn(0f32, 1f32, (1, 4, cfg.inner_dim), &dev).unwrap();
        let txt = Tensor::randn(0f32, 1f32, (1, 6, cfg.inner_dim), &dev).unwrap();
        let temb = Tensor::randn(0f32, 1f32, (1, cfg.inner_dim), &dev).unwrap();

        // With attn2 active.
        let (img_dual, _) = block
            .forward(&img, &txt, &temb, candle_gen::ATTN_SCORES_BUDGET)
            .unwrap();
        // Drop attn2 and re-run with identical weights/inputs — the ONLY difference is the missing
        // image-only attention residual.
        block.attn2 = None;
        let (img_no_attn2, _) = block
            .forward(&img, &txt, &temb, candle_gen::ATTN_SCORES_BUDGET)
            .unwrap();

        let diff = (img_dual - img_no_attn2)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff > 1e-5,
            "dual attn2 path must change the image stream (diff={diff}); it is a no-op?"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::dual_attention_path_changes_output");
    }

    /// A small MMDiT-X (Medium-shaped) transformer with dual blocks runs end-to-end and produces a
    /// velocity with the latent's shape and non-vacuous magnitude.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn tiny_mmdit_x_forward_produces_latent_shape() {
        let dev = Device::Cpu;
        // 3 blocks, the first two dual (MMDiT-X), the last standard — exercises both code paths and
        // the dual/standard boundary like Medium's 13-dual / 11-standard split.
        let cfg = Sd3Config {
            dual_attention_layers: vec![0, 1],
            ..tiny_cfg()
        };
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = Sd3Transformer::new(&cfg, vb).unwrap();
        // The dual flag really propagated to the blocks.
        assert!(model.blocks[0].attn2.is_some());
        assert!(model.blocks[1].attn2.is_some());
        assert!(model.blocks[2].attn2.is_none());

        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 8, 8), &dev).unwrap();
        let ctx_seq = cfg.context_seq_len();
        let context =
            Tensor::randn(0f32, 1f32, (1, ctx_seq, cfg.joint_attention_dim), &dev).unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();

        let v = model.forward(&latent, &context, &pooled, &t).unwrap();
        assert_eq!(v.dims(), latent.dims());
        let max = v
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max > 0.0, "MMDiT-X velocity is vacuously zero?");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::tiny_mmdit_x_forward_produces_latent_shape");
    }

    // ---- Q4/Q8 quantization (sc-7879) -----------------------------------------------------------

    /// Build a tiny MMDiT and its full forward inputs (shared by the quant tests). The inner dim is
    /// bumped to 32 so every quantized contraction is at least one Q4_0/Q8_0 block wide.
    fn quant_harness(cfg: &Sd3Config) -> (VarMap, Tensor, Tensor, Tensor, Tensor) {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 8, 8), &dev).unwrap();
        let ctx_seq = cfg.context_seq_len();
        let context =
            Tensor::randn(0f32, 1f32, (1, ctx_seq, cfg.joint_attention_dim), &dev).unwrap();
        let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &dev).unwrap();
        let t = Tensor::full(0.5f32, 1, &dev).unwrap();
        (vm, latent, context, pooled, t)
    }

    /// A config like [`tiny_cfg`] but with inner=32 (one full Q4_0/Q8_0 block per contraction row).
    fn quant_cfg() -> Sd3Config {
        Sd3Config {
            inner_dim: 32,
            num_heads: 2,
            head_dim: 16,
            ..tiny_cfg()
        }
    }

    /// **Additive install on the SD3.5 MMDiT (sc-11105).** A bare-dotted diffusers LoRA over two real
    /// block-0 attention projections installs as forward-time residuals: the report counts both, the DiT
    /// forward shifts vs the un-adapted model, and no target is unresolved — proving the visitor's
    /// canonical paths line up with `adapters::resolve_targets`. Exercises the packed-tier install wiring
    /// on a dense-base fixture (the base-agnostic additive path is byte-equal on a packed base; the
    /// stays-packed property is proven at the `AdaptLinear` unit level).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn install_additive_lora_on_mmdit_applies_and_shifts() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use std::collections::HashMap as Map;
        let cfg = quant_cfg();
        let (vm, latent, context, pooled, t) = quant_harness(&cfg);
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let base = Sd3Transformer::new(&cfg, vb.clone()).unwrap();
        let mut adapted = Sd3Transformer::new(&cfg, vb).unwrap();

        let inner = cfg.inner_dim;
        let rank = 2usize;
        let mut map: Map<String, Tensor> = Map::new();
        // A per-target `(path, out_features)` set spanning the attention surface AND the newly-promoted
        // dense-kept leaves (the AdaLN-continuous head + a timestep-embedder linear) — proving the
        // AdaLN/embedder additive surface (sc-11105). Every target's `in_features` is `inner`.
        let targets: [(&str, usize); 4] = [
            ("transformer_blocks.0.attn.to_q", inner),
            ("transformer_blocks.0.attn.to_out.0", inner),
            ("time_text_embed.timestep_embedder.linear_2", inner), // square dense leaf
            ("norm_out.linear", 2 * inner),                        // AdaLN-continuous head
        ];
        for (path, out) in targets {
            map.insert(
                format!("{path}.lora_A.weight"),
                Tensor::randn(0f32, 0.5f32, (rank, inner), &dev).unwrap(),
            );
            map.insert(
                format!("{path}.lora_B.weight"),
                Tensor::randn(0f32, 0.5f32, (out, rank), &dev).unwrap(),
            );
        }
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().join("sc11105_sd3.safetensors");
        candle_gen::candle_core::safetensors::save(&map, &tmp).unwrap();
        let report = crate::adapters::install_additive(
            &mut adapted,
            &[AdapterSpec::new(tmp.clone(), 1.0, AdapterKind::Lora)],
        )
        .unwrap();
        assert_eq!(
            report.applied, 4,
            "attn (to_q + to_out.0) + AdaLN/embedder (norm_out.linear + timestep_embedder.linear_2) \
             residuals installed"
        );
        assert!(report.skipped_targets.is_empty(), "no unresolved targets");

        let y_base = base.forward(&latent, &context, &pooled, &t).unwrap();
        let y_adapt = adapted.forward(&latent, &context, &pooled, &t).unwrap();
        let shift = (y_adapt - y_base)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            shift > 1e-5,
            "additive LoRA did not shift the DiT forward ({shift})"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::install_additive_lora_on_mmdit_applies_and_shifts");
    }

    /// **Q8 forward is near-lossless; Q4 forward stays coherent** vs the dense MMDiT (CPU, random
    /// weights). Builds one transformer, captures the dense velocity, quantizes a *copy* of the same
    /// weights, and compares — the full-model analog of the per-linear `quant.rs` round-trip. Asserts
    /// finite output and a bounded cosine drop (not bit-equality).
    fn quant_forward_parity(quant: Quant, min_cos: f32) {
        let cfg = quant_cfg();
        let (vm, latent, context, pooled, t) = quant_harness(&cfg);
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        // Dense reference.
        let dense = Sd3Transformer::new(&cfg, vb.clone()).unwrap();
        let v_dense = dense.forward(&latent, &context, &pooled, &t).unwrap();

        // Quantized model over the SAME weights (re-read from the varmap), folded in place.
        let mut q = Sd3Transformer::new(&cfg, vb).unwrap();
        q.quantize(quant).unwrap();
        let v_q = q.forward(&latent, &context, &pooled, &t).unwrap();

        assert_eq!(v_q.dims(), v_dense.dims());
        for x in v_q.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(
                x.is_finite(),
                "{quant:?} MMDiT produced a non-finite velocity"
            );
        }
        let cos = tensor_cosine(&v_dense, &v_q) as f32;
        assert!(
            cos > min_cos,
            "{quant:?} MMDiT forward cosine {cos:.5} ≤ {min_cos} vs dense"
        );
        // Non-vacuous: the quantized velocity is not all-zero.
        let max = v_q
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max > 0.0, "{quant:?} velocity vacuously zero");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q8_mmdit_forward_is_near_lossless() {
        quant_forward_parity(Quant::Q8, 0.99);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::q8_mmdit_forward_is_near_lossless");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q4_mmdit_forward_stays_coherent() {
        quant_forward_parity(Quant::Q4, 0.85);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::q4_mmdit_forward_stays_coherent"
        );
    }

    // ---- CPU-stage → quantize_onto (sc-8504) ----------------------------------------------------

    /// **CPU-staged quantization is numerically identical to the in-place path.** Build two MMDiTs
    /// from the SAME varmap weights; quantize one in place (`quantize`) and the other via the
    /// CPU-stage entry point (`quantize_onto`, target = CPU here). Their forwards must be **bit-exact**
    /// — the load-time-peak optimization must not perturb a single bit (the quantizer routes the
    /// source through the CPU in both paths, so the `Q4_0`/`Q8_0` blocks are identical). Run for both
    /// Q4 and Q8 and across the standard + MMDiT-X (dual) configs.
    fn cpu_stage_matches_in_place(quant: Quant, cfg: &Sd3Config) {
        let dev = Device::Cpu;
        let (vm, latent, context, pooled, t) = quant_harness(cfg);
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        // In-place quantize (the original on-device path; here device == CPU).
        let mut in_place = Sd3Transformer::new(cfg, vb.clone()).unwrap();
        in_place.quantize(quant).unwrap();
        let v_in_place = in_place.forward(&latent, &context, &pooled, &t).unwrap();

        // CPU-stage quantize_onto the SAME device (the dense weight round-trips through the CPU either
        // way, so the resulting blocks must be bit-identical to the in-place fold).
        let mut staged = Sd3Transformer::new(cfg, vb).unwrap();
        staged.quantize_onto(quant, &dev).unwrap();
        let v_staged = staged.forward(&latent, &context, &pooled, &t).unwrap();

        // The staged projections really transitioned to the packed (Quantized) base.
        assert!(staged.blocks[0].attn.to_q.is_packed());

        let a = v_in_place.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = v_staged.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{quant:?} CPU-stage forward differs from in-place ({x} vs {y}) — not bit-exact"
            );
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cpu_stage_q4_bit_exact_vs_in_place() {
        cpu_stage_matches_in_place(Quant::Q4, &quant_cfg());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cpu_stage_q4_bit_exact_vs_in_place");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cpu_stage_q8_bit_exact_vs_in_place() {
        cpu_stage_matches_in_place(Quant::Q8, &quant_cfg());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cpu_stage_q8_bit_exact_vs_in_place");
    }

    /// The CPU-stage path also covers the MMDiT-X (dual-attention) config bit-exactly — its `attn2`
    /// projections + the 9-chunk AdaLN leaf migrate identically.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cpu_stage_dual_bit_exact_vs_in_place() {
        let cfg = Sd3Config {
            dual_attention_layers: vec![0, 1],
            ..quant_cfg()
        };
        cpu_stage_matches_in_place(Quant::Q4, &cfg);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cpu_stage_dual_bit_exact_vs_in_place");
    }

    /// `quantize_onto` is idempotent (a re-run is a no-op per `QLinear`) and the staged model still
    /// forwards finite output.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cpu_stage_is_idempotent_and_forwards() {
        let cfg = quant_cfg();
        let (vm, latent, context, pooled, t) = quant_harness(&cfg);
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut model = Sd3Transformer::new(&cfg, vb).unwrap();
        model.quantize_onto(Quant::Q8, &dev).unwrap();
        model.quantize_onto(Quant::Q8, &dev).unwrap(); // no-op, must not panic
        let v = model.forward(&latent, &context, &pooled, &t).unwrap();
        for x in v.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(x.is_finite());
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cpu_stage_is_idempotent_and_forwards");
    }

    /// **CUDA CPU-stage smoke (sc-8504).** Build the dense MMDiT on a **CPU** VarBuilder, then
    /// `quantize_onto` the GPU. Assert (a) the quantized leaves landed on the CUDA device with the
    /// expected `Q4_0`/`Q8_0` block dtype, (b) the dense-kept leaves (the patch-embed conv, the
    /// pos-embed table, an AdaLN modulation linear, a per-head q/k norm) are on the GPU too, and (c)
    /// the forward runs finite + non-zero on the GPU. This is the staging analog of the in-place
    /// `cuda_quant_forward_smoke`; it proves the dense projection never had to land on the GPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cuda_cpu_stage_quant_smoke() {
        use candle_gen::candle_core::quantized::GgmlDType;

        let gpu = Device::new_cuda(0).expect("CUDA device 0");
        let cpu = Device::Cpu;
        let cfg = quant_cfg();

        for quant in [Quant::Q4, Quant::Q8] {
            // Dense build on CPU (system RAM) — nothing on the GPU yet.
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &cpu);
            let mut model = Sd3Transformer::new(&cfg, vb).unwrap();
            model.quantize_onto(quant, &gpu).unwrap();

            // (a) A quantized projection is on the GPU at the expected block dtype. SD3.5 folds to the
            // sc-7702-safe dequant-dense arm, so the packed base's inner `QLinear` is a
            // `QuantWeight::Dequant(QTensor)` (reached via `AdaptLinear::base_qlinear`, sc-11105).
            match model.blocks[0].attn.to_q.base_qlinear() {
                Some(candle_gen::quant::QLinear::Quantized {
                    weight: candle_gen::quant::QuantWeight::Dequant(qt),
                    ..
                }) => {
                    assert!(qt.device().is_cuda(), "quantized leaf not on CUDA");
                    let expected = match quant {
                        Quant::Q4 => GgmlDType::Q4_0,
                        Quant::Q8 => GgmlDType::Q8_0,
                        // The loop above only exercises Q4/Q8; NVFP4 is not a GGUF fold target (it is
                        // served by Nvfp4Linear, sc-11042) so this arm is never reached here.
                        Quant::Nvfp4 | Quant::Fp8Rowwise => {
                            unreachable!("SD3.5 GGUF fold does not exercise NVFP4")
                        }
                    };
                    assert_eq!(qt.dtype(), expected, "wrong GGUF block dtype");
                }
                _ => panic!("attn.to_q did not quantize to the dequant-dense arm"),
            }

            // (b) Dense-kept leaves migrated to the GPU. The AdaLN/embedder linears are now the shared
            // residual-capable `QLinear` (sc-11105) which does not expose `.weight()`; their correct
            // migration is covered transitively by the finite-forward assert (c) below — a leaf left on
            // the CPU would device-mismatch-panic the GPU forward.
            assert!(model.pos_embed.proj.weight().device().is_cuda());
            assert!(model.pos_embed.pos_embed.device().is_cuda());
            if let Some(rn) = &model.blocks[0].attn.norm_q {
                assert!(rn.weight().device().is_cuda());
            }

            // (c) Forward runs finite + non-zero on the GPU.
            let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 8, 8), &gpu).unwrap();
            let ctx_seq = cfg.context_seq_len();
            let context =
                Tensor::randn(0f32, 1f32, (1, ctx_seq, cfg.joint_attention_dim), &gpu).unwrap();
            let pooled = Tensor::randn(0f32, 1f32, (1, cfg.pooled_dim), &gpu).unwrap();
            let t = Tensor::full(0.5f32, 1, &gpu).unwrap();
            let v = model.forward(&latent, &context, &pooled, &t).unwrap();
            let vals = v
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(vals.iter().all(|x| x.is_finite()), "{quant:?} non-finite");
            assert!(
                vals.iter().fold(0f32, |m, &x| m.max(x.abs())) > 0.0,
                "{quant:?} all-zero (dequant no-op?)"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::cuda_cpu_stage_quant_smoke");
    }

    /// `quantize` transitions the model's projections to the `Quantized` arm (idempotently): a second
    /// pass is a no-op, and the forward still runs finite afterward.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn quantize_is_idempotent_and_still_forwards() {
        let cfg = quant_cfg();
        let (vm, latent, context, pooled, t) = quant_harness(&cfg);
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut model = Sd3Transformer::new(&cfg, vb).unwrap();
        model.quantize(Quant::Q4).unwrap();
        model.quantize(Quant::Q4).unwrap(); // no-op, must not panic
                                            // The image q-projection of block 0 is now packed.
        assert!(model.blocks[0].attn.to_q.is_packed());
        let v = model.forward(&latent, &context, &pooled, &t).unwrap();
        for x in v.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!(x.is_finite());
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::quantize_is_idempotent_and_still_forwards");
    }
}

/// SW-6129: the SD3 / SD3.5 AdaLN sites are the shared fused composable-chain AdaLN.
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

    /// CPU: bit-identical to the former `modulate(&layer_norm(x)?, scale, shift)` for f32 / bf16 /
    /// f16 streams at SD3.5-large's hidden 2432, per-sample `[B, 1, D]` narrowed rows.
    #[test]
    fn ln_modulate_matches_the_former_layer_norm_and_modulate() {
        let dev = Device::Cpu;
        let d = 2432;
        let x32 = values(&[2, 16, d], 3, 3.0, 0.4, &dev);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let m = values(&[2, 1, 2 * d], 5, 0.5, 0.0, &dev)
                .to_dtype(dtype)
                .unwrap();
            let (scale, shift) = (m.narrow(2, 0, d).unwrap(), m.narrow(2, d, d).unwrap());
            let want = modulate(&layer_norm(&x).unwrap(), &scale, &shift).unwrap();
            let got = ln_modulate(&x, &scale, &shift).unwrap();
            assert_eq!(got.dtype(), dtype);
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// SW-6129 CUDA smoke: SD3.5 `ln_modulate` (bf16, 1024^2: 4096 image + 333 text tokens, hidden
    /// 2432, narrowed `[1, 1, D]` modulation rows) is fused (2 calls) and bit-identical to the
    /// switch-off chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = 2432;
        let bf = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
        let img = bf(values(&[1, 4096, d], 11, 3.0, 0.3, &dev));
        let txt = bf(values(&[1, 333, d], 12, 3.0, 0.3, &dev));
        let m = bf(values(&[1, 1, 2 * d], 13, 0.5, 0.0, &dev));
        let (scale, shift) = (m.narrow(2, 0, d).unwrap(), m.narrow(2, d, d).unwrap());
        assert_fused_and_bit_identical(
            "sd3 ln_modulate (bf16, [1,4096,2432] + [1,333,2432])",
            2,
            &|| {
                let a = ln_modulate(&img, &scale, &shift).unwrap();
                let b = ln_modulate(&txt, &scale, &shift).unwrap();
                Tensor::cat(&[&a, &b], 1).unwrap()
            },
        );
    }
}

/// Normalized Attention Guidance (SW-7519): SD3.5 declares its packed rows and calls the shared op.
#[cfg(test)]
mod nag_tests {
    use super::*;
    use candle_gen::candle_nn::VarMap;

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
    fn nag_layout_guides_only_image_rows() {
        let layout = nag_layout(4, 9, 4).unwrap();
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::positive(4),
                NagSpan::target(9),
                NagSpan::negative(4),
            ])
            .unwrap()
        );
        assert_eq!(layout.target_rows(), 9);
        assert!(nag_layout(4, 9, 0).is_err());
    }

    #[test]
    fn joined_rows_put_the_negative_caption_last() {
        let dev = Device::Cpu;
        let text = Tensor::arange(0f32, 5.0, &dev)
            .unwrap()
            .reshape((1, 1, 5, 1))
            .unwrap();
        let image = Tensor::arange(100f32, 102.0, &dev)
            .unwrap()
            .reshape((1, 1, 2, 1))
            .unwrap();
        assert_eq!(
            values(&join_rows(&text, &image, Some(3)).unwrap()),
            [0., 1., 2., 100., 101., 3., 4.]
        );
        assert_eq!(
            values(&join_rows(&text, &image, None).unwrap()),
            [0., 1., 2., 3., 4., 100., 101.]
        );
    }

    fn tiny(dual: bool) -> (Sd3Config, Sd3Transformer) {
        let cfg = Sd3Config {
            in_channels: 16,
            patch_size: 2,
            pos_embed_max_size: 8,
            inner_dim: 16,
            num_heads: 2,
            head_dim: 8,
            num_layers: 3,
            mlp_ratio: 2.0,
            qk_norm: true,
            context_pre_only_last: true,
            pooled_dim: 32,
            joint_attention_dim: 24,
            clip_l_dim: 8,
            clip_g_dim: 8,
            clip_concat_dim: 16,
            clip_seq_len: 3,
            t5_seq_len: 2,
            t5_dim: 24,
            timestep_channels: 16,
            dual_attention_layers: if dual { vec![0] } else { Vec::new() },
        };
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
        let model = Sd3Transformer::new(&cfg, vb).unwrap();
        (cfg, model)
    }

    /// The learned proof on Large- and Medium-shaped (MMDiT-X, image-only `attn2`) stacks: NAG off is
    /// the ordinary forward bit for bit; identical captions reproduce it; a real negative caption
    /// moves only the image rows of a joint block, each caption reading exactly what it reads alone.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_image_rows_of_tiny_sd3_mmdits() {
        let dev = Device::Cpu;
        for dual in [false, true] {
            let (cfg, model) = tiny(dual);
            let ctx = cfg.context_seq_len();
            let latent = Tensor::randn(0f32, 0.5, (1, cfg.in_channels, 6, 6), &dev).unwrap();
            let pos = Tensor::randn(0f32, 0.5, (1, ctx, cfg.joint_attention_dim), &dev).unwrap();
            let neg = Tensor::randn(0f32, 0.5, (1, ctx, cfg.joint_attention_dim), &dev).unwrap();
            let pooled = Tensor::randn(0f32, 0.5, (1, cfg.pooled_dim), &dev).unwrap();
            let t = Tensor::full(500f32, 1, &dev).unwrap();
            let cancel = candle_gen::gen_core::CancelFlag::default();
            let on = config(4.0);
            let nag = Some(Sd3Nag {
                config: &on,
                positive_rows: ctx,
            });

            let ordinary = __model_proof_output!(
                model.forward_with_memory(&latent, &pos, &pooled, &t, None, &cancel)
            )
            .unwrap();
            let off = model
                .forward_guided(&latent, &pos, &pooled, &t, None, &cancel, None)
                .unwrap();
            assert_eq!(values(&off), values(&ordinary), "NAG off (dual={dual})");

            let same = model
                .forward_guided(
                    &latent,
                    &Tensor::cat(&[&pos, &pos], 1).unwrap(),
                    &pooled,
                    &t,
                    None,
                    &cancel,
                    nag,
                )
                .unwrap();
            assert!(
                max_diff(&same, &ordinary) < 1e-4,
                "identical captions (dual={dual})"
            );

            let both = Tensor::cat(&[&pos, &neg], 1).unwrap();
            let guided = model
                .forward_guided(&latent, &both, &pooled, &t, None, &cancel, nag)
                .unwrap();
            assert!(
                max_diff(&guided, &ordinary) > 1e-4,
                "NAG moves the image (dual={dual})"
            );
            let bounded = model
                .forward_guided(&latent, &both, &pooled, &t, Some(19), &cancel, nag)
                .unwrap();
            assert!(
                max_diff(&bounded, &guided) < 1e-5,
                "bounded NAG (dual={dual})"
            );

            // Block level: only image rows are guided; each caption reads its own branch.
            let temb = model.time_text_embed.forward(&t, &pooled).unwrap();
            let (img, _, _) = model.pos_embed.forward(&latent).unwrap();
            let p_txt = Tensor::randn(0f32, 0.5, (1, 3, cfg.inner_dim), &dev).unwrap();
            let n_txt = Tensor::randn(0f32, 0.5, (1, 2, cfg.inner_dim), &dev).unwrap();
            let layout = nag_layout(3, img.dim(1).unwrap(), 2).unwrap();
            let call = NagCall {
                attn: AttnNag {
                    layout: &layout,
                    config: &on,
                },
                positive_rows: 3,
                cancel: &cancel,
            };
            let block = &model.blocks[0];
            let (g_img, g_txt) = block
                .forward_guided(
                    &img,
                    &Tensor::cat(&[&p_txt, &n_txt], 1).unwrap(),
                    &temb,
                    usize::MAX,
                    Some(call),
                )
                .unwrap();
            let (p_img, p_out) = block.forward(&img, &p_txt, &temb, usize::MAX).unwrap();
            let (_, n_out) = block.forward(&img, &n_txt, &temb, usize::MAX).unwrap();
            assert!(max_diff(&g_txt.narrow(1, 0, 3).unwrap(), &p_out) < 1e-4);
            assert!(max_diff(&g_txt.narrow(1, 3, 2).unwrap(), &n_out) < 1e-4);
            assert!(
                max_diff(&g_img, &p_img) > 1e-4,
                "image rows are guided (dual={dual})"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::nag_tests::nag_guides_only_image_rows_of_tiny_sd3_mmdits");
    }
}
