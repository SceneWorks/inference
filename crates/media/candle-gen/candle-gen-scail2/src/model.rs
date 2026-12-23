//! The SCAIL-2 DiT forward (`SCAIL2Model.forward`, upstream `wan/modules/model_scail2.py`).
//!
//! SCAIL-2 is a Wan2.1-14B **I2V** diffusion backbone with Bernini-family **packed-token**
//! conditioning. Each denoise step assembles one self-attention sequence from up to four token chunks
//! — `[additional_ref | ref | video | pose]` — embeds them through three Conv3d patch stems (latent /
//! pose / 28-channel color-coded mask, the mask & pose embeds *added* onto the latent embeds), applies
//! a per-chunk 3-axis RoPE (the [`crate::rope::ScailRope`] shifts; `replace_flag` toggles the
//! reference H-shift between animation and cross-identity replacement), runs the Wan blocks with
//! **I2V image cross-attention** (CLIP image tokens via `k_img`/`v_img` alongside the UMT5 text
//! tokens), and finally keeps only the video tokens (`unpatchify` at `offset = additional_ref + ref`).
//!
//! On CUDA the block projections and attention run in **bf16** (`BLOCK_DTYPE`), the checkpoint's own
//! dtype and the one FlashAttention accepts. The residual stream, norms, AdaLN modulation, embedders
//! and output head stay f32. The bf16 NaN of sc-5446 is an MLX quantized-matmul finding; it does not
//! occur on this lane at the same token length (832x480, 81 frames). The `Conv3d` patch weights
//! `[out, in, 1, 2, 2]` are read as `[out, in·4]` Linears via `crate::common::conv_as_linear`.

use candle_gen::candle_core::{DType, Device, Result, Tensor};
use candle_gen::candle_nn::{Linear, Module, VarBuilder};
use candle_gen::quant::QLinear;
use candle_gen::rope::GeometryCache;
use candle_gen_wan::rope::apply_rope;

use crate::common::{
    conv_as_linear, linear, ln_affine, packed_linear, patchify, rms, sdpa, unpatchify,
};
use crate::config::Scail2Config;
use crate::rope::ScailRope;
use candle_gen::gen_core::nag::NagLayout;
use candle_gen::gen_core::NagConfig;

/// `nn.LayerNorm` default eps (the `img_emb` MLPProj LayerNorms). The DiT's own `WanLayerNorm` uses
/// `cfg.eps` (1e-6) instead.
const IMG_LN_EPS: f64 = 1e-5;

/// Dtype the block projections and attention hold and compute in on CUDA, the lane that ships this
/// provider. The memory contract prices the DiT from the same constant.
pub(crate) const BLOCK_DTYPE: DType = DType::BF16;

/// [`BLOCK_DTYPE`] on CUDA; f32 on any other device, where bf16 has no fast kernels.
fn block_dtype(device: &Device) -> DType {
    if device.is_cuda() {
        BLOCK_DTYPE
    } else {
        DType::F32
    }
}

/// Whether DiT checkpoint tensor `name` is held at [`BLOCK_DTYPE`]: every `blocks.*` leaf except the
/// AdaLN table and the affine `norm3`, which [`Block`] reads at the f32 of the residual stream.
pub(crate) fn is_block_compute_tensor(name: &str) -> bool {
    name.starts_with("blocks.") && !name.ends_with(".modulation") && !name.contains(".norm3.")
}

/// The SCAIL-2 AdaLN `modulate(ln_no_affine(x), scale, shift)` — the f32 non-affine LayerNorm
/// (`common::ln_no_affine`, now the test oracle) modulated in f32 by `[1,1,dim]` rows — as the shared fused AdaLN over that exact
/// composable chain (SW-6129): one launch on CUDA, the chain itself elsewhere.
fn scail_adaln(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(eps).modulate_in(DType::F32);
    candle_gen::modulate::adaln_chain(x, &spec, scale, shift)
}

/// Gated residual `x + y·gate`.
fn gated(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    x.broadcast_add(&y.broadcast_mul(gate)?)
}

/// Wan self-attention with qk-RMSNorm and 3-axis RoPE, over the full packed sequence.
struct SelfAttn {
    q: QLinear,
    k: QLinear,
    v: QLinear,
    o: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    n: usize,
    d: usize,
    scale: f64,
    eps: f64,
}

impl SelfAttn {
    fn new(vb: &VarBuilder, cfg: &Scail2Config) -> Result<Self> {
        let head_dim = cfg.head_dim();
        Ok(Self {
            q: packed_linear(cfg.dim, cfg.dim, vb, "q")?,
            k: packed_linear(cfg.dim, cfg.dim, vb, "k")?,
            v: packed_linear(cfg.dim, cfg.dim, vb, "v")?,
            o: packed_linear(cfg.dim, cfg.dim, vb, "o")?,
            norm_q: vb.pp("norm_q").get(cfg.dim, "weight")?,
            norm_k: vb.pp("norm_k").get(cfg.dim, "weight")?,
            n: cfg.num_heads,
            d: head_dim,
            scale: (head_dim as f64).powf(-0.5),
            eps: cfg.eps,
        })
    }

    /// `x`: `[1, L, dim]` (the block dtype, already adaLN-modulated). `cos`/`sin`: `[L, half_d]` (f32).
    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let (n, d) = (self.n, self.d);
        let q = rms(&self.q.forward(x)?, &self.norm_q, self.eps)?;
        let k = rms(&self.k.forward(x)?, &self.norm_k, self.eps)?;
        let v = self.v.forward(x)?;
        let to_heads = |t: &Tensor| -> Result<Tensor> {
            t.reshape((b, s, n, d))?.transpose(1, 2)?.contiguous()
        };
        let q = apply_rope(&to_heads(&q)?, cos, sin)?;
        let k = apply_rope(&to_heads(&k)?, cos, sin)?;
        let v = to_heads(&v)?;
        let out = sdpa(&q, &k, &v, self.scale)?;
        let out = out.transpose(1, 2)?.reshape((b, s, n * d))?;
        self.o.forward(&out)
    }
}

/// Wan **I2V** cross-attention: text tokens through `k`/`v`, CLIP image tokens through `k_img`/`v_img`;
/// the two attention outputs are summed before the output projection.
struct CrossAttnI2V {
    q: QLinear,
    k: QLinear,
    v: QLinear,
    o: QLinear,
    k_img: QLinear,
    v_img: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    norm_k_img: Tensor,
    n: usize,
    d: usize,
    scale: f64,
    eps: f64,
}

impl CrossAttnI2V {
    fn new(vb: &VarBuilder, cfg: &Scail2Config) -> Result<Self> {
        let head_dim = cfg.head_dim();
        Ok(Self {
            q: packed_linear(cfg.dim, cfg.dim, vb, "q")?,
            k: packed_linear(cfg.dim, cfg.dim, vb, "k")?,
            v: packed_linear(cfg.dim, cfg.dim, vb, "v")?,
            o: packed_linear(cfg.dim, cfg.dim, vb, "o")?,
            k_img: packed_linear(cfg.dim, cfg.dim, vb, "k_img")?,
            v_img: packed_linear(cfg.dim, cfg.dim, vb, "v_img")?,
            norm_q: vb.pp("norm_q").get(cfg.dim, "weight")?,
            norm_k: vb.pp("norm_k").get(cfg.dim, "weight")?,
            norm_k_img: vb.pp("norm_k_img").get(cfg.dim, "weight")?,
            n: cfg.num_heads,
            d: head_dim,
            scale: (head_dim as f64).powf(-0.5),
            eps: cfg.eps,
        })
    }

    /// `x`: `[1, L, dim]`. `text_ctx`: `[1, L_text, dim]`. `img_ctx`: `[1, L_img, dim]`. All three,
    /// and the NAG negative caption, are at the block dtype.
    /// With `nag` the text term is guided by the shared NAG op over the positive then negative
    /// caption keys on the generated video rows (SW-7522); the image term stays unguided.
    fn forward(
        &self,
        x: &Tensor,
        text_ctx: &Tensor,
        img_ctx: &Tensor,
        nag: Option<&CrossNag<'_>>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let (n, d) = (self.n, self.d);
        let to_heads = |t: &Tensor, len: usize| -> Result<Tensor> {
            t.reshape((b, len, n, d))?.transpose(1, 2)?.contiguous()
        };
        let q = to_heads(&rms(&self.q.forward(x)?, &self.norm_q, self.eps)?, s)?;
        let lt = text_ctx.dim(1)?;
        let li = img_ctx.dim(1)?;
        let k = to_heads(
            &rms(&self.k.forward(text_ctx)?, &self.norm_k, self.eps)?,
            lt,
        )?;
        let v = to_heads(&self.v.forward(text_ctx)?, lt)?;
        let k_img = to_heads(
            &rms(&self.k_img.forward(img_ctx)?, &self.norm_k_img, self.eps)?,
            li,
        )?;
        let v_img = to_heads(&self.v_img.forward(img_ctx)?, li)?;
        let flat = |o: Tensor| -> Result<Tensor> { o.transpose(1, 2)?.reshape((b, s, n * d)) };
        let x_txt = match nag {
            Some(nag) => {
                use candle_gen::attention::{
                    attend_nag, attention_budget_from_usize, AttnInputs, AttnPolicy,
                };
                let ln = nag.negative.dim(1)?;
                let k_neg = to_heads(
                    &rms(&self.k.forward(&nag.negative)?, &self.norm_k, self.eps)?,
                    ln,
                )?;
                let v_neg = to_heads(&self.v.forward(&nag.negative)?, ln)?;
                let k = Tensor::cat(&[&k, &k_neg], 2)?;
                let v = Tensor::cat(&[&v, &v_neg], 2)?;
                let mut policy = AttnPolicy::dense().with_budget(attention_budget_from_usize(
                    crate::common::attn_scores_budget(),
                ));
                policy.scale =
                    candle_gen::gen_core::attention::AttnScale::Explicit(self.scale as f32);
                let inputs =
                    AttnInputs::new(&q, &k, &v).with_nag(candle_gen::gen_core::nag::AttnNag {
                        layout: &nag.layout,
                        config: nag.config,
                    });
                flat(
                    attend_nag("scail2", inputs, policy)
                        .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?,
                )?
            }
            None => flat(sdpa(&q, &k, &v, self.scale)?)?,
        };
        let x_img = flat(sdpa(&q, &k_img, &v_img, self.scale)?)?;
        self.o.forward(&(x_txt + x_img)?)
    }
}

/// The NAG operands of one SCAIL-2 forward (SW-7522): the projected negative caption, the declared
/// rows over the packed `[extra references | reference | video | pose]` tokens, and the controls.
struct CrossNag<'a> {
    negative: Tensor,
    layout: NagLayout,
    config: &'a NagConfig,
}

/// NAG on one SCAIL-2 denoise forward (SW-7522). Only the generated video tokens are guided: the
/// reference-character, extra-character and driving-pose tokens and the `history_frames` clean
/// history frames of a continuation window keep the positive result.
#[derive(Clone, Copy)]
pub struct Scail2Nag<'a> {
    /// Raw UMT5 embeddings of the NAG negative prompt `[L_text, 4096]`.
    pub negative_context: &'a Tensor,
    /// The resolved controls.
    pub config: &'a NagConfig,
    /// Leading clean-history latent frames of this window.
    pub history_frames: usize,
}

/// One Wan attention block: adaLN-6vec modulation → self-attn (gated residual) → affine-LN +
/// I2V cross-attn → adaLN FFN (gated residual).
struct Block {
    modulation: Tensor, // [1, 6, dim] f32
    self_attn: SelfAttn,
    cross: CrossAttnI2V,
    norm3_w: Tensor,
    norm3_b: Tensor,
    ffn0: QLinear,
    ffn2: QLinear,
    eps: f64,
}

impl Block {
    /// `vb` is f32; the projections are read through it at [`block_dtype`].
    fn new(vb: &VarBuilder, cfg: &Scail2Config) -> Result<Self> {
        let compute = vb.clone().to_dtype(block_dtype(vb.device()));
        Ok(Self {
            modulation: vb.get((1, 6, cfg.dim), "modulation")?,
            self_attn: SelfAttn::new(&compute.pp("self_attn"), cfg)?,
            cross: CrossAttnI2V::new(&compute.pp("cross_attn"), cfg)?,
            norm3_w: vb.pp("norm3").get(cfg.dim, "weight")?,
            norm3_b: vb.pp("norm3").get(cfg.dim, "bias")?,
            ffn0: packed_linear(cfg.dim, cfg.ffn_dim, &compute.pp("ffn"), "0")?,
            ffn2: packed_linear(cfg.ffn_dim, cfg.dim, &compute.pp("ffn"), "2")?,
            eps: cfg.eps,
        })
    }

    /// `x`: `[1, L, dim]` (f32). `e0`: `[1, 6, dim]` (f32, time modulation). The contexts are already
    /// at the block dtype; each branch casts its input down and its result back to f32.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        e0: &Tensor,
        text_ctx: &Tensor,
        img_ctx: &Tensor,
        nag: Option<&CrossNag<'_>>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let dt = block_dtype(x.device());
        let m = self.modulation.broadcast_add(e0)?; // [1, 6, dim]
        let p = |i: usize| -> Result<Tensor> { m.narrow(1, i, 1) }; // [1, 1, dim]

        // self-attention
        let x_mod = scail_adaln(x, self.eps, &p(1)?, &p(0)?)?;
        let y = self
            .self_attn
            .forward(&x_mod.to_dtype(dt)?, cos, sin)?
            .to_dtype(DType::F32)?;
        let x = gated(x, &y, &p(2)?)?;
        // cross-attention (affine LN, ungated)
        let x_cross = ln_affine(&x, &self.norm3_w, &self.norm3_b, self.eps)?;
        let cx = self
            .cross
            .forward(&x_cross.to_dtype(dt)?, text_ctx, img_ctx, nag)?
            .to_dtype(DType::F32)?;
        let x = (x + cx)?;
        // feed-forward
        let x_mod = scail_adaln(&x, self.eps, &p(4)?, &p(3)?)?;
        let y = self
            .ffn2
            .forward(&self.ffn0.forward(&x_mod.to_dtype(dt)?)?.gelu()?)?
            .to_dtype(DType::F32)?;
        gated(&x, &y, &p(5)?)
    }
}

/// All conditioning tensors for one denoise-step forward. Spatial dims are latent (`vae_stride`-down)
/// dims; channel counts are `vae_z_dim` (16) for latents and `mask_dim` (28) for masks. All f32.
pub struct Scail2Inputs<'a> {
    /// Noisy video latent `[16, T, H, W]`.
    pub x: &'a Tensor,
    /// Reference-character latent `[16, 1, H, W]`.
    pub ref_latent: &'a Tensor,
    /// Reference mask latent `[28, 1+T, H, W]`.
    pub ref_masks: &'a Tensor,
    /// Driving-pose latent `[16, T, H/2, W/2]` (half spatial res).
    pub pose_latent: &'a Tensor,
    /// Driving-mask latent `[28, T, H/2, W/2]`.
    pub driving_masks: &'a Tensor,
    /// Clean-history mask `[4, T, H, W]` (segment > 0); `None` appends the i2v zero-mask.
    pub history_mask: Option<&'a Tensor>,
    /// Extra-character latents `[16, n, H, W]` (multi-reference); `None` for single reference.
    pub additional_ref_latent: Option<&'a Tensor>,
    /// Extra-character mask latents `[28, n, H, W]`; required iff `additional_ref_latent` is set.
    pub additional_ref_masks: Option<&'a Tensor>,
    /// CLIP image features `[1, 257, 1280]` from the open-CLIP XLM-RoBERTa ViT-H/14 visual tower.
    pub clip_fea: &'a Tensor,
    /// UMT5 text embeddings `[L_text, 4096]`.
    pub context: &'a Tensor,
    /// Diffusion timestep.
    pub t: f64,
    /// `true` = cross-identity replacement (ref H-shift 120), `false` = animation (H-shift 0).
    pub replace_flag: bool,
    /// NAG on the text cross-attention (SW-7522); `None` is the ordinary forward.
    pub nag: Option<Scail2Nag<'a>>,
}

struct Scail2DeferredBlockStream {
    blocks_vb: VarBuilder<'static>,
    window: usize,
    cancel: candle_gen::gen_core::runtime::CancelFlag,
}

/// The loaded SCAIL-2 DiT.
pub struct Scail2Dit {
    patch_embedding: Linear,
    patch_embedding_pose: Linear,
    patch_embedding_mask: Linear,
    text_embedding_0: Linear,
    text_embedding_2: Linear,
    time_embedding_0: Linear,
    time_embedding_2: Linear,
    time_projection: Linear,
    img_ln0_w: Tensor,
    img_ln0_b: Tensor,
    img_emb_1: Linear,
    img_emb_3: Linear,
    img_ln4_w: Tensor,
    img_ln4_b: Tensor,
    blocks: Vec<Block>,
    block_stream: Option<Scail2DeferredBlockStream>,
    head_modulation: Tensor, // [1, 2, dim] f32
    head: Linear,
    rope: ScailRope,
    cfg: Scail2Config,
    device: Device,
    /// Per-render RoPE-table cache (sc-8992). The packed `[additional_ref | ref | video | pose]`
    /// `(cos, sin)` tables depend only on the fixed patch-grid geometry `(rope_t, rope_h, rope_w)`, the
    /// additional-reference count, and the H-shift — not on σ / the current latent — so they are
    /// identical across every denoise step (×2 under CFG) within a segment, and rebuild only when the
    /// segment geometry changes (single slot).
    rope_cache: GeometryCache<ScailRopeGeom, (Tensor, Tensor)>,
}

/// `(rope_t, rope_h, rope_w, addref_count, h_shift)` — the per-segment RoPE geometry.
type ScailRopeGeom = (usize, usize, usize, usize, usize);

impl Scail2Dit {
    /// All independently owned block projection weights. RoPE caches, activations and
    /// uncounted non-block weights cannot be credited as these retained allocations.
    pub(crate) fn resident_block_weight_bytes(&self) -> usize {
        self.blocks
            .iter()
            .flat_map(|block| {
                [
                    &block.self_attn.q,
                    &block.self_attn.k,
                    &block.self_attn.v,
                    &block.self_attn.o,
                    &block.cross.q,
                    &block.cross.k,
                    &block.cross.v,
                    &block.cross.o,
                    &block.cross.k_img,
                    &block.cross.v_img,
                    &block.ffn0,
                    &block.ffn2,
                ]
            })
            .map(QLinear::resident_weight_bytes)
            .sum()
    }

    /// Load the DiT from a `VarBuilder` over the converted `SCAIL2Model` parameters (raw param names:
    /// `patch_embedding{,_pose,_mask}`, `blocks.{i}.{self_attn,cross_attn,...}`, `img_emb.proj.*`,
    /// `time_*`, `text_embedding.*`, `head.*`). The `VarBuilder` should be f32; the blocks
    /// read their projections through it at their own compute dtype.
    pub fn new(vb: VarBuilder, cfg: &Scail2Config) -> Result<Self> {
        let p3 = [cfg.patch.0, cfg.patch.1, cfg.patch.2];
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::new(&vb.pp("blocks").pp(i), cfg)?);
        }
        Ok(Self {
            patch_embedding: conv_as_linear(
                cfg.dim,
                cfg.in_dim,
                &p3,
                "patch_embedding.weight",
                Some("patch_embedding.bias"),
                &vb,
            )?,
            patch_embedding_pose: conv_as_linear(
                cfg.dim,
                cfg.in_dim,
                &p3,
                "patch_embedding_pose.weight",
                Some("patch_embedding_pose.bias"),
                &vb,
            )?,
            patch_embedding_mask: conv_as_linear(
                cfg.dim,
                cfg.mask_dim,
                &p3,
                "patch_embedding_mask.weight",
                Some("patch_embedding_mask.bias"),
                &vb,
            )?,
            text_embedding_0: linear(cfg.text_dim, cfg.dim, vb.pp("text_embedding").pp("0"))?,
            text_embedding_2: linear(cfg.dim, cfg.dim, vb.pp("text_embedding").pp("2"))?,
            time_embedding_0: linear(cfg.freq_dim, cfg.dim, vb.pp("time_embedding").pp("0"))?,
            time_embedding_2: linear(cfg.dim, cfg.dim, vb.pp("time_embedding").pp("2"))?,
            time_projection: linear(cfg.dim, 6 * cfg.dim, vb.pp("time_projection").pp("1"))?,
            img_ln0_w: vb.pp("img_emb").pp("proj").pp("0").get(1280, "weight")?,
            img_ln0_b: vb.pp("img_emb").pp("proj").pp("0").get(1280, "bias")?,
            // Wan-I2V `img_emb` MLPProj (`proj.0` LN → `proj.1` Linear → GELU → `proj.3` Linear →
            // `proj.4` LN): the intermediate Linear keeps the CLIP width (1280→1280); only `proj.3`
            // projects up to the DiT `dim` (1280→5120). (Both were mis-sized to `dim` before, which the
            // real-weight load rejected — the checkpoint has `proj.1 = [1280,1280]`, `proj.3 = [5120,1280]`.)
            img_emb_1: linear(1280, 1280, vb.pp("img_emb").pp("proj").pp("1"))?,
            img_emb_3: linear(1280, cfg.dim, vb.pp("img_emb").pp("proj").pp("3"))?,
            img_ln4_w: vb.pp("img_emb").pp("proj").pp("4").get(cfg.dim, "weight")?,
            img_ln4_b: vb.pp("img_emb").pp("proj").pp("4").get(cfg.dim, "bias")?,
            blocks,
            block_stream: None,
            head_modulation: vb.pp("head").get((1, 2, cfg.dim), "modulation")?,
            head: linear(
                cfg.dim,
                cfg.out_dim * cfg.patch.0 * cfg.patch.1 * cfg.patch.2,
                vb.pp("head").pp("head"),
            )?,
            rope: ScailRope::new(cfg.head_dim()),
            cfg: cfg.clone(),
            device: vb.device().clone(),
            rope_cache: GeometryCache::new(1),
        })
    }

    /// Build the SCAIL-2 DiT with **deferred block materialization** (`SW-7440`,
    /// BoundedTransformerResidency): embeds and output head stay resident while `blocks.*` stream
    /// `window` blocks at a time via [`candle_gen::block_stack::run_streamed`].
    pub fn new_deferred(
        vb: VarBuilder<'static>,
        cfg: &Scail2Config,
        window: usize,
        cancel: candle_gen::gen_core::runtime::CancelFlag,
    ) -> Result<Self> {
        if window == 0 {
            return Err(candle_gen::candle_core::Error::Msg(
                "scail2: transformer block-stream window must be >= 1".into(),
            ));
        }
        let p3 = [cfg.patch.0, cfg.patch.1, cfg.patch.2];
        Ok(Self {
            patch_embedding: conv_as_linear(
                cfg.dim,
                cfg.in_dim,
                &p3,
                "patch_embedding.weight",
                Some("patch_embedding.bias"),
                &vb,
            )?,
            patch_embedding_pose: conv_as_linear(
                cfg.dim,
                cfg.in_dim,
                &p3,
                "patch_embedding_pose.weight",
                Some("patch_embedding_pose.bias"),
                &vb,
            )?,
            patch_embedding_mask: conv_as_linear(
                cfg.dim,
                cfg.mask_dim,
                &p3,
                "patch_embedding_mask.weight",
                Some("patch_embedding_mask.bias"),
                &vb,
            )?,
            text_embedding_0: linear(cfg.text_dim, cfg.dim, vb.pp("text_embedding").pp("0"))?,
            text_embedding_2: linear(cfg.dim, cfg.dim, vb.pp("text_embedding").pp("2"))?,
            time_embedding_0: linear(cfg.freq_dim, cfg.dim, vb.pp("time_embedding").pp("0"))?,
            time_embedding_2: linear(cfg.dim, cfg.dim, vb.pp("time_embedding").pp("2"))?,
            time_projection: linear(cfg.dim, 6 * cfg.dim, vb.pp("time_projection").pp("1"))?,
            img_ln0_w: vb.pp("img_emb").pp("proj").pp("0").get(1280, "weight")?,
            img_ln0_b: vb.pp("img_emb").pp("proj").pp("0").get(1280, "bias")?,
            img_emb_1: linear(1280, 1280, vb.pp("img_emb").pp("proj").pp("1"))?,
            img_emb_3: linear(1280, cfg.dim, vb.pp("img_emb").pp("proj").pp("3"))?,
            img_ln4_w: vb.pp("img_emb").pp("proj").pp("4").get(cfg.dim, "weight")?,
            img_ln4_b: vb.pp("img_emb").pp("proj").pp("4").get(cfg.dim, "bias")?,
            blocks: Vec::new(),
            block_stream: Some(Scail2DeferredBlockStream {
                blocks_vb: vb.pp("blocks"),
                window,
                cancel,
            }),
            head_modulation: vb.pp("head").get((1, 2, cfg.dim), "modulation")?,
            head: linear(
                cfg.dim,
                cfg.out_dim * cfg.patch.0 * cfg.patch.1 * cfg.patch.2,
                vb.pp("head").pp("head"),
            )?,
            rope: ScailRope::new(cfg.head_dim()),
            cfg: cfg.clone(),
            device: vb.device().clone(),
            rope_cache: GeometryCache::new(1),
        })
    }

    /// Declarative [`candle_gen::block_stack::BlockStackLayout`] for this SCAIL-2 DiT (`SW-7440`).
    pub fn block_stack_layout(&self) -> candle_gen::block_stack::BlockStackLayout {
        candle_gen::block_stack::BlockStackLayout::single_group(
            "scail2_dit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "blocks",
                "blocks.",
                candle_gen::block_stack::BlockGroupKind::CrossAttention,
                self.cfg.num_layers,
            )
            .with_streamable(true),
        )
    }

    /// Build (or reuse) the packed `[additional_ref | ref | video | pose]` RoPE `(cos, sin)` tables for
    /// this render's fixed geometry (sc-8992). Recomputed only when `(rope_t, rope_h, rope_w,
    /// addref_count, h_shift)` changes (e.g. a new segment); otherwise the Arc-backed handles are
    /// cloned. The chunk assembly is identical to computing it inline, so every step is byte-identical.
    #[allow(clippy::too_many_arguments)]
    fn rope_tables(
        &self,
        rope_t: usize,
        rope_h: usize,
        rope_w: usize,
        addref_count: usize,
        h_shift: usize,
    ) -> Result<(Tensor, Tensor)> {
        let key = (rope_t, rope_h, rope_w, addref_count, h_shift);
        self.rope_cache.get_or_build(key, || {
            let dev = &self.device;
            let base_video_shift = 1usize;
            let mut cos_list: Vec<Tensor> = Vec::new();
            let mut sin_list: Vec<Tensor> = Vec::new();

            if addref_count > 0 {
                let (c, s) =
                    self.rope
                        .chunk((addref_count, rope_h, rope_w), (0, h_shift, 0), false, dev)?;
                cos_list.push(c);
                sin_list.push(s);
            }

            // ref+video tokens (one block); RoPE splits ref (1 frame) and video (rope_t frames).
            let (rc, rs) =
                self.rope
                    .chunk((1, rope_h, rope_w), (addref_count, h_shift, 0), false, dev)?;
            let (vc, vs) = self.rope.chunk(
                (rope_t, rope_h, rope_w),
                (base_video_shift + addref_count, 0, 0),
                false,
                dev,
            )?;
            cos_list.push(rc);
            cos_list.push(vc);
            sin_list.push(rs);
            sin_list.push(vs);

            // pose tokens (W-shifted, freq avg-pool downsampled).
            let (pc, psn) = self.rope.chunk(
                (rope_t, rope_h, rope_w),
                (base_video_shift + addref_count, 0, self.cfg.pose_w_shift),
                true,
                dev,
            )?;
            cos_list.push(pc);
            sin_list.push(psn);

            let cos_refs: Vec<&Tensor> = cos_list.iter().collect();
            let sin_refs: Vec<&Tensor> = sin_list.iter().collect();
            let cos = Tensor::cat(&cos_refs, 0)?; // [L_total, half_d]
            let sin = Tensor::cat(&sin_refs, 0)?;
            Ok((cos, sin))
        })
    }

    /// Number of transformer blocks (40 for the 14B).
    pub fn num_blocks(&self) -> usize {
        self.cfg.num_layers
    }

    /// The device the DiT weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Sinusoidal timestep embedding → `(e, e0)`: `e` `[1, dim]` (head modulation), `e0` `[1, 6, dim]`
    /// (block modulation). Built in f64 then cast to f32, matching upstream `sinusoidal_embedding_1d`.
    fn time_embed(
        &self,
        t: f64,
        dev: &candle_gen::candle_core::Device,
    ) -> Result<(Tensor, Tensor)> {
        let freq_dim = self.cfg.freq_dim;
        let half = freq_dim / 2;
        let mut emb = vec![0f32; freq_dim];
        for j in 0..half {
            let ang = t * 10000f64.powf(-(j as f64) / half as f64);
            emb[j] = ang.cos() as f32;
            emb[half + j] = ang.sin() as f32;
        }
        let sin_emb = Tensor::from_vec(emb, (1, freq_dim), dev)?;
        let e = __model_proof_output!(self
            .time_embedding_2
            .forward(&__model_proof_output!(self.time_embedding_0.forward(&sin_emb))?.silu()?))?;
        let e0 = __model_proof_output!(self.time_projection.forward(&e.silu()?))?.reshape((
            1,
            6,
            self.cfg.dim,
        ))?;
        Ok((e, e0))
    }

    /// UMT5 text embeddings `[L, 4096]` → `[1, text_len, dim]` (zero-padded to `text_len`).
    fn embed_text(&self, context: &Tensor) -> Result<Tensor> {
        let text_len = self.cfg.text_len;
        let (l, td) = context.dims2()?;
        let ctx = if l < text_len {
            let pad = Tensor::zeros((text_len - l, td), context.dtype(), context.device())?;
            Tensor::cat(&[context, &pad], 0)?
        } else if l > text_len {
            context.narrow(0, 0, text_len)?
        } else {
            context.clone()
        };
        let ctx = ctx.reshape((1, text_len, td))?;
        let h = __model_proof_output!(self.text_embedding_0.forward(&ctx))?.gelu()?;
        __model_proof_output!(self.text_embedding_2.forward(&h))
    }

    /// CLIP features `[1, 257, 1280]` → image context `[1, 257, dim]` via the MLPProj
    /// (LayerNorm → Linear → exact-GELU → Linear → LayerNorm).
    fn embed_img(&self, clip_fea: &Tensor) -> Result<Tensor> {
        let h = ln_affine(clip_fea, &self.img_ln0_w, &self.img_ln0_b, IMG_LN_EPS)?;
        let h = __model_proof_output!(self.img_emb_1.forward(&h))?.gelu_erf()?;
        let h = __model_proof_output!(self.img_emb_3.forward(&h))?;
        ln_affine(&h, &self.img_ln4_w, &self.img_ln4_b, IMG_LN_EPS)
    }

    /// Modulated output head: `[1, L, dim]` → `[1, L, out_dim·∏patch]`.
    fn apply_head(&self, x: &Tensor, e: &Tensor) -> Result<Tensor> {
        let m = self
            .head_modulation
            .broadcast_add(&e.reshape((1, 1, self.cfg.dim))?)?; // [1, 2, dim]
        let shift = m.narrow(1, 0, 1)?;
        let scale = m.narrow(1, 1, 1)?;
        let x_mod = scail_adaln(x, self.cfg.eps, &scale, &shift)?;
        __model_proof_output!(self.head.forward(&x_mod))
    }

    /// One denoise-step velocity prediction → `[16, T, H, W]` (single sample).
    pub fn forward(&self, inp: &Scail2Inputs) -> Result<Tensor> {
        let cfg = &self.cfg;
        let dev = inp.x.device();
        let ps = cfg.patch;
        let i2v = cfg.i2v_mask_dim;
        let dim = cfg.dim;

        let (_xc, tt, hh, ww) = inp.x.dims4()?;

        // --- append the i2v binary-mask channels (in_dim 20 = 16 + 4) ---
        let x20 = match inp.history_mask {
            Some(hm) => Tensor::cat(&[inp.x, hm], 0)?,
            None => Tensor::cat(
                &[inp.x, &Tensor::zeros((i2v, tt, hh, ww), DType::F32, dev)?],
                0,
            )?,
        };
        let ref20 = Tensor::cat(
            &[
                inp.ref_latent,
                &Tensor::ones((i2v, 1, hh, ww), DType::F32, dev)?,
            ],
            0,
        )?;
        let (_pc, pose_t, pose_h, pose_w) = inp.pose_latent.dims4()?;
        let pose20 = Tensor::cat(
            &[
                inp.pose_latent,
                &Tensor::ones((i2v, pose_t, pose_h, pose_w), DType::F32, dev)?,
            ],
            0,
        )?;

        // --- patch grids / chunk lengths (patch (1,2,2)) ---
        let rope_t = tt / ps.0;
        let rope_h = hh / ps.1;
        let rope_w = ww / ps.2;
        let ref_length = rope_h * rope_w;
        let seq_length = rope_t * rope_h * rope_w;
        let h_shift = if inp.replace_flag {
            cfg.replace_h_shift
        } else {
            0
        };

        // --- patch-embed stems (ref+video share patch_embedding; mask/pose added) ---
        let refvid = Tensor::cat(&[&ref20, &x20], 1)?; // [20, 1+T, H, W]
        let (rv_tok, _) = patchify(&refvid, ps)?;
        let (rm_tok, _) = patchify(inp.ref_masks, ps)?;
        let refvid_emb = (__model_proof_output!(self.patch_embedding.forward(&rv_tok))?
            + __model_proof_output!(self.patch_embedding_mask.forward(&rm_tok))?)?;
        let (pose_tok, _) = patchify(&pose20, ps)?;
        let (dm_tok, _) = patchify(inp.driving_masks, ps)?;
        let pose_emb = (__model_proof_output!(self.patch_embedding_pose.forward(&pose_tok))?
            + __model_proof_output!(self.patch_embedding_mask.forward(&dm_tok))?)?;

        // --- assemble packed tokens: [additional_ref | ref | video | pose] ---
        // The per-chunk RoPE is step-invariant (fixed patch geometry), so it is cached per render /
        // segment and reused across every step (sc-8992); only the token embeddings — which fold in the
        // per-step noised latent — are rebuilt here.
        let mut tok_list: Vec<Tensor> = Vec::new();
        let mut addref_count = 0usize;

        if let Some(ar) = inp.additional_ref_latent {
            let arm = inp.additional_ref_masks.ok_or_else(|| {
                candle_gen::candle_core::Error::Msg(
                    "scail2: additional_ref_masks required with additional_ref_latent".into(),
                )
            })?;
            let (_arc, ar_n, _arh, _arw) = ar.dims4()?;
            let ar20 = Tensor::cat(
                &[ar, &Tensor::ones((i2v, ar_n, hh, ww), DType::F32, dev)?],
                0,
            )?;
            let (ar_tok, _) = patchify(&ar20, ps)?;
            let (arm_tok, _) = patchify(arm, ps)?;
            let ar_emb = (__model_proof_output!(self.patch_embedding.forward(&ar_tok))?
                + __model_proof_output!(self.patch_embedding_mask.forward(&arm_tok))?)?;
            addref_count = ar_n;
            tok_list.push(ar_emb);
        }

        // ref+video tokens (one block).
        tok_list.push(refvid_emb);
        // pose tokens.
        tok_list.push(pose_emb);

        let (cos, sin) = self.rope_tables(rope_t, rope_h, rope_w, addref_count, h_shift)?;

        let tok_refs: Vec<&Tensor> = tok_list.iter().collect();
        let tokens = Tensor::cat(&tok_refs, 0)?; // [L_total, dim]
        let l_total = tokens.dim(0)?;
        let tokens = tokens.reshape((1, l_total, dim))?;

        // --- time / text / image conditioning ---
        let (e, e0) = self.time_embed(inp.t, dev)?;
        let block_dt = block_dtype(dev);
        let text_ctx = self.embed_text(inp.context)?.to_dtype(block_dt)?;
        let img_ctx = self.embed_img(inp.clip_fea)?.to_dtype(block_dt)?;
        let nag = match inp.nag {
            Some(nag) => {
                let negative = self.embed_text(nag.negative_context)?.to_dtype(block_dt)?;
                let reference_rows = addref_count * ref_length + ref_length;
                let queries = gen_core_family::wan_nag::scail2_query_spans(
                    reference_rows,
                    rope_t,
                    rope_h * rope_w,
                    nag.history_frames.min(rope_t),
                    l_total - reference_rows - seq_length,
                );
                let layout = gen_core_family::wan_nag::cross_layout(
                    &queries,
                    text_ctx.dim(1)?,
                    negative.dim(1)?,
                )
                .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
                Some(CrossNag {
                    negative,
                    layout,
                    config: nag.config,
                })
            }
            None => None,
        };

        // --- transformer blocks (f32 residual stream, block-dtype projections and attention) ---
        let x = if let Some(stream) = &self.block_stream {
            let stack = candle_gen::block_stack::CandleBlockStack::new(self.block_stack_layout())
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let (out, _) =
                candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &candle_gen::block_stack::BlockStackConfig::windowed(stream.window),
                    &stream.cancel,
                    tokens,
                    &mut candle_gen::block_stack::NoopBlockHooks,
                    || Ok(stream.blocks_vb.clone()),
                    |vb, idx| Ok(Block::new(&vb.pp(idx), &self.cfg)?),
                    |block, state, _kv, _ctx| {
                        Ok(block.forward(
                            &state,
                            &e0,
                            &text_ctx,
                            &img_ctx,
                            nag.as_ref(),
                            &cos,
                            &sin,
                        )?)
                    },
                )
                .map_err(|err| match err {
                    candle_gen::CandleError::Candle(ce) => ce,
                    candle_gen::CandleError::Canceled => {
                        candle_gen::candle_core::Error::wrap(candle_gen::CandleError::Canceled)
                    }
                    other => candle_gen::candle_core::Error::Msg(other.to_string()),
                })?;
            out
        } else {
            let mut x = tokens;
            for block in &self.blocks {
                x = block.forward(&x, &e0, &text_ctx, &img_ctx, nag.as_ref(), &cos, &sin)?;
            }
            x
        };
        let xh = self.apply_head(&x, &e)?; // [1, L_total, out_dim·∏patch]

        // --- keep only the video tokens, unpatchify back to [16, T, H, W] ---
        let addref_length = addref_count * ref_length;
        let offset = addref_length + ref_length;
        let op = xh.dim(2)?;
        let vid_tok = xh
            .narrow(1, offset, seq_length)?
            .reshape((seq_length, op))?;
        unpatchify(&vid_tok, (rope_t, rope_h, rope_w), cfg.out_dim, ps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Shape;
    use candle_gen::gen_core::Quant;
    use std::collections::HashMap;

    fn tiny_config(quant: Quant) -> Scail2Config {
        let mut cfg = Scail2Config::scail2_14b();
        // Every packed projection needs a group-64-aligned input. Keep the model small while still
        // exercising the real QLinear detection and the full additional-reference token path.
        cfg.dim = 64;
        cfg.ffn_dim = 64;
        cfg.num_heads = 1;
        cfg.num_layers = 1;
        cfg.in_dim = 20;
        cfg.out_dim = 16;
        cfg.mask_dim = 28;
        cfg.i2v_mask_dim = 4;
        cfg.freq_dim = 64;
        cfg.text_len = 4;
        cfg.text_dim = 64;
        cfg.packed_quant = Some(quant);
        cfg
    }

    fn put<S: Into<Shape>>(
        map: &mut HashMap<String, Tensor>,
        key: impl Into<String>,
        shape: S,
        dev: &Device,
    ) {
        map.insert(
            key.into(),
            Tensor::randn(0f32, 0.02f32, shape, dev).expect("synthetic tensor"),
        );
    }

    fn put_linear(
        map: &mut HashMap<String, Tensor>,
        key: &str,
        out: usize,
        input: usize,
        dev: &Device,
    ) {
        put(map, format!("{key}.weight"), (out, input), dev);
        put(map, format!("{key}.bias"), out, dev);
    }

    fn put_packed_linear(
        map: &mut HashMap<String, Tensor>,
        key: &str,
        out: usize,
        input: usize,
        bits: usize,
        dev: &Device,
    ) {
        let dense = Tensor::randn(0f32, 0.02f32, (out, input), dev).expect("synthetic weight");
        let (weight, scales, biases) =
            candle_gen::quant::pack_mlx_affine(&dense, bits, 64).expect("group-64 pack");
        map.insert(format!("{key}.weight"), weight);
        map.insert(format!("{key}.scales"), scales);
        map.insert(format!("{key}.biases"), biases);
        put(map, format!("{key}.bias"), out, dev);
    }

    fn tiny_weights(cfg: &Scail2Config, bits: usize, dev: &Device) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        let patch_volume = cfg.patch.0 * cfg.patch.1 * cfg.patch.2;
        put(
            &mut map,
            "patch_embedding.weight",
            (cfg.dim, cfg.in_dim, cfg.patch.0, cfg.patch.1, cfg.patch.2),
            dev,
        );
        put(&mut map, "patch_embedding.bias", cfg.dim, dev);
        put(
            &mut map,
            "patch_embedding_pose.weight",
            (cfg.dim, cfg.in_dim, cfg.patch.0, cfg.patch.1, cfg.patch.2),
            dev,
        );
        put(&mut map, "patch_embedding_pose.bias", cfg.dim, dev);
        put(
            &mut map,
            "patch_embedding_mask.weight",
            (cfg.dim, cfg.mask_dim, cfg.patch.0, cfg.patch.1, cfg.patch.2),
            dev,
        );
        put(&mut map, "patch_embedding_mask.bias", cfg.dim, dev);
        put_linear(&mut map, "text_embedding.0", cfg.dim, cfg.text_dim, dev);
        put_linear(&mut map, "text_embedding.2", cfg.dim, cfg.dim, dev);
        put_linear(&mut map, "time_embedding.0", cfg.dim, cfg.freq_dim, dev);
        put_linear(&mut map, "time_embedding.2", cfg.dim, cfg.dim, dev);
        put_linear(&mut map, "time_projection.1", 6 * cfg.dim, cfg.dim, dev);
        put(&mut map, "img_emb.proj.0.weight", 1280, dev);
        put(&mut map, "img_emb.proj.0.bias", 1280, dev);
        put_linear(&mut map, "img_emb.proj.1", 1280, 1280, dev);
        put_linear(&mut map, "img_emb.proj.3", cfg.dim, 1280, dev);
        put(&mut map, "img_emb.proj.4.weight", cfg.dim, dev);
        put(&mut map, "img_emb.proj.4.bias", cfg.dim, dev);

        for block in 0..cfg.num_layers {
            let prefix = format!("blocks.{block}");
            put(
                &mut map,
                format!("{prefix}.modulation"),
                (1, 6, cfg.dim),
                dev,
            );
            for name in ["q", "k", "v", "o"] {
                put_packed_linear(
                    &mut map,
                    &format!("{prefix}.self_attn.{name}"),
                    cfg.dim,
                    cfg.dim,
                    bits,
                    dev,
                );
            }
            put(
                &mut map,
                format!("{prefix}.self_attn.norm_q.weight"),
                cfg.dim,
                dev,
            );
            put(
                &mut map,
                format!("{prefix}.self_attn.norm_k.weight"),
                cfg.dim,
                dev,
            );
            for name in ["q", "k", "v", "o", "k_img", "v_img"] {
                put_packed_linear(
                    &mut map,
                    &format!("{prefix}.cross_attn.{name}"),
                    cfg.dim,
                    cfg.dim,
                    bits,
                    dev,
                );
            }
            for name in ["norm_q", "norm_k", "norm_k_img"] {
                put(
                    &mut map,
                    format!("{prefix}.cross_attn.{name}.weight"),
                    cfg.dim,
                    dev,
                );
            }
            put(&mut map, format!("{prefix}.norm3.weight"), cfg.dim, dev);
            put(&mut map, format!("{prefix}.norm3.bias"), cfg.dim, dev);
            put_packed_linear(
                &mut map,
                &format!("{prefix}.ffn.0"),
                cfg.ffn_dim,
                cfg.dim,
                bits,
                dev,
            );
            put_packed_linear(
                &mut map,
                &format!("{prefix}.ffn.2"),
                cfg.dim,
                cfg.ffn_dim,
                bits,
                dev,
            );
        }
        put(&mut map, "head.modulation", (1, 2, cfg.dim), dev);
        put_linear(
            &mut map,
            "head.head",
            cfg.out_dim * patch_volume,
            cfg.dim,
            dev,
        );
        map
    }

    fn all_block_projections_are_packed(dit: &Scail2Dit) -> bool {
        dit.blocks.iter().all(|block| {
            [
                &block.self_attn.q,
                &block.self_attn.k,
                &block.self_attn.v,
                &block.self_attn.o,
                &block.cross.q,
                &block.cross.k,
                &block.cross.v,
                &block.cross.o,
                &block.cross.k_img,
                &block.cross.v_img,
                &block.ffn0,
                &block.ffn2,
            ]
            .into_iter()
            .all(QLinear::is_quantized)
        })
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q4_and_q8_forwards_consume_additional_references_without_dense_fallback() {
        let dev = Device::Cpu;
        for (bits, quant) in [(4usize, Quant::Q4), (8usize, Quant::Q8)] {
            let cfg = tiny_config(quant);
            let dit = Scail2Dit::new(
                VarBuilder::from_tensors(tiny_weights(&cfg, bits, &dev), DType::F32, &dev),
                &cfg,
            )
            .expect("synthetic packed SCAIL2 DiT");
            assert!(
                all_block_projections_are_packed(&dit),
                "Q{bits} must keep every SCAIL2 block projection packed"
            );

            // Full-resolution latent is 4x4; pose/mask are the real half-resolution 2x2 path.
            let x = Tensor::randn(0f32, 1f32, (16, 1, 4, 4), &dev).unwrap();
            let reference = Tensor::randn(0f32, 1f32, (16, 1, 4, 4), &dev).unwrap();
            let reference_masks = Tensor::randn(0f32, 1f32, (28, 2, 4, 4), &dev).unwrap();
            let pose = Tensor::randn(0f32, 1f32, (16, 1, 2, 2), &dev).unwrap();
            let driving_masks = Tensor::randn(0f32, 1f32, (28, 1, 2, 2), &dev).unwrap();
            let clip = Tensor::randn(0f32, 1f32, (1, 1, 1280), &dev).unwrap();
            let context = Tensor::randn(0f32, 1f32, (1, cfg.text_dim), &dev).unwrap();
            let additional = Tensor::randn(0f32, 1f32, (16, 1, 4, 4), &dev).unwrap();
            let additional_masks = Tensor::randn(0f32, 1f32, (28, 1, 4, 4), &dev).unwrap();

            let single = dit
                .forward(&Scail2Inputs {
                    x: &x,
                    ref_latent: &reference,
                    ref_masks: &reference_masks,
                    pose_latent: &pose,
                    driving_masks: &driving_masks,
                    history_mask: None,
                    additional_ref_latent: None,
                    additional_ref_masks: None,
                    clip_fea: &clip,
                    context: &context,
                    t: 500.0,
                    replace_flag: false,
                    nag: None,
                })
                .expect("single-reference packed forward");
            let multi = dit
                .forward(&Scail2Inputs {
                    x: &x,
                    ref_latent: &reference,
                    ref_masks: &reference_masks,
                    pose_latent: &pose,
                    driving_masks: &driving_masks,
                    history_mask: None,
                    additional_ref_latent: Some(&additional),
                    additional_ref_masks: Some(&additional_masks),
                    clip_fea: &clip,
                    context: &context,
                    t: 500.0,
                    replace_flag: false,
                    nag: None,
                })
                .expect("multi-reference packed forward");
            assert_eq!(single.dims(), &[16, 1, 4, 4]);
            assert_eq!(multi.dims(), single.dims());
            let difference = (single - multi)
                .expect("subtract outputs")
                .abs()
                .expect("absolute difference")
                .max_all()
                .expect("maximum difference")
                .to_scalar::<f32>()
                .expect("CPU scalar");
            assert!(
                difference > 1e-7,
                "Q{bits} additional reference must change the real output (saw {difference})"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::q4_and_q8_forwards_consume_additional_references_without_dense_fallback");
    }

    /// SW-7440 (OPT-13 AC2): resident `Scail2Dit::new` vs S+D+A+T optimized
    /// `Scail2Dit::new_deferred(window=1)` + `with_scail2_attn_scores_budget(Some(16))` must match
    /// on multi-frame synthetic video latents.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_and_sdat_deferred_chunked_video_forward_match() {
        let dev = Device::Cpu;
        let mut cfg = tiny_config(Quant::Q8);
        cfg.num_layers = 2;
        let tensors = tiny_weights(&cfg, 8, &dev);
        let resident = Scail2Dit::new(
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
            &cfg,
        )
        .expect("resident SCAIL2 DiT");
        let deferred = Scail2Dit::new_deferred(
            VarBuilder::from_tensors(tensors, DType::F32, &dev),
            &cfg,
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .expect("deferred SCAIL2 DiT");

        let x = Tensor::randn(0f32, 1f32, (16, 2, 4, 4), &dev).unwrap();
        let reference = Tensor::randn(0f32, 1f32, (16, 1, 4, 4), &dev).unwrap();
        let reference_masks = Tensor::randn(0f32, 1f32, (28, 3, 4, 4), &dev).unwrap();
        let pose = Tensor::randn(0f32, 1f32, (16, 2, 2, 2), &dev).unwrap();
        let driving_masks = Tensor::randn(0f32, 1f32, (28, 2, 2, 2), &dev).unwrap();
        let clip = Tensor::randn(0f32, 1f32, (1, 1, 1280), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, cfg.text_dim), &dev).unwrap();

        let inputs = Scail2Inputs {
            x: &x,
            ref_latent: &reference,
            ref_masks: &reference_masks,
            pose_latent: &pose,
            driving_masks: &driving_masks,
            history_mask: None,
            additional_ref_latent: None,
            additional_ref_masks: None,
            clip_fea: &clip,
            context: &context,
            t: 500.0,
            replace_flag: false,
            nag: None,
        };
        let res_out = resident.forward(&inputs).expect("resident forward");
        let opt_out =
            crate::common::with_scail2_attn_scores_budget(Some(16), || deferred.forward(&inputs))
                .expect("deferred + chunked forward");
        assert_eq!(res_out.dims(), &[16, 2, 4, 4]);
        assert_eq!(opt_out.dims(), res_out.dims());
        let diff = (res_out - opt_out)
            .expect("diff")
            .abs()
            .expect("abs")
            .max_all()
            .expect("max_all")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!(
            diff < 1e-4,
            "candle-gen-scail2 resident vs deferred+chunked max_abs_diff={diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::resident_and_sdat_deferred_chunked_video_forward_match");
    }

    /// SW-7522: NAG on the SCAIL-2 DiT. At one block's I2V cross-attention the guided text term
    /// follows the two-branch oracle `(1 + phi) * positive - phi * negative` (alpha 1, a tau that
    /// never clips) on the generated video rows, with the unguided CLIP image term added after it;
    /// the reference-character, driving-pose and clean-history rows keep the positive result.
    /// Through the whole DiT the resident and streamed stacks agree under NAG, a negative prompt
    /// equal to the positive one reproduces the unguided forward, and no NAG is the ordinary
    /// forward bit for bit.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_generated_video_tokens_of_the_text_cross_attention() {
        let dev = Device::Cpu;
        let mut cfg = tiny_config(Quant::Q8);
        cfg.num_layers = 2;
        let tensors = tiny_weights(&cfg, 8, &dev);
        let resident = Scail2Dit::new(
            VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let streamed = Scail2Dit::new_deferred(
            VarBuilder::from_tensors(tensors, DType::F32, &dev),
            &cfg,
            1,
            candle_gen::gen_core::CancelFlag::new(),
        )
        .unwrap();
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        // One I2V cross-attention over [reference (4) | video 2 frames (8) | pose (2)] rows, the
        // first video frame being clean history.
        let queries = gen_core_family::wan_nag::scail2_query_spans(4, 2, 4, 1, 2);
        let block = &resident.blocks[0];
        let hidden = Tensor::randn(0f32, 1f32, (1, 14, cfg.dim), &dev).unwrap();
        let text = Tensor::randn(0f32, 1f32, (1, 4, cfg.dim), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1f32, (1, 4, cfg.dim), &dev).unwrap();
        let image = Tensor::randn(0f32, 1f32, (1, 3, cfg.dim), &dev).unwrap();
        let nag = CrossNag {
            negative: negative.clone(),
            layout: gen_core_family::wan_nag::cross_layout(&queries, 4, 4).unwrap(),
            config: &config,
        };
        let positive_only =
            __model_proof_output!(block.cross.forward(&hidden, &text, &image, None)).unwrap();
        let negative_only = block
            .cross
            .forward(&hidden, &negative, &image, None)
            .unwrap();
        let guided =
            __model_proof_output!(block.cross.forward(&hidden, &text, &image, Some(&nag))).unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        let rows = |t: &Tensor, start: usize, len: usize| t.narrow(1, start, len).unwrap();
        assert!(
            diff(&rows(&guided, 8, 4), &rows(&oracle, 8, 4)) < 1e-4,
            "the generated video rows follow the two-branch oracle"
        );
        assert!(diff(&rows(&guided, 8, 4), &rows(&positive_only, 8, 4)) > 1e-3);
        for (start, len, what) in [
            (0, 4, "reference"),
            (4, 4, "clean history"),
            (12, 2, "driving pose"),
        ] {
            assert!(
                diff(
                    &rows(&guided, start, len),
                    &rows(&positive_only, start, len)
                ) < 1e-5,
                "the {what} rows keep the positive result"
            );
        }

        // The whole DiT.
        let x = Tensor::randn(0f32, 1f32, (16, 2, 4, 4), &dev).unwrap();
        let reference = Tensor::randn(0f32, 1f32, (16, 1, 4, 4), &dev).unwrap();
        let reference_masks = Tensor::randn(0f32, 1f32, (28, 3, 4, 4), &dev).unwrap();
        let pose = Tensor::randn(0f32, 1f32, (16, 2, 2, 2), &dev).unwrap();
        let driving_masks = Tensor::randn(0f32, 1f32, (28, 2, 2, 2), &dev).unwrap();
        let history_mask = Tensor::cat(
            &[
                &Tensor::ones((4, 1, 4, 4), DType::F32, &dev).unwrap(),
                &Tensor::zeros((4, 1, 4, 4), DType::F32, &dev).unwrap(),
            ],
            1,
        )
        .unwrap();
        let clip = Tensor::randn(0f32, 1f32, (1, 1, 1280), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (2, cfg.text_dim), &dev).unwrap();
        let negative_context = Tensor::randn(0f32, 1f32, (3, cfg.text_dim), &dev).unwrap();
        let inputs = |nag| Scail2Inputs {
            x: &x,
            ref_latent: &reference,
            ref_masks: &reference_masks,
            pose_latent: &pose,
            driving_masks: &driving_masks,
            history_mask: Some(&history_mask),
            additional_ref_latent: None,
            additional_ref_masks: None,
            clip_fea: &clip,
            context: &context,
            t: 500.0,
            replace_flag: false,
            nag,
        };
        let nag_on = Scail2Nag {
            negative_context: &negative_context,
            config: &config,
            history_frames: 1,
        };
        let nag_neutral = Scail2Nag {
            negative_context: &context,
            ..nag_on
        };
        let unguided = resident.forward(&inputs(None)).unwrap();
        let again = resident.forward(&inputs(None)).unwrap();
        assert_eq!(
            diff(&unguided, &again),
            0.0,
            "no NAG is the ordinary forward"
        );
        let guided = __model_proof_output!(resident.forward(&inputs(Some(nag_on)))).unwrap();
        assert!(diff(&guided, &unguided) > 1e-4, "NAG moves the DiT");
        let streamed_out = crate::common::with_scail2_attn_scores_budget(Some(16), || {
            streamed.forward(&inputs(Some(nag_on)))
        })
        .unwrap();
        assert!(
            diff(&guided, &streamed_out) < 1e-4,
            "the streamed stack guides every block it loads"
        );
        let neutral = resident.forward(&inputs(Some(nag_neutral))).unwrap();
        assert!(
            diff(&neutral, &unguided) < 1e-4,
            "only the text cross-attention reads the negative prompt"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::nag_guides_only_the_generated_video_tokens_of_the_text_cross_attention");
    }

    /// On CUDA the block projections are held and computed in bf16 while the residual stream stays
    /// f32, and the result follows the f32 CPU forward of the same weights: resident, streamed with
    /// chunked attention, and under NAG (whose negative caption must reach the blocks in bf16 too).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_blocks_compute_in_bf16_and_match_the_f32_forward() {
        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0).unwrap();
        let mut cfg = tiny_config(Quant::Q8);
        cfg.num_layers = 2;
        let tensors = tiny_weights(&cfg, 8, &cpu);
        let vb = |dev: &Device| VarBuilder::from_tensors(tensors.clone(), DType::F32, dev);
        let reference = Scail2Dit::new(vb(&cpu), &cfg).unwrap();
        let resident = Scail2Dit::new(vb(&cuda), &cfg).unwrap();
        let streamed =
            Scail2Dit::new_deferred(vb(&cuda), &cfg, 1, candle_gen::gen_core::CancelFlag::new())
                .unwrap();
        for block in &resident.blocks {
            assert_eq!(block.self_attn.norm_q.dtype(), DType::BF16);
            assert_eq!(block.cross.norm_k_img.dtype(), DType::BF16);
            assert_eq!(block.modulation.dtype(), DType::F32);
            assert_eq!(block.norm3_w.dtype(), DType::F32);
        }
        assert_eq!(reference.blocks[0].self_attn.norm_q.dtype(), DType::F32);

        let randn = |dims: &[usize]| Tensor::randn(0f32, 1f32, dims, &cpu).unwrap();
        let x = randn(&[16, 2, 4, 4]);
        let ref_latent = randn(&[16, 1, 4, 4]);
        let ref_masks = randn(&[28, 3, 4, 4]);
        let pose = randn(&[16, 2, 2, 2]);
        let driving = randn(&[28, 2, 2, 2]);
        let clip = randn(&[1, 1, 1280]);
        let context = randn(&[2, cfg.text_dim]);
        let negative = randn(&[3, cfg.text_dim]);
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let forward = |dit: &Scail2Dit, dev: &Device, nag: bool| -> Tensor {
            let on = |t: &Tensor| t.to_device(dev).unwrap();
            let (x, ref_latent, ref_masks, pose) =
                (on(&x), on(&ref_latent), on(&ref_masks), on(&pose));
            let (driving, clip, context, negative) =
                (on(&driving), on(&clip), on(&context), on(&negative));
            __model_proof_output!(dit.forward(&Scail2Inputs {
                x: &x,
                ref_latent: &ref_latent,
                ref_masks: &ref_masks,
                pose_latent: &pose,
                driving_masks: &driving,
                history_mask: None,
                additional_ref_latent: None,
                additional_ref_masks: None,
                clip_fea: &clip,
                context: &context,
                t: 500.0,
                replace_flag: false,
                nag: nag.then_some(Scail2Nag {
                    negative_context: &negative,
                    config: &config,
                    history_frames: 0,
                }),
            }))
            .unwrap()
        };
        let norm = |t: &Tensor| -> f32 {
            t.sqr()
                .and_then(|t| t.sum_all())
                .and_then(|t| t.to_scalar::<f32>())
                .unwrap()
                .sqrt()
        };
        for nag in [false, true] {
            let want = forward(&reference, &cpu, nag);
            let got = forward(&resident, &cuda, nag);
            let got_streamed = crate::common::with_scail2_attn_scores_budget(Some(16), || {
                forward(&streamed, &cuda, nag)
            });
            for (what, got) in [("resident", got), ("streamed", got_streamed)] {
                assert_eq!(got.dtype(), DType::F32);
                let error = norm(&(got.to_device(&cpu).unwrap() - &want).unwrap()) / norm(&want);
                eprintln!("[scail2 bf16 blocks] {what} nag={nag} relative_error={error}");
                assert!(
                    error < 0.02,
                    "{what} nag={nag}: bf16 blocks drift {error} from f32"
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::cuda_blocks_compute_in_bf16_and_match_the_f32_forward");
    }
}

/// SW-6129: the SCAIL-2 AdaLN sites are the shared fused AdaLN over the exact former chain.
#[cfg(test)]
mod scail_adaln_route_tests {
    use super::*;
    use crate::common::ln_no_affine;

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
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
        Tensor::from_vec(v, dims, dev).unwrap()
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

    /// The pre-SW-6129 site, verbatim: `modulate(&ln_no_affine(x, eps)?, scale, shift)`.
    fn former(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Tensor {
        ln_no_affine(x, eps)
            .unwrap()
            .broadcast_mul(&(scale + 1.0).unwrap())
            .unwrap()
            .broadcast_add(shift)
            .unwrap()
    }

    /// `x` `[1, L, dim]` and `[1,1,dim]` rows strided out of the `[1, 6, dim]` modulation table.
    fn operands(dim: usize, dt: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let x = values(&[1, 45, dim], 1, 3.0, 0.2, dev)
            .to_dtype(dt)
            .unwrap();
        let m = values(&[1, 6, dim], 2, 0.5, 0.0, dev);
        (x, m.narrow(1, 1, 1).unwrap(), m.narrow(1, 0, 1).unwrap())
    }

    #[test]
    fn scail_adaln_matches_the_former_chain() {
        for dim in [1536usize, 5120] {
            for dt in [DType::F32, DType::BF16, DType::F16] {
                let (x, scale, shift) = operands(dim, dt, &Device::Cpu);
                let got = scail_adaln(&x, 1e-6, &scale, &shift).unwrap();
                assert_eq!(got.dtype(), DType::F32);
                assert_eq!(
                    bits(&got),
                    bits(&former(&x, 1e-6, &scale, &shift)),
                    "dim={dim} {dt:?}"
                );
            }
        }
    }

    /// CUDA (the SCAIL-2 DiT streams f32; a bf16 input is the cast-on-load case): the fused kernel
    /// serves every call and is bit-identical to the switch-off reference.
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
        let (x32, scale, shift) = operands(5120, DType::F32, &dev);
        let xb = x32.to_dtype(DType::BF16).unwrap();
        let run = || {
            Tensor::cat(
                &[
                    scail_adaln(&x32, 1e-6, &scale, &shift).unwrap(),
                    scail_adaln(&xb, 1e-6, &scale, &shift).unwrap(),
                ],
                0,
            )
            .unwrap()
        };
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (CALLS, 0), "{on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        ADALN_PATH.set_enabled(Some(true));
        assert_eq!(off.reference_for("disabled"), CALLS, "{off}");
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "scail2 adaln (f32 + bf16 input, dim 5120): {mismatches} of {} differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0);
    }
}
