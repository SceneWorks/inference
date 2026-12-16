//! Cosmos-Predict2 DiT — the Anima image transformer, the candle transcription of `mlx-gen-anima`'s
//! `transformer.rs` (itself from diffusers `transformer_cosmos.py::CosmosTransformer3DModel` + the
//! `Cosmos-2.0-Diffusion-2B-Text2Image` config). Weight keys are the **original Cosmos** names
//! (`{prefix}.blocks.N.*`, `{prefix}.x_embedder.proj.1`, `{prefix}.t_embedder.1.*`,
//! `{prefix}.final_layer.*`) — the single-file bf16 checkpoint loads unchanged. `prefix` is detected
//! per file (`net` for the base cut, `model.diffusion_model` for turbo/aesthetic; see [`crate::loader`]).
//!
//! Ported pieces: `CosmosPatchEmbed`, `CosmosTimestepEmbedding`/`CosmosEmbedding`,
//! `CosmosAdaLayerNorm(Zero)`, `CosmosAttention` (q/k RMSNorm + half-split RoPE on self-attn),
//! `CosmosTransformerBlock`, final layer. **Skipped** (config-off for Anima): learnable pos-embed,
//! cross-attn projection, ControlNet hooks. Heads == kv_heads (MHA, no GQA repeat in the DiT — the
//! GQA 16/8 lives only in the Qwen3 encoder).

use std::sync::atomic::{AtomicU64, Ordering};

use candle_gen::candle_core::{DType, Device, DeviceLocation, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::{CandleError, Result};

use crate::adapt::AdaptLinear;
use crate::config::DitConfig;
use crate::nn::{apply_rope_half, rms_norm, timestep_sincos};
use crate::rope::cosmos_image_rope;
use candle_gen::modulate::{adaln_chain, AdaLnChain};
use candle_gen::train::projection::FrozenProjectionPack;

/// q/k RMSNorm eps in diffusers `Attention` (`qk_norm="rms_norm"`, default `eps=1e-5`).
const ATTN_QK_NORM_EPS: f64 = 1e-5;
/// LayerNorm / time-embed-norm eps (`elementwise_affine=false, eps=1e-6`).
const NORM_EPS: f64 = 1e-6;
/// Sinusoidal timestep-embedding `max_period` (`Timesteps` default).
const TIME_MAX_PERIOD: f64 = 10000.0;

static NEXT_COSMOS_DIT_LOAD_ID: AtomicU64 = AtomicU64::new(1);

fn next_cosmos_dit_load_id() -> u64 {
    NEXT_COSMOS_DIT_LOAD_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSpec {
    shape: Vec<usize>,
    dtype: DType,
    device: DeviceLocation,
}

impl TensorSpec {
    fn new(tensor: &Tensor) -> Self {
        Self {
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
            device: tensor.device().location(),
        }
    }

    fn matches(&self, tensor: &Tensor) -> bool {
        tensor.dims() == self.shape
            && tensor.dtype() == self.dtype
            && tensor.device().location() == self.device
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedRopeRequest {
    model_load_id: u64,
    latent: TensorSpec,
    patch_geometry: (usize, usize, usize),
}

impl PreparedRopeRequest {
    /// The dataset cache can retain F32 latents while the DiT consumes BF16 noisy
    /// latents. Bind preparation to that consuming representation without making
    /// a temporary converted tensor (or retaining any step's autograd graph).
    fn with_compute_dtype(mut self, dtype: DType) -> Self {
        self.latent.dtype = dtype;
        self
    }

    fn new(
        model_load_id: u64,
        latents: &Tensor,
        patch_size: (usize, usize, usize),
    ) -> Result<Self> {
        let (_b, _c, t, h, w) = latents.dims5()?;
        let (pt, ph, pw) = patch_size;
        Ok(Self {
            model_load_id,
            latent: TensorSpec::new(latents),
            patch_geometry: (t / pt, h / ph, w / pw),
        })
    }

    fn validate(
        &self,
        model_load_id: u64,
        latents: &Tensor,
        patch_size: (usize, usize, usize),
    ) -> Result<()> {
        let (_b, _c, t, h, w) = latents.dims5()?;
        let (pt, ph, pw) = patch_size;
        if model_load_id != self.model_load_id
            || !self.latent.matches(latents)
            || (t / pt, h / ph, w / pw) != self.patch_geometry
        {
            return Err(candle_gen::CandleError::Msg(
                "anima: prepared RoPE request identity does not match model, geometry, dtype, or device".into(),
            ));
        }
        Ok(())
    }
}

/// Model-load-, geometry-, dtype-, and device-scoped Cosmos RoPE tables for one render. Keeping this
/// handle with the request prevents a model-global cache from leaking tables between renders.
pub(crate) struct PreparedRope {
    rope: crate::rope::CosmosRope,
    request: PreparedRopeRequest,
}

// Every DiT projection is a bias-less, **packed-detecting** [`AdaptLinear`] (`crate::adapt`): dense
// `{name}.weight`, or an MLX-packed `{name}.weight` u32 codes + `.scales` + `.biases` (auto-detected by
// `{name}.scales`), plus zero or more forward-time LoRA residuals. The packed forward dequantizes to a
// dense matmul per step (sc-7702 `DequantDense` — CPU-capable, coherent at Q4; NOT the CUDA-only int8
// `QMatMul` fast path). Anima's tiers pack ONLY the DiT (the conditioner / Qwen3 TE / VAE stay dense
// bf16 — the sc-10517 dense-TE precedent), all at MLX group size 64. With no adapter attached the
// forward is byte-identical to the pre-sc-10640 bare linear.

/// `CosmosEmbedding`: sinusoidal time_proj → `CosmosTimestepEmbedding` (`temb`, 3·hidden) + `RMSNorm`
/// (`embedded_timestep`, hidden).
struct TimeEmbed {
    linear_1: AdaptLinear,
    linear_2: AdaptLinear,
    norm: Tensor,
    hidden: usize,
    device: Device,
}

impl TimeEmbed {
    fn new(vb: &VarBuilder, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            linear_1: AdaptLinear::detect(vb, "t_embedder.1.linear_1")?,
            linear_2: AdaptLinear::detect(vb, "t_embedder.1.linear_2")?,
            norm: vb.get_unchecked("t_embedding_norm.weight")?,
            hidden: cfg.hidden_size(),
            device: vb.device().clone(),
        })
    }

    /// `sigma`: `[B]`. Returns `(temb [B, 3·hidden], embedded [B, hidden])` in `dtype`.
    fn forward(&self, sigma: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let proj = timestep_sincos(sigma, self.hidden, TIME_MAX_PERIOD, dtype, &self.device)?;
        let temb = self
            .linear_2
            .forward(&self.linear_1.forward(&proj)?.silu()?)?;
        let embedded = rms_norm(&proj, &self.norm, NORM_EPS)?;
        Ok((temb, embedded))
    }

    /// Visit this embedding's two adaptable projections for the additive-adapter walk (sc-10640).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.linear_1"), &mut self.linear_1)?;
        f(&format!("{prefix}.linear_2"), &mut self.linear_2)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear_1
            .base_weight_bytes()
            .saturating_add(self.linear_2.base_weight_bytes())
            .saturating_add(candle_gen::train::block_swap::tensor_bytes(&self.norm))
    }
}

/// The Cosmos adaLN `(1 + scale)·LN(x) + shift` over the affine-free LayerNorm computed in `x`'s
/// own dtype ([`crate::nn::layer_norm_no_affine`]) — the shared fused AdaLN over that composable chain
/// (SW-6129, [`AdaLnChain::layer`] `.native()`): one launch on CUDA (f32 and bf16), bit-identical
/// to [`crate::nn::layer_norm_no_affine`] + [`crate::nn::modulate`], that chain everywhere else (and for the trainer's
/// gradient-tracked operands).
fn ln_modulate(hidden: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    Ok(adaln_chain(
        hidden,
        &AdaLnChain::layer(NORM_EPS).native(),
        scale,
        shift,
    )?)
}

/// `CosmosAdaLayerNormZero` (norm1/2/3): LayerNorm(no affine) then `(1+scale)·norm + shift`, plus a
/// `gate`. `linear_2` emits `3·hidden` (shift|scale|gate), added to `temb`.
struct AdaLayerNormZero {
    linear_1: AdaptLinear,
    linear_2: AdaptLinear,
}

impl AdaLayerNormZero {
    fn new(vb: &VarBuilder, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear_1: AdaptLinear::detect(vb, &format!("{prefix}.1"))?,
            linear_2: AdaptLinear::detect(vb, &format!("{prefix}.2"))?,
        })
    }

    /// Returns `(modulated_norm [B,S,H], gate [B,1,H])`.
    fn forward(
        &self,
        hidden: &Tensor,
        embedded: &Tensor,
        temb: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let e = self
            .linear_2
            .forward(&self.linear_1.forward(&embedded.silu()?)?)?;
        let e = (e + temb)?; // [B, 3H]
        let parts = e.chunk(3, 1)?; // shift, scale, gate
        let shift = parts[0].unsqueeze(1)?;
        let scale = parts[1].unsqueeze(1)?;
        let gate = parts[2].unsqueeze(1)?;
        Ok((ln_modulate(hidden, &scale, &shift)?, gate))
    }

    /// Visit the modulation's two adaptable projections (`{prefix}.1`, `{prefix}.2`) for the
    /// additive-adapter walk (sc-10640) — the adaLN down/up pair the official LoRA targets.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.1"), &mut self.linear_1)?;
        f(&format!("{prefix}.2"), &mut self.linear_2)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear_1
            .base_weight_bytes()
            .saturating_add(self.linear_2.base_weight_bytes())
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.linear_1.offload_frozen_base_to_host()?;
        self.linear_2.offload_frozen_base_to_host()?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            linear_1: self.linear_1.copy_base_to_device(device)?,
            linear_2: self.linear_2.copy_base_to_device(device)?,
        })
    }
}

/// `CosmosAdaLayerNorm` (final `norm_out`): LayerNorm(no affine) then `(1+scale)·norm + shift`.
/// `linear_2` emits `2·hidden` (shift|scale), added to `temb[..., :2·hidden]`.
struct AdaLayerNorm {
    linear_1: AdaptLinear,
    linear_2: AdaptLinear,
    hidden: usize,
}

impl AdaLayerNorm {
    fn new(vb: &VarBuilder, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            linear_1: AdaptLinear::detect(vb, &format!("{prefix}.1"))?,
            linear_2: AdaptLinear::detect(vb, &format!("{prefix}.2"))?,
            hidden: cfg.hidden_size(),
        })
    }

    fn forward(&self, hidden: &Tensor, embedded: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let e = self
            .linear_2
            .forward(&self.linear_1.forward(&embedded.silu()?)?)?;
        let e = (e + temb.narrow(1, 0, 2 * self.hidden)?)?; // + temb[:, :2H]
        let parts = e.chunk(2, 1)?; // shift, scale
        let shift = parts[0].unsqueeze(1)?;
        let scale = parts[1].unsqueeze(1)?;
        ln_modulate(hidden, &scale, &shift)
    }

    /// Visit the final modulation's two adaptable projections (`{prefix}.1`, `{prefix}.2`) for the
    /// additive-adapter walk (sc-10640).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.1"), &mut self.linear_1)?;
        f(&format!("{prefix}.2"), &mut self.linear_2)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.linear_1
            .base_weight_bytes()
            .saturating_add(self.linear_2.base_weight_bytes())
    }
}

/// The NAG negative caption of a render: the conditioner output for the negative prompt,
/// `[1 or B, 512, text_embed_dim]`, and its resolved controls. Only the DiT text cross-attention
/// reads it; self-attention, the timestep/adaLN path and the conditioner never do.
#[derive(Clone, Debug)]
pub struct AnimaNag {
    negative: Tensor,
    config: candle_gen::gen_core::NagConfig,
}

impl AnimaNag {
    pub fn new(negative: Tensor, config: candle_gen::gen_core::NagConfig) -> Self {
        Self { negative, config }
    }

    pub fn config(&self) -> &candle_gen::gen_core::NagConfig {
        &self.config
    }

    /// The negative caption for a call of `batch` samples. One encoded prompt serves every sample.
    fn rows(&self, batch: usize) -> Result<Tensor> {
        let (rows, len, dim) = self.negative.dims3()?;
        match rows {
            _ if rows == batch => Ok(self.negative.clone()),
            1 => Ok(self
                .negative
                .broadcast_as((batch, len, dim))?
                .contiguous()?),
            _ => Err(CandleError::Msg(format!(
                "anima NAG: {rows} negative caption rows for a batch of {batch}"
            ))),
        }
    }
}

/// `CosmosAttention` — self (attn1: q/k/v from hidden, RoPE) or cross (attn2: q from hidden, k/v from
/// text, no RoPE). Per-head q/k RMSNorm; heads == kv_heads (no GQA repeat for Anima).
struct Attention {
    to_q: AdaptLinear,
    to_k: AdaptLinear,
    to_v: AdaptLinear,
    to_out: AdaptLinear,
    projection_pack: Option<FrozenProjectionPack>,
    norm_q: Tensor,
    norm_k: Tensor,
    heads: usize,
    head_dim: usize,
    scale: f64,
}

impl Attention {
    fn new(vb: &VarBuilder, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        let hd = cfg.attention_head_dim;
        Ok(Self {
            to_q: AdaptLinear::detect(vb, &format!("{prefix}.q_proj"))?,
            to_k: AdaptLinear::detect(vb, &format!("{prefix}.k_proj"))?,
            to_v: AdaptLinear::detect(vb, &format!("{prefix}.v_proj"))?,
            projection_pack: None,
            to_out: AdaptLinear::detect(vb, &format!("{prefix}.output_proj"))?,
            norm_q: vb.get_unchecked(&format!("{prefix}.q_norm.weight"))?,
            norm_k: vb.get_unchecked(&format!("{prefix}.k_norm.weight"))?,
            heads: cfg.num_attention_heads,
            head_dim: hd,
            scale: (hd as f64).powf(-0.5),
        })
    }

    /// `hidden`: `[B, Sq, H]`. `encoder`: `Some([B, Sk, Ctx])` for cross-attn (else self-attn on
    /// `hidden`). `rope`: `Some((cos,sin))` applies half-split RoPE (self-attn only).
    fn forward(
        &self,
        hidden: &Tensor,
        encoder: Option<&Tensor>,
        rope: Option<(&Tensor, &Tensor)>,
        scores_budget: usize,
    ) -> Result<Tensor> {
        let (b, sq, _) = hidden.dims3()?;
        let (q, k, v) = self.project(hidden, encoder, rope)?;
        let o = crate::nn::sdpa_with_budget(&q, &k, &v, self.scale, None, scores_budget)?;
        let o = o
            .transpose(1, 2)?
            .reshape((b, sq, self.heads * self.head_dim))?;
        Ok(self.to_out.forward(&o)?)
    }

    /// The text cross-attention with Normalized Attention Guidance: the keys and values are the
    /// positive caption followed by the negative caption ([`AnimaNag`]), the queries are computed once,
    /// and the shared [`candle_gen::attention::attend_nag`] op guides the latent rows. Without
    /// `nag` this is [`Self::forward`].
    fn forward_cross_nag(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        nag: Option<&AnimaNag>,
        scores_budget: usize,
    ) -> Result<Tensor> {
        let Some(nag) = nag else {
            return self.forward(hidden, Some(encoder), None, scores_budget);
        };
        use candle_gen::attention::{
            attend_nag, attention_budget_from_usize, AttnInputs, AttnPolicy,
        };
        let (b, sq, _) = hidden.dims3()?;
        let positive = encoder.dim(1)?;
        let negative = nag.rows(b)?;
        let text = Tensor::cat(&[encoder, &negative.to_dtype(encoder.dtype())?], 1)?;
        let (q, k, v) = self.project(hidden, Some(&text), None)?;
        let layout = candle_gen::gen_core::nag::NagLayout::cross(sq, positive, negative.dim(1)?)
            .map_err(|err| CandleError::Msg(err.to_string()))?;
        let mut policy =
            AttnPolicy::dense().with_budget(attention_budget_from_usize(scores_budget));
        policy.scale = candle_gen::gen_core::attention::AttnScale::Explicit(self.scale as f32);
        let inputs = AttnInputs::new(&q, &k, &v).with_nag(candle_gen::gen_core::nag::AttnNag {
            layout: &layout,
            config: &nag.config,
        });
        let o = attend_nag("anima", inputs, policy)?;
        let o = o
            .transpose(1, 2)?
            .reshape((b, sq, self.heads * self.head_dim))?;
        Ok(self.to_out.forward(&o)?)
    }

    /// The per-head normalized `[B, heads, S, head_dim]` query, key and value of one call: keys and
    /// values from `encoder` (cross-attention) or from `hidden` (self-attention, with RoPE).
    fn project(
        &self,
        hidden: &Tensor,
        encoder: Option<&Tensor>,
        rope: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, sq, _) = hidden.dims3()?;
        let kv_src = encoder.unwrap_or(hidden);
        let sk = kv_src.dim(1)?;

        let (q, k, v) = if let Some(pack) = &self.projection_pack {
            candle_gen::train::profile::cohort_reuse("anima:frozen-projection-pack");
            if encoder.is_none() {
                let mut ys = pack
                    .forward_adapt(hidden, &[&self.to_q, &self.to_k, &self.to_v])?
                    .into_iter();
                (ys.next().unwrap(), ys.next().unwrap(), ys.next().unwrap())
            } else {
                let mut ys = pack
                    .forward_adapt(kv_src, &[&self.to_k, &self.to_v])?
                    .into_iter();
                (
                    self.to_q.forward(hidden)?,
                    ys.next().unwrap(),
                    ys.next().unwrap(),
                )
            }
        } else {
            (
                self.to_q.forward(hidden)?,
                self.to_k.forward(kv_src)?,
                self.to_v.forward(kv_src)?,
            )
        };
        let q = q.reshape((b, sq, self.heads, self.head_dim))?;
        let k = k.reshape((b, sk, self.heads, self.head_dim))?;
        let v = v.reshape((b, sk, self.heads, self.head_dim))?;

        // per-head q/k RMSNorm (over the head_dim).
        let q = rms_norm(&q, &self.norm_q, ATTN_QK_NORM_EPS)?;
        let k = rms_norm(&k, &self.norm_k, ATTN_QK_NORM_EPS)?;

        let (q, k) = match rope {
            Some((cos, sin)) => (
                apply_rope_half(&q, cos, sin)?,
                apply_rope_half(&k, cos, sin)?,
            ),
            None => (q, k),
        };

        // [b,s,h,hd] -> [b,h,s,hd]
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        Ok((q, k, v))
    }

    fn prepare_training(&mut self, cross: bool) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        if self.projection_pack.is_none() {
            self.projection_pack = if cross {
                FrozenProjectionPack::prepare_adapt(&mut [&mut self.to_k, &mut self.to_v])?
            } else {
                FrozenProjectionPack::prepare_adapt(&mut [
                    &mut self.to_q,
                    &mut self.to_k,
                    &mut self.to_v,
                ])?
            };
        }
        Ok(())
    }

    /// Visit this attention's four adaptable projections (`{prefix}.{q,k,v,output}_proj`) for the
    /// additive-adapter walk (sc-10640).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.q_proj"), &mut self.to_q)?;
        f(&format!("{prefix}.k_proj"), &mut self.to_k)?;
        f(&format!("{prefix}.v_proj"), &mut self.to_v)?;
        f(&format!("{prefix}.output_proj"), &mut self.to_out)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::tensor_bytes;
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.norm_q))
            .saturating_add(tensor_bytes(&self.norm_k))
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.projection_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        self.norm_q = self.norm_q.to_device(&Device::Cpu)?;
        self.norm_k = self.norm_k.to_device(&Device::Cpu)?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            projection_pack: None,
            norm_q: self.norm_q.to_device(device)?,
            norm_k: self.norm_k.to_device(device)?,
            heads: self.heads,
            head_dim: self.head_dim,
            scale: self.scale,
        })
    }
}

/// `FeedForward(mult=4, activation="gelu")` — `net.2(gelu_exact(net.0.proj(x)))`, no bias.
struct FeedForward {
    inner: candle_gen::mlp::FeedForward,
}

impl FeedForward {
    fn new(vb: &VarBuilder, prefix: &str) -> Result<Self> {
        let proj_in = AdaptLinear::detect(vb, &format!("{prefix}.layer1"))?;
        let proj_out = AdaptLinear::detect(vb, &format!("{prefix}.layer2"))?;
        Ok(Self {
            inner: candle_gen::mlp::FeedForward::new(
                proj_in,
                proj_out,
                candle_gen::mlp::ActivationKind::GeluExact,
            ),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.inner.forward(x)?)
    }

    /// Visit the FFN's two adaptable projections (`{prefix}.layer1`, `{prefix}.layer2`) for the
    /// additive-adapter walk (sc-10640).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.layer1"), self.inner.linear1_mut())?;
        f(&format!("{prefix}.layer2"), self.inner.linear2_mut())?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.inner
            .linear1()
            .base_weight_bytes()
            .saturating_add(self.inner.linear2().base_weight_bytes())
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.inner.linear1_mut().offload_frozen_base_to_host()?;
        self.inner.linear2_mut().offload_frozen_base_to_host()?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            inner: candle_gen::mlp::FeedForward::new(
                self.inner.linear1().copy_base_to_device(device)?,
                self.inner.linear2().copy_base_to_device(device)?,
                self.inner.activation(),
            ),
        })
    }
}

/// `CosmosTransformerBlock`: gated self-attn → gated cross-attn → gated FF.
struct Block {
    norm1: AdaLayerNormZero,
    attn1: Attention,
    norm2: AdaLayerNormZero,
    attn2: Attention,
    norm3: AdaLayerNormZero,
    ff: FeedForward,
}

impl Block {
    fn new(vb: &VarBuilder, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            norm1: AdaLayerNormZero::new(vb, &format!("{prefix}.adaln_modulation_self_attn"))?,
            attn1: Attention::new(vb, &format!("{prefix}.self_attn"), cfg)?,
            norm2: AdaLayerNormZero::new(vb, &format!("{prefix}.adaln_modulation_cross_attn"))?,
            attn2: Attention::new(vb, &format!("{prefix}.cross_attn"), cfg)?,
            norm3: AdaLayerNormZero::new(vb, &format!("{prefix}.adaln_modulation_mlp"))?,
            ff: FeedForward::new(vb, &format!("{prefix}.mlp"))?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Tensor,
        encoder: &Tensor,
        embedded: &Tensor,
        temb: &Tensor,
        rope: (&Tensor, &Tensor),
        scores_budget: usize,
        nag: Option<&AnimaNag>,
    ) -> Result<Tensor> {
        // 1. self attention (RoPE)
        let (normed, gate) = self.norm1.forward(hidden, embedded, temb)?;
        let attn = self
            .attn1
            .forward(&normed, None, Some(rope), scores_budget)?;
        let hidden = (hidden + gate.broadcast_mul(&attn)?)?;
        // 2. cross attention (no RoPE). No attention mask over the conditioner's 512-token output: the
        // diffusers reference leaves the zero-padded positions UNMASKED (condition_embedder_anima.py:346,
        // transformer_cosmos.py:204 SDPA attn_mask=None). Padded keys are zero vectors, not −inf. Do NOT
        // "fix" this into a mask — it would introduce a conditioning divergence.
        let (normed, gate) = self.norm2.forward(&hidden, embedded, temb)?;
        let attn = self
            .attn2
            .forward_cross_nag(&normed, encoder, nag, scores_budget)?;
        let hidden = (hidden + gate.broadcast_mul(&attn)?)?;
        // 3. feed forward
        let (normed, gate) = self.norm3.forward(&hidden, embedded, temb)?;
        let ff = self.ff.forward(&normed)?;
        Ok((hidden + gate.broadcast_mul(&ff)?)?)
    }

    /// Visit this block's 16 adaptable projections (self/cross attn q/k/v/out, the three adaLN
    /// modulation `.1`/`.2` pairs, ff layer1/layer2) for the additive-adapter walk (sc-10640).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        self.norm1
            .visit_adaptable_mut(&format!("{prefix}.adaln_modulation_self_attn"), f)?;
        self.attn1
            .visit_adaptable_mut(&format!("{prefix}.self_attn"), f)?;
        self.norm2
            .visit_adaptable_mut(&format!("{prefix}.adaln_modulation_cross_attn"), f)?;
        self.attn2
            .visit_adaptable_mut(&format!("{prefix}.cross_attn"), f)?;
        self.norm3
            .visit_adaptable_mut(&format!("{prefix}.adaln_modulation_mlp"), f)?;
        self.ff.visit_adaptable_mut(&format!("{prefix}.mlp"), f)?;
        Ok(())
    }
}

struct StreamedCosmosBlocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    path: std::path::PathBuf,
    prefix: String,
    dtype: DType,
    window_size: usize,
}

impl candle_gen::train::block_swap::SwappableBlock for Block {
    fn base_weight_bytes(&self) -> u64 {
        self.norm1
            .base_weight_bytes()
            .saturating_add(self.attn1.base_weight_bytes())
            .saturating_add(self.norm2.base_weight_bytes())
            .saturating_add(self.attn2.base_weight_bytes())
            .saturating_add(self.norm3.base_weight_bytes())
            .saturating_add(self.ff.base_weight_bytes())
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.norm1.offload_base_to_host()?;
        self.attn1.offload_base_to_host()?;
        self.norm2.offload_base_to_host()?;
        self.attn2.offload_base_to_host()?;
        self.norm3.offload_base_to_host()?;
        self.ff.offload_base_to_host()?;
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            norm1: self.norm1.stage_to_device(device)?,
            attn1: self.attn1.stage_to_device(device)?,
            norm2: self.norm2.stage_to_device(device)?,
            attn2: self.attn2.stage_to_device(device)?,
            norm3: self.norm3.stage_to_device(device)?,
            ff: self.ff.stage_to_device(device)?,
        })
    }
}

/// The full Cosmos-Predict2 DiT.
pub struct CosmosDiT {
    patch_embed: AdaptLinear, // x_embedder.proj.1
    time_embed: TimeEmbed,
    blocks: Vec<Block>,
    streamed_blocks: Option<StreamedCosmosBlocks>,
    norm_out: AdaLayerNorm,
    proj_out: AdaptLinear, // final_layer.linear
    cfg: DitConfig,
    device: Device,
    load_id: u64,
    training_rope: Vec<PreparedRope>,
}

impl CosmosDiT {
    /// `vb` is a VarBuilder rooted at the checkpoint's DiT prefix (`"net"` or
    /// `"model.diffusion_model"`); keys are the original Cosmos names.
    pub fn new(vb: &VarBuilder, cfg: DitConfig) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Block::new(vb, &format!("blocks.{i}"), &cfg)?);
        }
        Ok(Self {
            patch_embed: AdaptLinear::detect(vb, "x_embedder.proj.1")?,
            time_embed: TimeEmbed::new(vb, &cfg)?,
            blocks,
            streamed_blocks: None,
            norm_out: AdaLayerNorm::new(vb, "final_layer.adaln_modulation", &cfg)?,
            proj_out: AdaptLinear::detect(vb, "final_layer.linear")?,
            cfg,
            device: vb.device().clone(),
            load_id: next_cosmos_dit_load_id(),
            training_rope: Vec::new(),
        })
    }

    /// Build a block-streamed Cosmos DiT backed by [`candle_gen::block_stack::CandleBlockStack`].
    pub fn new_streamed(
        path: std::path::PathBuf,
        prefix: String,
        cfg: DitConfig,
        dtype: DType,
        device: &Device,
        window_size: usize,
    ) -> Result<Self> {
        let layout = candle_gen::block_stack::BlockStackLayout::single_group(
            "anima_cosmos_dit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "blocks",
                "blocks.",
                candle_gen::block_stack::BlockGroupKind::SingleStream,
                cfg.num_layers,
            )
            .with_streamable(true),
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        let root_vb = candle_gen::mmap_var_builder(std::slice::from_ref(&path), dtype, device)?;
        let vb = if prefix.is_empty() {
            root_vb
        } else {
            root_vb.pp(&prefix)
        };
        Ok(Self {
            patch_embed: AdaptLinear::detect(&vb, "x_embedder.proj.1")?,
            time_embed: TimeEmbed::new(&vb, &cfg)?,
            blocks: Vec::new(),
            streamed_blocks: Some(StreamedCosmosBlocks {
                stack,
                path,
                prefix,
                dtype,
                window_size: window_size.max(1),
            }),
            norm_out: AdaLayerNorm::new(&vb, "final_layer.adaln_modulation", &cfg)?,
            proj_out: AdaptLinear::detect(&vb, "final_layer.linear")?,
            cfg,
            device: device.clone(),
            load_id: next_cosmos_dit_load_id(),
            training_rope: Vec::new(),
        })
    }

    pub(crate) fn training_geometry_bytes(&self, latents: &[&Tensor], dtype: DType) -> Result<u64> {
        let mut requests = Vec::new();
        let mut bytes = 0;
        for latent in latents {
            let request = PreparedRopeRequest::new(self.load_id, latent, self.cfg.patch_size)?
                .with_compute_dtype(dtype);
            if !requests.contains(&request) {
                let (t, h, w) = request.patch_geometry;
                bytes += (t * h * w * self.cfg.attention_head_dim * 8) as u64;
                requests.push(request);
            }
        }
        Ok(bytes)
    }

    /// Job-owned preparation after residual installation. Only invariant geometry is cached;
    /// the bundled trainable conditioner is evaluated on every micro-step.
    pub(crate) fn prepare_training(&mut self, latents: &[&Tensor], dtype: DType) -> Result<()> {
        for block in &mut self.blocks {
            block.attn1.prepare_training(false)?;
            block.attn2.prepare_training(true)?;
        }
        self.training_rope.clear();
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(());
        }
        for latent in latents {
            let request = PreparedRopeRequest::new(self.load_id, latent, self.cfg.patch_size)?
                .with_compute_dtype(dtype);
            if !self.training_rope.iter().any(|p| p.request == request) {
                self.training_rope.push(self.prepare_rope_request(request)?);
            }
        }
        Ok(())
    }

    pub fn config(&self) -> &DitConfig {
        &self.cfg
    }

    /// Whether the DiT loaded from a **packed** MLX tier (its projections are quantized). Probed on
    /// `proj_out` (`final_layer.linear`, in=hidden), like `candle-gen-wan`'s `is_packed` — a hidden-wide
    /// projection that is always group-64-packable, so it packs whenever the tier does. NOT `patch_embed`:
    /// its `in` (17·pt·ph·pw = 68) is not a multiple of the group size, so a converter may leave it dense
    /// even in a packed tier. A dense checkpoint packs none.
    pub fn is_packed(&self) -> bool {
        self.proj_out.is_packed()
    }

    /// The device the DiT weights live on — residual factors are read on CPU and moved here.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Walk every adaptable projection, invoking `f(path, &mut AdaptLinear)` once each with the
    /// projection's DiT-root-relative dotted path (`blocks.<i>.*` + the globals). The additive-adapter
    /// installer routes forward-time residuals through this (sc-10640; the candle analog of mlx-gen's
    /// `AdaptableHost` and of `candle-gen-wan`'s `visit_adaptable_mut`). Covers EVERY projection — not
    /// just the canonical 448 — so a residual routes exactly the surface the dense fold would.
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>,
    ) -> Result<()> {
        f("x_embedder.proj.1", &mut self.patch_embed)?;
        self.time_embed.visit_adaptable_mut("t_embedder.1", f)?;
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("blocks.{i}"), f)?;
        }
        self.norm_out
            .visit_adaptable_mut("final_layer.adaln_modulation", f)?;
        f("final_layer.linear", &mut self.proj_out)?;
        Ok(())
    }

    /// Patchify a `[B, C, 1, Hl, Wl]` latent (`C=17` after mask concat) to `[B, seq, C·pt·ph·pw]`.
    fn patchify(&self, x: &Tensor) -> Result<Tensor> {
        let (tokens, _) = candle_gen::patchify::patchify_3d(
            x,
            self.cfg.patch_size,
            candle_gen::patchify::PatchOrder::ChannelFirst,
        )?;
        Ok(tokens)
    }

    /// Inverse of [`patchify`] on `[B, seq, ph·pw·pt·out_ch]` → `[B, out_ch, 1, Hl, Wl]`.
    fn unpatchify(&self, x: &Tensor, pe_t: usize, pe_h: usize, pe_w: usize) -> Result<Tensor> {
        let (pt, ph, pw) = self.cfg.patch_size;
        let oc = self.cfg.out_channels;
        let b = x.dim(0)?;
        // [B, seq, ph*pw*pt*oc] -> [B, pe_t, pe_h, pe_w, ph, pw, pt, oc]
        let x = x.reshape(&[b, pe_t, pe_h, pe_w, ph, pw, pt, oc])?;
        // permute (0,7,1,6,2,4,3,5) -> [B, oc, pe_t, pt, pe_h, ph, pe_w, pw]
        let x = x
            .permute(&[0usize, 7, 1, 6, 2, 4, 3, 5][..])?
            .contiguous()?;
        // collapse patch pairs -> [B, oc, pe_t*pt, pe_h*ph, pe_w*pw]
        Ok(x.reshape((b, oc, pe_t * pt, pe_h * ph, pe_w * pw))?)
    }

    /// Denoise forward. `latents`: `[B, 16, 1, Hl, Wl]`. `sigma`: `[B]`. `encoder`: `[B, 512,
    /// text_embed_dim]`. Returns the velocity `[B, 16, 1, Hl, Wl]` in `dtype`.
    pub fn forward(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
    ) -> Result<Tensor> {
        if let Some(prepared) = self.training_rope_for(latents) {
            candle_gen::train::profile::cohort_reuse("anima:geometry-storage-hit");
            return self.forward_prepared(latents, sigma, encoder, dtype, prepared);
        }
        self.forward_unprepared(latents, sigma, encoder, dtype)
    }

    /// Original per-forward construction, also the bounded proof's numerical reference.
    pub(crate) fn forward_unprepared(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
    ) -> Result<Tensor> {
        let prepared = self.prepare_rope(latents)?;
        self.forward_prepared(latents, sigma, encoder, dtype, &prepared)
    }

    pub(crate) fn training_rope_for(&self, latents: &Tensor) -> Option<&PreparedRope> {
        self.training_rope.iter().find(|p| {
            p.request
                .validate(self.load_id, latents, self.cfg.patch_size)
                .is_ok()
        })
    }

    /// Prepare the geometry-derived tables once before entering a denoise loop.
    pub(crate) fn prepare_rope(&self, latents: &Tensor) -> Result<PreparedRope> {
        let request = PreparedRopeRequest::new(self.load_id, latents, self.cfg.patch_size)?;
        self.prepare_rope_request(request)
    }

    fn prepare_rope_request(&self, request: PreparedRopeRequest) -> Result<PreparedRope> {
        let (pe_t, pe_h, pe_w) = request.patch_geometry;
        Ok(PreparedRope {
            rope: cosmos_image_rope(&self.cfg, pe_t, pe_h, pe_w, &self.device)?,
            request,
        })
    }

    /// Run one denoise step against a request-scoped prepared RoPE handle.
    pub(crate) fn forward_prepared(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
        prepared: &PreparedRope,
    ) -> Result<Tensor> {
        self.forward_prepared_with_memory(
            latents,
            sigma,
            encoder,
            dtype,
            prepared,
            None,
            &candle_gen::gen_core::CancelFlag::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_with_memory(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
        prepared: &PreparedRope,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> Result<Tensor> {
        self.forward_prepared_with_memory_nag(
            latents,
            sigma,
            encoder,
            dtype,
            prepared,
            attn_scores_budget,
            cancel,
            None,
        )
    }

    /// [`Self::forward_prepared_with_memory`] with the NAG negative caption bound on every block's
    /// text cross-attention.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_with_memory_nag(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
        prepared: &PreparedRope,
        attn_scores_budget: Option<usize>,
        cancel: &candle_gen::gen_core::CancelFlag,
        nag: Option<&AnimaNag>,
    ) -> Result<Tensor> {
        let scores_budget = attn_scores_budget.unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        prepared
            .request
            .validate(self.load_id, latents, self.cfg.patch_size)?;
        let latents = latents.to_dtype(dtype)?;
        let (b, _c, t, hl, wl) = latents.dims5()?;
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (t / pt, hl / ph, wl / pw);

        // 1. concat the (all-zeros) padding-mask channel -> [B,17,1,Hl,Wl].
        let hidden = if self.cfg.concat_padding_mask {
            let pad = Tensor::zeros((b, 1, t, hl, wl), dtype, &self.device)?;
            Tensor::cat(&[&latents, &pad], 1)?
        } else {
            latents
        };

        // 2. Patchify + patch-embed -> [B, seq, hidden].
        let hidden = self.patch_embed.forward(&self.patchify(&hidden)?)?;

        // 3. time embedding.
        let (temb, embedded) = self.time_embed.forward(sigma, dtype)?;

        // 4. transformer blocks.
        let hidden = if let Some(streamed) = &self.streamed_blocks {
            let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
            let (out, _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &self.device,
                0,
                &config,
                cancel,
                hidden,
                &mut candle_gen::block_stack::NoopBlockHooks,
                || {
                    let root_vb = candle_gen::mmap_var_builder(
                        std::slice::from_ref(&streamed.path),
                        streamed.dtype,
                        &self.device,
                    )?;
                    Ok(if streamed.prefix.is_empty() {
                        root_vb
                    } else {
                        root_vb.pp(&streamed.prefix)
                    })
                },
                |vb, idx| Block::new(vb, &format!("blocks.{idx}"), &self.cfg),
                |block, cur_hidden, _kv, _ctx| {
                    block.forward(
                        &cur_hidden,
                        encoder,
                        &embedded,
                        &temb,
                        (&prepared.rope.cos, &prepared.rope.sin),
                        scores_budget,
                        nag,
                    )
                },
            )?;
            out
        } else {
            let mut hidden = hidden;
            for block in &self.blocks {
                hidden = block.forward(
                    &hidden,
                    encoder,
                    &embedded,
                    &temb,
                    (&prepared.rope.cos, &prepared.rope.sin),
                    scores_budget,
                    nag,
                )?;
            }
            hidden
        };

        // 5. output norm + projection + unpatchify.
        let hidden = self.norm_out.forward(&hidden, &embedded, &temb)?;
        let hidden = self.proj_out.forward(&hidden)?;
        self.unpatchify(&hidden, pe_t, pe_h, pe_w)
    }

    /// Frozen trunk (non-swapped) weight bytes for `SW-7433` block-residency planning.
    pub fn trunk_weight_bytes(&self) -> u64 {
        self.patch_embed
            .base_weight_bytes()
            .saturating_add(self.time_embed.base_weight_bytes())
            .saturating_add(self.norm_out.base_weight_bytes())
            .saturating_add(self.proj_out.base_weight_bytes())
    }

    /// Plan resident vs 1-block-window streamed training residency (`SW-7433`).
    pub fn block_residency_plan(
        &self,
        cfg: &candle_gen::gen_core::TrainingConfig,
        non_block_step_bytes: u64,
        budget_bytes: Option<u64>,
    ) -> Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        candle_gen::train::block_swap::plan_swappable_blocks(
            &self.blocks,
            cfg,
            self.trunk_weight_bytes(),
            non_block_step_bytes,
            budget_bytes,
        )
    }

    /// Offload frozen transformer block base weights to host (`Device::Cpu`), keeping trainable
    /// adapter `Var`s resident on device (`SW-7433`).
    pub fn offload_blocks_to_host(&mut self) -> Result<u64> {
        candle_gen::train::block_swap::offload_blocks_to_host(&mut self.blocks)
    }

    /// Per-block gradient-checkpointed backward with optional 1-block-window streaming (`SW-7433`).
    /// Threads `encoder` (conditioner output) explicitly through every block segment so `llm_adapter`
    /// receives exact cotangents across all blocks (sc-10522).
    #[allow(clippy::too_many_arguments)]
    pub fn checkpointed_backward_with_residency(
        &self,
        latents: &Tensor,
        sigma: &Tensor,
        encoder: &Tensor,
        dtype: DType,
        residency: gen_core_train::block_residency::ResolvedBlockResidency,
        vars: &[candle_gen::candle_core::Var],
        compute_loss: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<(
        f32,
        candle_gen::candle_core::backprop::GradStore,
        candle_gen::train::block_swap::BlockSwapDiagnostics,
    )> {
        use candle_gen::train::block_swap::{
            checkpointed_backward_with_block_swap, HostBlockWindow,
        };
        use candle_gen::train::gradient_checkpoint::Segment;

        let prepared_owned;
        let prepared = if let Some(p) = self.training_rope_for(latents) {
            candle_gen::train::profile::cohort_reuse("anima:geometry-storage-hit");
            p
        } else {
            prepared_owned = self.prepare_rope(latents)?;
            &prepared_owned
        };
        let latents = latents.to_dtype(dtype)?;
        let (b, _c, t, hl, wl) = latents.dims5()?;
        let (pt, ph, pw) = self.cfg.patch_size;
        let (pe_t, pe_h, pe_w) = (t / pt, hl / ph, wl / pw);

        let hidden = if self.cfg.concat_padding_mask {
            let pad = Tensor::zeros((b, 1, t, hl, wl), dtype, &self.device)?;
            Tensor::cat(&[&latents, &pad], 1)?
        } else {
            latents
        };
        let hidden0 = self.patch_embed.forward(&self.patchify(&hidden)?)?;
        let (temb, embedded) = self.time_embed.forward(sigma, dtype)?;

        let window = HostBlockWindow::new(&self.blocks, self.device.clone(), residency);
        let rope_cos = &prepared.rope.cos;
        let rope_sin = &prepared.rope.sin;
        let mut segments: Vec<Segment<'_>> = Vec::with_capacity(self.blocks.len() + 1);
        for i in 0..self.blocks.len() {
            let window = &window;
            segments.push(Box::new(move |state: &[Tensor]| {
                let block = window
                    .stage_block(i)
                    .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                let next_hidden = block
                    .forward(
                        &state[0],
                        &state[1],
                        &state[2],
                        &state[3],
                        (rope_cos, rope_sin),
                        candle_gen::ATTN_SCORES_BUDGET,
                        None,
                    )
                    .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                Ok(vec![
                    next_hidden,
                    state[1].clone(),
                    state[2].clone(),
                    state[3].clone(),
                ])
            }));
        }
        segments.push(Box::new(|state: &[Tensor]| {
            let hidden = self
                .norm_out
                .forward(&state[0], &state[2], &state[3])
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let hidden = self
                .proj_out
                .forward(&hidden)
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let pred = self
                .unpatchify(&hidden, pe_t, pe_h, pe_w)
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            let loss = compute_loss(&pred)
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            Ok(vec![loss])
        }));

        let (loss, mut grads, input_cotangents, diag) = checkpointed_backward_with_block_swap(
            &window,
            &segments,
            &[
                hidden0.clone(),
                encoder.clone(),
                embedded.clone(),
                temb.clone(),
            ],
            vars,
        )?;

        // Stitch cotangents back into upstream conditioner (`llm_adapter`) and trunk embedders.
        let mut upstream_terms: Vec<Tensor> = Vec::new();
        for (tensor, cot) in [&hidden0, encoder, &embedded, &temb]
            .into_iter()
            .zip(&input_cotangents)
        {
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
    //! Quant path (Q4 packed) exercised on candle's **CPU** backend: `AdaptLinear::detect` packed-detects
    //! an MLX-packed triple and the dequant-dense forward reproduces the affine grid — proving pack →
    //! load → forward on CPU, no CUDA. (The CUDA-only path is the int8 fast GEMM, which Anima does NOT
    //! use.)
    use super::*;
    use candle_gen::candle_core::safetensors::MmapedSafetensors;
    use candle_gen::candle_core::Device;
    use candle_gen::candle_nn::{Linear, Module};
    use candle_gen::quant::MLX_GROUP_SIZE;
    use candle_gen::testkit::tensor_cosine;
    use std::collections::HashMap;

    #[test]
    fn training_rope_identity_binds_compute_dtype_without_changing_other_scopes() {
        // Metadata only: dataset storage is F32, while every noisy DiT input is BF16.
        let stored = PreparedRopeRequest {
            model_load_id: 31,
            latent: TensorSpec {
                shape: vec![1, 16, 1, 8, 8],
                dtype: DType::F32,
                device: DeviceLocation::Cuda { gpu_id: 1 },
            },
            patch_geometry: (1, 4, 4),
        };
        let prepared = stored.clone().with_compute_dtype(DType::BF16);
        assert_ne!(prepared, stored, "F32 storage cannot key a BF16 forward");
        assert_eq!(prepared.latent.dtype, DType::BF16);
        assert_eq!(prepared.model_load_id, stored.model_load_id);
        assert_eq!(prepared.latent.shape, stored.latent.shape);
        assert_eq!(prepared.latent.device, stored.latent.device);
        assert_eq!(prepared.patch_geometry, stored.patch_geometry);
        assert_eq!(
            prepared.clone().with_compute_dtype(DType::BF16),
            prepared,
            "repeat preparation keeps the same strict request identity"
        );
        assert_ne!(prepared.clone().with_compute_dtype(DType::F16), prepared);
    }

    #[test]
    fn prepared_rope_request_reuses_once_and_rejects_stale_identity() -> Result<()> {
        let device = Device::Cpu;
        let latent = Tensor::zeros((1, 16, 1, 8, 8), DType::F32, &device)?;
        let prepared = PreparedRopeRequest::new(31, &latent, (1, 2, 2))?;

        // A render may replace the latent value on every step without rebuilding its RoPE tables.
        for _ in 0..2 {
            let next = Tensor::ones((1, 16, 1, 8, 8), DType::F32, &device)?;
            prepared.validate(31, &next, (1, 2, 2))?;
        }

        let changed_geometry = Tensor::zeros((1, 16, 1, 8, 12), DType::F32, &device)?;
        assert!(prepared.validate(31, &changed_geometry, (1, 2, 2)).is_err());
        let rebuilt = PreparedRopeRequest::new(31, &changed_geometry, (1, 2, 2))?;
        rebuilt.validate(31, &changed_geometry, (1, 2, 2))?;

        let wrong_dtype = latent.to_dtype(DType::F16)?;
        assert!(prepared.validate(31, &wrong_dtype, (1, 2, 2)).is_err());
        let mut wrong_device = prepared.clone();
        wrong_device.latent.device = DeviceLocation::Metal { gpu_id: 4 };
        assert!(wrong_device.validate(31, &latent, (1, 2, 2)).is_err());
        assert!(prepared.validate(32, &latent, (1, 2, 2)).is_err());
        Ok(())
    }

    /// Test-side MLX Q4 packer (group `g`): per-element 4-bit codes → u32 words (LSB-first nibbles).
    /// Returns `(wq [out, in/8] u32, scales [out, in/g], biases [out, in/g], affine grid [out, in])` —
    /// the exact packed-parts fixture `lin()` consumes, plus the affine grid the dequant reproduces.
    fn q4_packed(out_dim: usize, in_dim: usize, g: usize) -> (Tensor, Tensor, Tensor, Vec<f32>) {
        let dev = Device::Cpu;
        let codes: Vec<u8> = (0..out_dim * in_dim)
            .map(|i| ((i * 7 + i / 13) % 16) as u8)
            .collect();
        let gpr = in_dim / g;
        let groups = out_dim * gpr;
        let scales: Vec<f32> = (0..groups).map(|gi| 0.0625 * (gi as f32 + 1.0)).collect();
        let biases: Vec<f32> = (0..groups).map(|gi| -0.5 - 0.25 * gi as f32).collect();
        let grid: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| {
                let (row, col) = (i / in_dim, i % in_dim);
                let gi = row * gpr + col / g;
                scales[gi] * codes[i] as f32 + biases[gi]
            })
            .collect();
        let words: Vec<u32> = codes
            .chunks_exact(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &q)| acc | ((q as u32 & 0xF) << (4 * i)))
            })
            .collect();
        let wq = Tensor::from_vec(words, (out_dim, in_dim / 8), &dev).unwrap();
        let s = Tensor::from_vec(scales, (out_dim, gpr), &dev).unwrap();
        let b = Tensor::from_vec(biases, (out_dim, gpr), &dev).unwrap();
        (wq, s, b, grid)
    }

    /// A packed DiT projection (`.scales` present) loads packed and its dequant-dense forward matches
    /// the affine grid bit-exact on CPU; a dense sibling (no `.scales`) stays dense. Group size 64
    /// (Anima's tier), the `AdaptLinear::detect` default. This is the pack → load → forward CPU validation.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_dit_linear_loads_and_forwards_on_cpu() {
        let dev = Device::Cpu;
        let (out_dim, in_dim) = (64usize, 128usize); // in divisible by group 64
        let (wq, s, b, grid) = q4_packed(out_dim, in_dim, MLX_GROUP_SIZE);

        let mut map: HashMap<String, Tensor> = HashMap::new();
        map.insert("blocks.0.self_attn.q_proj.weight".into(), wq);
        map.insert("blocks.0.self_attn.q_proj.scales".into(), s);
        map.insert("blocks.0.self_attn.q_proj.biases".into(), b);
        // A dense sibling (no `.scales`) — the dense path must stay unchanged.
        map.insert(
            "blocks.0.self_attn.k_proj.weight".into(),
            Tensor::randn(0f32, 1f32, (out_dim, in_dim), &dev).unwrap(),
        );

        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().join("anima_q4.safetensors");
        candle_gen::candle_core::safetensors::save(&map, &tmp).unwrap();
        // SAFETY: just-written file, nothing else touches it during the test.
        let st = unsafe { MmapedSafetensors::new(&tmp).unwrap() };
        let vb = VarBuilder::from_backend(Box::new(st), DType::F32, dev.clone());

        let packed = AdaptLinear::detect(&vb, "blocks.0.self_attn.q_proj").unwrap();
        assert!(packed.is_packed(), "`.scales` ⇒ packed load");
        assert_eq!(packed.base_shape(), (out_dim, in_dim));
        let dense = AdaptLinear::detect(&vb, "blocks.0.self_attn.k_proj").unwrap();
        assert!(!dense.is_packed(), "no `.scales` ⇒ dense path");

        // The packed dequant-dense forward reproduces the affine grid on CPU.
        let grid_lin = Linear::new(
            Tensor::from_vec(grid, (out_dim, in_dim), &dev).unwrap(),
            None,
        );
        let x = Tensor::randn(0f32, 1f32, (4usize, in_dim), &dev).unwrap();
        let cos = tensor_cosine(
            &packed.forward(&x).unwrap(),
            &__model_proof_output!(grid_lin.forward(&x)).unwrap(),
        ) as f32;
        assert!(
            cos > 0.99999,
            "packed vs affine-grid cosine {cos:.6} (CPU dequant-dense)"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::packed_dit_linear_loads_and_forwards_on_cpu");
    }

    /// A tiny two-block Cosmos DiT config and deterministic weights for every key it loads.
    fn tiny_dit_weights(dev: &Device) -> (DitConfig, HashMap<String, Tensor>) {
        let cfg = DitConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 12,
            num_layers: 2,
            mlp_ratio: 2.0,
            text_embed_dim: 16,
            adaln_lora_dim: 8,
            max_size: (4, 8, 8),
            patch_size: (1, 2, 2),
            rope_scale: (1.0, 1.0, 1.0),
            concat_padding_mask: true,
        };
        let h = cfg.hidden_size();
        let hd = cfg.attention_head_dim;
        let lora = cfg.adaln_lora_dim;
        let ctx = cfg.text_embed_dim;
        let ff = (cfg.mlp_ratio * h as f32) as usize;
        let (pt, ph, pw) = cfg.patch_size;
        let patch_in = cfg.patch_in_channels() * pt * ph * pw;
        let proj_out = ph * pw * pt * cfg.out_channels;
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        let mut put = |k: &str, shape: &[usize], seed: usize| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|i| {
                    let v = (((i * 19 + seed * 37) % 101) as f32 / 101.0) * 2.0 - 1.0;
                    if k.ends_with("norm.weight") {
                        1.0 + 0.05 * v
                    } else {
                        0.15 * v
                    }
                })
                .collect();
            weights.insert(
                k.to_string(),
                Tensor::from_vec(vals, shape.to_vec(), dev).unwrap(),
            );
        };
        put("x_embedder.proj.1.weight", &[h, patch_in], 1);
        put("t_embedder.1.linear_1.weight", &[3 * h, h], 2);
        put("t_embedder.1.linear_2.weight", &[3 * h, 3 * h], 3);
        put("t_embedding_norm.weight", &[h], 4);
        for i in 0..cfg.num_layers {
            let b = format!("blocks.{i}");
            let base = 10 + i * 20;
            for (mi, m) in [
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ]
            .iter()
            .enumerate()
            {
                put(&format!("{b}.{m}.1.weight"), &[lora, h], base + mi * 2);
                put(
                    &format!("{b}.{m}.2.weight"),
                    &[3 * h, lora],
                    base + mi * 2 + 1,
                );
            }
            for (ai, (attn, kv_in)) in [("self_attn", h), ("cross_attn", ctx)].iter().enumerate() {
                let s = base + 6 + ai * 6;
                put(&format!("{b}.{attn}.q_proj.weight"), &[h, h], s);
                put(&format!("{b}.{attn}.k_proj.weight"), &[h, *kv_in], s + 1);
                put(&format!("{b}.{attn}.v_proj.weight"), &[h, *kv_in], s + 2);
                put(&format!("{b}.{attn}.output_proj.weight"), &[h, h], s + 3);
                put(&format!("{b}.{attn}.q_norm.weight"), &[hd], s + 4);
                put(&format!("{b}.{attn}.k_norm.weight"), &[hd], s + 5);
            }
            put(&format!("{b}.mlp.layer1.weight"), &[ff, h], base + 18);
            put(&format!("{b}.mlp.layer2.weight"), &[h, ff], base + 19);
        }
        put("final_layer.adaln_modulation.1.weight", &[lora, h], 90);
        put("final_layer.adaln_modulation.2.weight", &[2 * h, lora], 91);
        put("final_layer.linear.weight", &[proj_out, h], 92);

        (cfg, weights)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_dit_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let (cfg, weights) = tiny_dit_weights(&dev);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("anima_tiny.safetensors");
        candle_gen::candle_core::safetensors::save(&weights, &path).unwrap();
        let vb = VarBuilder::from_tensors(weights, DType::F32, &dev);
        let resident = CosmosDiT::new(&vb, cfg).unwrap();

        let streamed =
            CosmosDiT::new_streamed(path, String::new(), cfg, DType::F32, &dev, 1).unwrap();
        let latents = Tensor::randn(0f32, 0.5f32, (1, 4, 1, 4, 4), &dev).unwrap();
        let sigma = Tensor::full(0.5f32, 1, &dev).unwrap();
        let encoder = Tensor::randn(0f32, 0.5f32, (1, 6, 16), &dev).unwrap();
        let prepared_res = resident.prepare_rope(&latents).unwrap();
        let prepared_str = streamed.prepare_rope(&latents).unwrap();

        let want = resident
            .forward_prepared(&latents, &sigma, &encoder, DType::F32, &prepared_res)
            .unwrap();
        let got = streamed
            .forward_prepared_with_memory(
                &latents,
                &sigma,
                &encoder,
                DType::F32,
                &prepared_str,
                Some(16),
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
            "anima resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_streamed_dit_and_chunked_attention_parity");
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// NAG guides only the DiT text cross-attention: a two-branch oracle per cross-attention, NAG off
    /// is the ordinary forward, a negative caption equal to the positive one reproduces the unguided
    /// trunk (so self-attention, the MLP and the adaLN path are untouched), and one negative caption
    /// serves a batch.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_dit_text_cross_attention() {
        let dev = Device::Cpu;
        let (cfg, weights) = tiny_dit_weights(&dev);
        let vb = VarBuilder::from_tensors(weights, DType::F32, &dev);
        let dit = CosmosDiT::new(&vb, cfg).unwrap();
        // alpha = 1 with a tau that never clips: guided = (1 + phi) * positive - phi * negative.
        let config = candle_gen::gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let budget = candle_gen::ATTN_SCORES_BUDGET;

        let attn = &dit.blocks[0].attn2;
        let hidden = Tensor::randn(0f32, 0.5f32, (1, 4, cfg.hidden_size()), &dev).unwrap();
        let encoder = Tensor::randn(0f32, 0.5f32, (1, 6, 16), &dev).unwrap();
        let negative = Tensor::randn(0f32, 0.5f32, (1, 5, 16), &dev).unwrap();
        let nag = AnimaNag::new(negative.clone(), config.clone());
        let positive_only =
            __model_proof_output!(attn.forward(&hidden, Some(&encoder), None, budget)).unwrap();
        let negative_only = attn
            .forward(&hidden, Some(&negative), None, budget)
            .unwrap();
        let guided =
            __model_proof_output!(attn.forward_cross_nag(&hidden, &encoder, Some(&nag), budget))
                .unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        assert!(max_abs_diff(&guided, &oracle) < 1e-4, "two-branch oracle");
        assert!(max_abs_diff(&guided, &positive_only) > 1e-3, "NAG moves it");
        let off = attn
            .forward_cross_nag(&hidden, &encoder, None, budget)
            .unwrap();
        assert_eq!(max_abs_diff(&off, &positive_only), 0.0);

        // The whole trunk.
        let latents = Tensor::randn(0f32, 0.5f32, (1, 4, 1, 4, 4), &dev).unwrap();
        let sigma = Tensor::full(0.5f32, 1, &dev).unwrap();
        let prepared = dit.prepare_rope(&latents).unwrap();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let run = |nag: Option<&AnimaNag>| {
            dit.forward_prepared_with_memory_nag(
                &latents,
                &sigma,
                &encoder,
                DType::F32,
                &prepared,
                None,
                &cancel,
                nag,
            )
            .unwrap()
        };
        let unguided = dit
            .forward_prepared(&latents, &sigma, &encoder, DType::F32, &prepared)
            .unwrap();
        assert_eq!(max_abs_diff(&run(None), &unguided), 0.0, "NAG off");
        let on = __model_proof_output!(dit.forward_prepared_with_memory_nag(
            &latents,
            &sigma,
            &encoder,
            DType::F32,
            &prepared,
            None,
            &cancel,
            Some(&nag),
        ))
        .unwrap();
        assert!(max_abs_diff(&on, &unguided) > 1e-4, "NAG moves the trunk");
        let same = AnimaNag::new(encoder.clone(), config.clone());
        assert!(
            max_abs_diff(&run(Some(&same)), &unguided) < 1e-4,
            "neutral negative"
        );

        // One negative caption serves every sample of a batch.
        let batch_latents =
            Tensor::cat(&[&latents, &latents.affine(0.5, 0.1).unwrap()], 0).unwrap();
        let batch_sigma = Tensor::full(0.5f32, 2, &dev).unwrap();
        let batch_encoder = Tensor::cat(&[&encoder, &encoder], 0).unwrap();
        let batch_prepared = dit.prepare_rope(&batch_latents).unwrap();
        let batched = dit
            .forward_prepared_with_memory_nag(
                &batch_latents,
                &batch_sigma,
                &batch_encoder,
                DType::F32,
                &batch_prepared,
                None,
                &cancel,
                Some(&nag),
            )
            .unwrap();
        assert!(
            max_abs_diff(&batched.narrow(0, 0, 1).unwrap(), &on) < 1e-5,
            "batched sample"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_guides_only_the_dit_text_cross_attention");
    }
}

/// SW-6129: the Cosmos adaLN sites are the shared fused AdaLN, bit-identical to
/// `layer_norm_no_affine` + `modulate`.
#[cfg(test)]
mod adaln_route_tests {
    use super::*;
    use crate::nn::{layer_norm_no_affine, modulate};

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let mut s = seed | 1;
        let v: Vec<f32> = (0..dims.iter().product::<usize>())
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

    /// Cosmos-Predict2 2B width (hidden 2048): `x [2, 30, D]`, `[2, 1, D]` scale / shift views of
    /// a `[2, 3·D]` chunk (the AdaLayerNormZero layout).
    fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let d = 2048;
        let x = values(&[2, 30, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let e = values(&[2, 3 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        let parts = e.chunk(3, 1).unwrap();
        (
            x,
            parts[1].unsqueeze(1).unwrap(),
            parts[0].unsqueeze(1).unwrap(),
        )
    }

    #[test]
    fn fused_adaln_site_matches_the_former_chain() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, scale, shift) = operands(dtype, &Device::Cpu);
            let got = ln_modulate(&x, &scale, &shift).unwrap();
            let normed = layer_norm_no_affine(&x, NORM_EPS).unwrap();
            let want = modulate(&normed, &scale, &shift).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// CUDA bf16 (native-precision chain): the site takes the fused AdaLN and is bit-identical to
    /// the same call with the kernel switch off.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 1;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x, scale, shift) = operands(DType::BF16, &dev);
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let on = ln_modulate(&x, &scale, &shift).unwrap();
        let c_on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((c_on.fused, c_on.reference_total()), (CALLS, 0), "{c_on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let off = ln_modulate(&x, &scale, &shift).unwrap();
        let c_off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(c_off.reference_for("disabled"), CALLS, "{c_off}");
        ADALN_PATH.set_enabled(Some(true));
        let (a, b) = (bits(&on), bits(&off));
        let mismatches = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!(
            "anima adaln (bf16 native, D=2048): {mismatches} of {} differ; on {c_on}, off {c_off}",
            a.len()
        );
        assert_eq!(mismatches, 0);
    }
}
