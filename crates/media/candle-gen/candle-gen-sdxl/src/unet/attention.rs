//! Attention Based Building Blocks
use candle_core::{DType, Result, Tensor, TensorId, D};
use candle_gen::train::lora::{lora_linear_detect, lora_linear_no_bias_detect, LoraLinear};
use candle_gen::train::projection::FrozenProjectionPack;
use candle_nn as nn;
use candle_nn::Module;

use super::{layer_norm_to_device, DenseGroupNorm};

fn layer_norm_training(norm: &nn::LayerNorm, x: &Tensor) -> Result<Tensor> {
    if !x.track_op() && !norm.weight().track_op() {
        return __model_proof_output!(norm.forward(x));
    }
    candle_gen::train::profile::cohort_reuse("sdxl-or-kolors:differentiable-LayerNorm");
    let xf = x.to_dtype(DType::F32)?;
    let centered = xf.broadcast_sub(&xf.mean_keepdim(D::Minus1)?)?;
    let variance = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let normalized = centered
        .broadcast_div(&(variance + norm.eps())?.sqrt()?)?
        .to_dtype(x.dtype())?;
    let y = normalized.broadcast_mul(norm.weight())?;
    match norm.bias() {
        Some(bias) => y.broadcast_add(bias),
        None => Ok(y),
    }
}

// sc-9416: every attention/FF/proj Linear in this vendored UNet packed-detects through the shared
// `candle_gen::quant` seam — the MLX SDXL tiers (SceneWorks/sdxl-base-mlx q4/q8) pack the whole Linear
// surface (attn `to_q/k/v/out.0`, GEGLU `ff.net.0.proj`, `ff.net.2`, and the linear `proj_in/proj_out`),
// while convolutions + norms stay dense. A dense diffusers checkpoint has no `.scales` sibling, so
// `linear_detect` takes the plain dense path unchanged (the vendored-vs-stock parity test still holds).

#[derive(Clone, Debug)]
struct GeGlu {
    // sc-11103: `ff.net.0.proj` is a `LoraLinear` (frozen packed/dense base + optional forward-time
    // additive residual) rather than a bare `QLinear`, so a distill LoRA can ride it **additively** on a
    // packed tier instead of dequant-folding the FF (the bulk of the UNet). With no residual installed it
    // is byte-identical to the previous `QLinear` (the packed base IS a `QLinear`; the dense arm is the
    // same `candle_nn::linear`), so inference / training are unchanged.
    proj: LoraLinear,
    span: tracing::Span,
}

impl GeGlu {
    fn new(vs: nn::VarBuilder, dim_in: usize, dim_out: usize, group_size: usize) -> Result<Self> {
        let proj = lora_linear_detect(dim_in, dim_out * 2, &vs, "proj", group_size)?;
        let span = tracing::span!(tracing::Level::TRACE, "geglu");
        Ok(Self { proj, span })
    }

    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&mut self.proj)
    }
}

impl Module for GeGlu {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let hidden_states_and_gate = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        &hidden_states_and_gate[0] * hidden_states_and_gate[1].gelu()?
    }
}

/// A feed-forward layer.
#[derive(Clone, Debug)]
struct FeedForward {
    project_in: GeGlu,
    // sc-11103: `ff.net.2` is a `LoraLinear` (see [`GeGlu::proj`]) so the FF output projection also takes
    // a distill LoRA additively on a packed tier. Byte-identical with no residual.
    linear: LoraLinear,
    span: tracing::Span,
}

impl FeedForward {
    // The glu parameter in the python code is unused?
    // https://github.com/huggingface/diffusers/blob/d3d22ce5a894becb951eec03e663951b28d45135/src/diffusers/models/attention.py#L347
    /// Creates a new feed-forward layer based on some given input dimension, some
    /// output dimension, and a multiplier to be used for the intermediary layer.
    fn new(
        vs: nn::VarBuilder,
        dim: usize,
        dim_out: Option<usize>,
        mult: usize,
        group_size: usize,
    ) -> Result<Self> {
        let inner_dim = dim * mult;
        let dim_out = dim_out.unwrap_or(dim);
        let vs = vs.pp("net");
        let project_in = GeGlu::new(vs.pp("0"), dim, inner_dim, group_size)?;
        let linear = lora_linear_detect(inner_dim, dim_out, &vs, "2", group_size)?;
        let span = tracing::span!(tracing::Level::TRACE, "ff");
        Ok(Self {
            project_in,
            linear,
            span,
        })
    }

    /// Visit the two adaptable FF projections (`ff.net.0.proj`, `ff.net.2`) so a distill LoRA can
    /// install additive residuals on them (sc-11103) — the FF is the bulk of the UNet, so keeping it
    /// packed (residual, not dequant-fold) is the whole point of the packed-tier additive path.
    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.project_in.visit_lora_mut(f)?;
        f(&mut self.linear)
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let xs = self.project_in.forward(xs)?;
        self.linear.forward(&xs)
    }
}

// The trainable vendored UNet (sc-5165) drops flash-attention: candle's flash kernel is a
// `CustomOp3` with no `bwd`, so it cannot back-propagate and is unusable in a training forward. The
// trainer constructs every attention with `use_flash_attn = false`, so this stub is never reached;
// it stays only to keep `CrossAttention::attention` structurally identical to the stock module this
// is vendored from. The live inference path is the dense math path, which now runs the vendored
// budgeted UNet; only the (currently-unreachable) flash-attn branch would use the stock UNet.
fn flash_attn(_: &Tensor, _: &Tensor, _: &Tensor, _: f32, _: bool) -> Result<Tensor> {
    unimplemented!("flash-attn has no backward in candle; the trainable UNet uses the math path")
}

/// Whether the shared router's pick for a native-dtype (f16/bf16) cross / self-attention call keeps
/// the operands as they are and goes through the shared helper: any fused kernel (FlashAttention,
/// or an opted-in INT8 QK / Sol-Attn route — [`candle_gen::AttentionKernel::is_fused`]). Only the
/// materialized route takes the f32-upcast fallback. Testing `== Flash` here would turn an INT8
/// opt-in into "flash lost, INT8 never run" (the upcast operands are f32, which INT8 refuses).
fn takes_native_fused_path(kernel: candle_gen::AttentionKernel) -> bool {
    kernel.is_fused()
}
/// The negative text of Normalized Attention Guidance (NAG, [`candle_gen::gen_core::nag`]) for the
/// UNet's text cross-attention.
///
/// Encoded once per render through the same text encoders as the positive context. Only the
/// cross-attention (`attn2`) of the UNet reads it: self-attention, the IP-Adapter image branch and a
/// ControlNet never do, and pooled text and `time_ids` stay positive-only.
#[derive(Clone, Debug)]
pub struct NagText {
    family: &'static str,
    negative: Tensor,
    config: candle_gen::gen_core::NagConfig,
}

impl NagText {
    /// `negative` is the encoded negative prompt, `[1 or B, rows, cross_attention_dim]`, in the
    /// context dtype. `family` names the route in the execution receipt.
    pub fn new(
        family: &'static str,
        negative: Tensor,
        config: candle_gen::gen_core::NagConfig,
    ) -> Self {
        Self {
            family,
            negative,
            config,
        }
    }

    /// The encoded negative prompt.
    pub fn negative(&self) -> &Tensor {
        &self.negative
    }

    /// The resolved guidance controls.
    pub fn config(&self) -> &candle_gen::gen_core::NagConfig {
        &self.config
    }

    /// The negative rows for a call of `batch` samples. One encoded prompt serves every sample.
    fn negative_rows(&self, batch: usize) -> Result<Tensor> {
        let (rows, len, dim) = self.negative.dims3()?;
        match rows {
            _ if rows == batch => Ok(self.negative.clone()),
            1 => self.negative.broadcast_as((batch, len, dim))?.contiguous(),
            _ => {
                candle_core::bail!("sdxl NAG: {rows} negative caption rows for a batch of {batch}")
            }
        }
    }
}

/// The NAG layout of one text cross-attention: the latent rows are the guided queries, and the
/// keys are the positive caption rows followed by the negative caption rows.
pub fn cross_nag_layout(
    target: usize,
    positive: usize,
    negative: usize,
) -> Result<candle_gen::gen_core::nag::NagLayout> {
    candle_gen::gen_core::nag::NagLayout::cross(target, positive, negative)
        .map_err(|err| candle_core::Error::Msg(err.to_string()))
}

#[derive(Clone, Debug)]
pub struct CrossAttention {
    training_pack: Option<FrozenProjectionPack>,
    self_attention: bool,
    training_kv: Vec<(TensorId, TensorId, TensorId, Tensor, Tensor)>,
    // sc-5165: the four SDXL LoRA/LoKr target projections are `LoraLinear` (frozen base + optional
    // trainable residual) rather than `nn::Linear`. With no adapter installed they are exactly the
    // stock `nn::Linear` (forward parity is pinned by a CPU test), so inference is unchanged.
    to_q: LoraLinear,
    to_k: LoraLinear,
    to_v: LoraLinear,
    to_out: LoraLinear,
    heads: usize,
    scale: f64,
    span: tracing::Span,
    span_attn: tracing::Span,
    span_softmax: tracing::Span,
    use_flash_attn: bool,
    // IP-Adapter decoupled cross-attention (sc-5491): extra bias-free K/V projections for the image /
    // identity tokens, installed only on the cross-attn (`attn2`) modules. When present AND IP tokens
    // are set, `o += ip_scale · sdpa(q, to_k_ip(ip), to_v_ip(ip))` before the output projection. Both
    // `None` on a plain (training / stock) attention, so `forward` is byte-unchanged there — the
    // vendored-vs-stock parity test still holds.
    to_k_ip: Option<nn::Linear>,
    to_v_ip: Option<nn::Linear>,
    // The IP tokens + scale, constant across the denoise (computed once from the reference embedding),
    // so set once per generation via [`set_ip`](CrossAttention::set_ip) rather than threaded per step.
    ip_tokens: Option<Tensor>,
    ip_scale: f64,
    // sc-9424 (F-054 sibling): the head-shaped image-token K/V (`[B·heads, N_ip, head_dim]` each),
    // precomputed ONCE from the constant `ip_tokens` at [`set_ip`](CrossAttention::set_ip) time and
    // reused on every denoise step. `to_k_ip(ip_tokens)`/`to_v_ip(ip_tokens)` are step-invariant — the
    // tokens and the projection weights never change across a render — so projecting them per step was
    // pure wasted recompute (the identical finding F-054 fixed for the FLUX XLabs IP-Adapter). Cached
    // here (not in a `RefCell`) because `set_ip` already runs per-render with `&mut self` and the exact
    // constant tokens: the cache is populated at set time and cleared when the tokens are cleared/changed,
    // so it is naturally scoped to a single render and can never serve stale K/V from a prior generate().
    // The reuse is bit-identical to recomputing the projections each step.
    ip_kv: Option<(Tensor, Tensor)>,
}

impl CrossAttention {
    // Defaults should be heads = 8, dim_head = 64, context_dim = None
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vs: nn::VarBuilder,
        query_dim: usize,
        context_dim: Option<usize>,
        heads: usize,
        dim_head: usize,
        use_flash_attn: bool,
        group_size: usize,
    ) -> Result<Self> {
        let self_attention = context_dim.is_none();
        let inner_dim = dim_head * heads;
        let context_dim = context_dim.unwrap_or(query_dim);
        let scale = 1.0 / f64::sqrt(dim_head as f64);
        // sc-9416: the four SDXL attention projections packed-detect their frozen base — a packed MLX
        // tier loads a `QLinear` base (inference-only, no adapter); a dense checkpoint loads the plain
        // `nn::Linear` base exactly as before, so the LoRA/LoKr trainer + IP-adapter paths are unchanged.
        let to_q = lora_linear_no_bias_detect(query_dim, inner_dim, &vs, "to_q", group_size)?;
        let to_k = lora_linear_no_bias_detect(context_dim, inner_dim, &vs, "to_k", group_size)?;
        let to_v = lora_linear_no_bias_detect(context_dim, inner_dim, &vs, "to_v", group_size)?;
        let to_out = lora_linear_detect(inner_dim, query_dim, &vs, "to_out.0", group_size)?;
        let span = tracing::span!(tracing::Level::TRACE, "xa");
        let span_attn = tracing::span!(tracing::Level::TRACE, "xa-attn");
        let span_softmax = tracing::span!(tracing::Level::TRACE, "xa-softmax");
        Ok(Self {
            training_pack: None,
            self_attention,
            training_kv: Vec::new(),
            to_q,
            to_k,
            to_v,
            to_out,
            heads,
            scale,
            span,
            span_attn,
            span_softmax,
            use_flash_attn,
            to_k_ip: None,
            to_v_ip: None,
            ip_tokens: None,
            ip_scale: 0.0,
            ip_kv: None,
        })
    }

    pub(super) fn training_cache_bytes(&self, contexts: &[Tensor]) -> usize {
        if self.self_attention {
            return 0;
        }
        let (Some(k), Some(v)) = (self.to_k.dense_base(), self.to_v.dense_base()) else {
            return 0;
        };
        if k.weight().track_op() || v.weight().track_op() {
            return 0;
        }
        contexts
            .iter()
            .filter(|context| !context.track_op())
            .map(|context| {
                let rows = context.elem_count() / context.dims()[context.rank() - 1];
                rows * (k.weight().dims()[0] + v.weight().dims()[0])
                    * context.dtype().size_in_bytes()
            })
            .sum()
    }

    pub(super) fn prepare_training(&mut self, contexts: &[Tensor]) -> Result<()> {
        self.training_kv.clear();
        self.training_pack = if !candle_gen::train::comparison::projection_enabled() {
            None
        } else if self.self_attention {
            FrozenProjectionPack::prepare_lora(&mut [
                &mut self.to_q,
                &mut self.to_k,
                &mut self.to_v,
            ])?
        } else {
            FrozenProjectionPack::prepare_lora(&mut [&mut self.to_k, &mut self.to_v])?
        };
        if candle_gen::train::comparison::cache_enabled() && !self.self_attention {
            if let (Some(k), Some(v)) = (self.to_k.dense_base(), self.to_v.dense_base()) {
                if !k.weight().track_op() && !v.weight().track_op() {
                    for context in contexts.iter().filter(|context| !context.track_op()) {
                        // Only frozen bases enter the cache. Live adapter residuals are reapplied
                        // on every forward from the current factors, including after optimizer updates.
                        let key = __model_proof_output!(k.forward(context))?;
                        let value = __model_proof_output!(v.forward(context))?;
                        self.training_kv.push((
                            context.id(),
                            k.weight().id(),
                            v.weight().id(),
                            key,
                            value,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn reshape_heads_to_batch_dim(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, dim) = xs.dims3()?;
        xs.reshape((batch_size, seq_len, self.heads, dim / self.heads))?
            .transpose(1, 2)?
            .reshape((batch_size * self.heads, seq_len, dim / self.heads))
    }

    fn reshape_batch_dim_to_heads(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, dim) = xs.dims3()?;
        xs.reshape((batch_size / self.heads, self.heads, seq_len, dim))?
            .transpose(1, 2)?
            .reshape((batch_size / self.heads, seq_len, dim * self.heads))
    }

    /// The shared fused attention for the native-dtype (f16/bf16) operands, when the shared router
    /// selects a fused kernel (SW-6130): FlashAttention, or the opted-in INT8 QK kernel (SW-6131 /
    /// SW-6132; f32 operands — Kolors' packed UNet — run at bf16 inside the shared dispatch). Each
    /// keeps its scores and softmax in f32 internally, so the f32 upcast below — which exists for
    /// the materialized path's numerics — has nothing to add. `None` (CPU, Metal, no fused kernel
    /// compiled or eligible, the toggle off, a training step) keeps that path.
    fn fused_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<Option<Tensor>> {
        // Skip even the reshapes where no fused kernel can run (they are all CUDA kernels).
        if !query.device().is_cuda() {
            return Ok(None);
        }
        let (batch_heads, query_len, dim) = query.dims3()?;
        let batch = batch_heads / self.heads;
        let key_len = key.dim(1)?;
        let q = query.reshape((batch, self.heads, query_len, dim))?;
        let k = key.reshape((batch, self.heads, key_len, dim))?;
        let v = value.reshape((batch, self.heads, key_len, dim))?;
        if !takes_native_fused_path(candle_gen::fused_attention::route_attention_kernel(
            &q, &k, &v, None,
        )) {
            return Ok(None);
        }
        Ok(Some(
            candle_gen::sdpa_budgeted_bhsd(
                &q,
                &k,
                &v,
                self.scale,
                None,
                |s| nn::ops::softmax(s, D::Minus1),
                crate::request_attention_budget(),
            )?
            .reshape((batch_heads, query_len, dim))?,
        ))
    }

    fn attention(&self, query: &Tensor, key: &Tensor, value: &Tensor) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let xs = if self.use_flash_attn {
            let init_dtype = query.dtype();
            let q = query
                .to_dtype(candle_core::DType::F16)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            let k = key
                .to_dtype(candle_core::DType::F16)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            let v = value
                .to_dtype(candle_core::DType::F16)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            flash_attn(&q, &k, &v, self.scale as f32, false)?
                .transpose(1, 2)?
                .squeeze(0)?
                .to_dtype(init_dtype)?
        } else if let Some(fused) = self.fused_attention(query, key, value)? {
            fused
        } else {
            let in_dtype = query.dtype();
            let query = query.to_dtype(DType::F32)?;
            let key = key.to_dtype(DType::F32)?;
            let value = value.to_dtype(DType::F32)?;
            // The composable `softmax` (not the fused `softmax_last_dim`): the fused kernel is a
            // `CustomOp` with no backward, so grads would never reach `to_q`/`to_k` through the scores
            // (sc-5165). Numerically identical, so the stock forward-parity test still holds.
            //
            // i32-overflow guard (sc-9116): `query`/`key`/`value` are `[B·heads, seq, dim]` (heads folded
            // into batch). The self-attn scores `[B·heads, seq, seq]` reach `8·65536² ≈ 3.4e10 > i32::MAX`
            // at a 2048² render (256×256 top-block latent tokens), silently corrupting the tail rows on
            // the candle CUDA kernels. The shared budgeted helper chunks over the query rows
            // (byte-identical for common sizes; cross-attn to the fixed 77-token context is a single pass).
            // `self.scale` is already applied to `key` in the un-guarded path via `key.t()·scale`; the
            // helper applies it to the scores instead (`(q·kᵀ)·scale` == `q·(kᵀ·scale)`).
            let _enter = self.span_softmax.enter();
            let (batch_heads, query_len, dim) = query.dims3()?;
            let batch = batch_heads / self.heads;
            let key_len = key.dim(1)?;
            candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
                &query.reshape((batch, self.heads, query_len, dim))?,
                &key.reshape((batch, self.heads, key_len, dim))?,
                &value.reshape((batch, self.heads, key_len, dim))?,
                self.scale,
                None,
                |s| nn::ops::softmax(s, D::Minus1),
                crate::request_attention_budget(),
            )?
            .reshape((batch_heads, query_len, dim))?
            .to_dtype(in_dtype)?
        };
        self.reshape_batch_dim_to_heads(&xs)
    }

    pub fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (query, key, value) = if let Some(context) = context {
            let key = self
                .training_kv
                .iter()
                .find(|(id, _, _, _, _)| *id == context.id());
            let (key, value) = match key {
                Some((_, k_id, v_id, key, value)) => {
                    candle_gen::train::profile::cohort_reuse(
                        "sdxl-or-kolors:frozen-cross-base-KV-storage-hit",
                    );
                    if self.to_k.dense_base().map(|b| b.weight().id()) != Some(*k_id)
                        || self.to_v.dense_base().map(|b| b.weight().id()) != Some(*v_id)
                    {
                        candle_core::bail!(
                            "SDXL prepared conditioning invalidated by base replacement"
                        );
                    }
                    (
                        self.to_k.apply_residuals(context, key.clone())?,
                        self.to_v.apply_residuals(context, value.clone())?,
                    )
                }
                None => match &self.training_pack {
                    Some(pack) if !self.self_attention => {
                        let values =
                            pack.forward_lora(&context.contiguous()?, &[&self.to_k, &self.to_v])?;
                        (values[0].clone(), values[1].clone())
                    }
                    _ => (
                        self.to_k.forward(&context.contiguous()?)?,
                        self.to_v.forward(&context.contiguous()?)?,
                    ),
                },
            };
            (self.to_q.forward(xs)?, key, value)
        } else {
            match &self.training_pack {
                Some(pack) if self.self_attention => {
                    let values = pack.forward_lora(xs, &[&self.to_q, &self.to_k, &self.to_v])?;
                    candle_gen::train::profile::cohort_reuse("sdxl:actual-frozen-projection-pack");
                    (values[0].clone(), values[1].clone(), values[2].clone())
                }
                _ => (
                    self.to_q.forward(xs)?,
                    self.to_k.forward(xs)?,
                    self.to_v.forward(xs)?,
                ),
            }
        };
        let query = self.reshape_heads_to_batch_dim(&query)?;
        let key = self.reshape_heads_to_batch_dim(&key)?;
        let value = self.reshape_heads_to_batch_dim(&value)?;
        let mut xs = self.attention(&query, &key, &value)?;
        // IP-Adapter decoupled branch (sc-5491): reuse the text query against the image/identity
        // tokens' own K/V, scaled and added before the output projection. A no-op (skipped) unless the
        // K/V cache is populated (installed AND tokens set) — so the training / stock path is unchanged.
        // sc-9424 (F-054 sibling): the image-token K/V are precomputed ONCE in `set_ip` (they are
        // step-invariant) and reused here every step — bit-identical to `to_k_ip(ip_tokens)` /
        // `to_v_ip(ip_tokens)` per step, but without the redundant per-step projection.
        if let Some((key_ip, value_ip)) = &self.ip_kv {
            let ip_out = self.attention(&query, key_ip, value_ip)?;
            xs = (xs + (ip_out * self.ip_scale)?)?;
        }
        self.to_out.forward(&xs)
    }

    /// [`forward`](Self::forward) with the NAG negative text bound. A self-attention, or a call
    /// without NAG, is exactly [`forward`](Self::forward). Otherwise the text cross-attention reads
    /// the positive and negative caption rows packed on the key axis, with one query, through the
    /// shared NAG attention; the IP-Adapter branch is added afterwards from the same query, unguided.
    pub fn forward_nag(
        &self,
        xs: &Tensor,
        context: Option<&Tensor>,
        nag: Option<&NagText>,
    ) -> Result<Tensor> {
        let (Some(nag), Some(context), false) = (nag, context, self.self_attention) else {
            return self.forward(xs, context);
        };
        let _enter = self.span.enter();
        let (batch, target, _) = xs.dims3()?;
        let negative = nag.negative_rows(batch)?;
        let layout = cross_nag_layout(target, context.dim(1)?, negative.dim(1)?)?;
        let text = Tensor::cat(&[context, &negative], 1)?.contiguous()?;
        let query = self.to_q.forward(xs)?;
        let key = self.to_k.forward(&text)?;
        let value = self.to_v.forward(&text)?;
        let to_heads = |t: &Tensor| -> Result<Tensor> {
            let (b, rows, dim) = t.dims3()?;
            t.reshape((b, rows, self.heads, dim / self.heads))?
                .transpose(1, 2)?
                .contiguous()
        };
        let guided = self.nag_attention(
            &to_heads(&query)?,
            &to_heads(&key)?,
            &to_heads(&value)?,
            &layout,
            nag,
        )?;
        let (b, heads, rows, dim) = guided.dims4()?;
        let mut xs = guided.transpose(1, 2)?.reshape((b, rows, heads * dim))?;
        if let Some((key_ip, value_ip)) = &self.ip_kv {
            let query = self.reshape_heads_to_batch_dim(&query)?;
            let ip_out = self.attention(&query, key_ip, value_ip)?;
            xs = (xs + (ip_out * self.ip_scale)?)?;
        }
        self.to_out.forward(&xs)
    }

    /// The shared NAG attention over `[B, heads, rows, head_dim]` operands. Like
    /// [`attention`](Self::attention), a fused kernel keeps the native dtype and the materialized
    /// route runs in f32.
    fn nag_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        layout: &candle_gen::gen_core::nag::NagLayout,
        nag: &NagText,
    ) -> Result<Tensor> {
        use candle_gen::attention::{
            attend_nag, attention_budget_from_usize, AttnInputs, AttnPolicy,
        };
        let _enter = self.span_attn.enter();
        let in_dtype = q.dtype();
        let fused = takes_native_fused_path(candle_gen::fused_attention::route_attention_kernel(
            q, k, v, None,
        ));
        let cast = |t: &Tensor| {
            if fused {
                Ok(t.clone())
            } else {
                t.to_dtype(DType::F32)
            }
        };
        let (q, k, v) = (cast(q)?, cast(k)?, cast(v)?);
        let mut policy = AttnPolicy::dense().with_budget(attention_budget_from_usize(
            crate::request_attention_budget(),
        ));
        policy.scale = candle_gen::gen_core::attention::AttnScale::Explicit(self.scale as f32);
        let inputs = AttnInputs::new(&q, &k, &v).with_nag(candle_gen::gen_core::nag::AttnNag {
            layout,
            config: &nag.config,
        });
        attend_nag(nag.family, inputs, policy)
            .map_err(|err| match err {
                candle_gen::CandleError::Candle(err) => err,
                other => candle_core::Error::Msg(other.to_string()),
            })?
            .to_dtype(in_dtype)
    }

    /// Visit the four adaptable projections (`to_q`/`to_k`/`to_v`/`to_out.0`) so a
    /// [`LoraHost`](candle_gen::train::lora::LoraHost) can install or clear adapters (sc-5165).
    pub fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&mut self.to_q)?;
        f(&mut self.to_k)?;
        f(&mut self.to_v)?;
        f(&mut self.to_out)?;
        Ok(())
    }

    pub(crate) fn clear_training_caches(&mut self) {
        self.training_pack = None;
        self.training_kv.clear();
    }

    fn base_weight_bytes(&self) -> u64 {
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
    }

    /// Install the IP-Adapter decoupled K/V projections (sc-5491): `k_ip`/`v_ip` are the
    /// `ip_adapter.{n}.to_k_ip/to_v_ip` weights (`[inner, cross_attention_dim]`, bias-free).
    pub fn install_ip<P: Into<nn::Linear>>(&mut self, k_ip: P, v_ip: P) {
        self.to_k_ip = Some(k_ip.into());
        self.to_v_ip = Some(v_ip.into());
        // sc-9424: any precomputed K/V from an earlier `set_ip` was projected with the OLD weights;
        // drop it so the next `set_ip` rebuilds against these freshly-installed projections. (Install is
        // a one-time load-time op that always precedes `set_ip`, so this is defensive, not hot-path.)
        self.ip_kv = None;
    }

    /// Set (or clear, with `None`) the IP tokens + scale used by [`forward`](Self::forward)'s decoupled
    /// branch. Constant across the denoise, so set once per generation; the clone is cheap (the face
    /// tokens are `[B, 16, 2048]`).
    ///
    /// sc-9424 (F-054 sibling): because the image tokens are step-invariant, this also PRECOMPUTES the
    /// head-shaped IP K/V (`to_k_ip(tokens)` / `to_v_ip(tokens)`, reshaped to `[B·heads, N_ip, head_dim]`)
    /// ONCE here — the `forward` decoupled branch then reuses the cache every step instead of re-running
    /// the projections per step. Clearing the tokens (or passing new ones) rebuilds/clears the cache, so
    /// it is scoped to a single render and never serves stale K/V across `generate()` calls. Returns an
    /// error only if the projection reshape fails; a no-op (clears the cache) when the decoupled K/V are
    /// not installed or `tokens` is `None`.
    pub fn set_ip(&mut self, tokens: Option<&Tensor>, scale: f64) -> Result<()> {
        self.ip_tokens = tokens.cloned();
        self.ip_scale = scale;
        self.ip_kv = match (&self.to_k_ip, &self.to_v_ip, &self.ip_tokens) {
            (Some(to_k_ip), Some(to_v_ip), Some(ip_tokens)) => {
                let key_ip = self.reshape_heads_to_batch_dim(&to_k_ip.forward(ip_tokens)?)?;
                let value_ip = self.reshape_heads_to_batch_dim(&to_v_ip.forward(ip_tokens)?)?;
                Some((key_ip, value_ip))
            }
            _ => None,
        };
        Ok(())
    }

    pub(crate) fn apply_precomputed_ip(&mut self, ip_kv: Option<(Tensor, Tensor)>, ip_scale: f64) {
        self.ip_kv = ip_kv;
        self.ip_scale = ip_scale;
    }

    /// Test-only: whether the four attention projections loaded packed (a pre-quantized MLX tier) —
    /// used to assert sc-9416 packed-detect fired on the SDXL `to_q/k/v/out.0` key layout.
    #[cfg(test)]
    pub(crate) fn all_projections_packed(&self) -> bool {
        self.to_q.is_packed()
            && self.to_k.is_packed()
            && self.to_v.is_packed()
            && self.to_out.is_packed()
    }
}

/// A basic Transformer block.
#[derive(Clone, Debug)]
struct BasicTransformerBlock {
    attn1: CrossAttention,
    ff: FeedForward,
    attn2: CrossAttention,
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    norm3: nn::LayerNorm,
    span: tracing::Span,
}

impl BasicTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: nn::VarBuilder,
        dim: usize,
        n_heads: usize,
        d_head: usize,
        context_dim: Option<usize>,
        use_flash_attn: bool,
        group_size: usize,
    ) -> Result<Self> {
        let attn1 = CrossAttention::new(
            vs.pp("attn1"),
            dim,
            None,
            n_heads,
            d_head,
            use_flash_attn,
            group_size,
        )?;
        let ff = FeedForward::new(vs.pp("ff"), dim, None, 4, group_size)?;
        let attn2 = CrossAttention::new(
            vs.pp("attn2"),
            dim,
            context_dim,
            n_heads,
            d_head,
            use_flash_attn,
            group_size,
        )?;
        let norm1 = nn::layer_norm(dim, 1e-5, vs.pp("norm1"))?;
        let norm2 = nn::layer_norm(dim, 1e-5, vs.pp("norm2"))?;
        let norm3 = nn::layer_norm(dim, 1e-5, vs.pp("norm3"))?;
        let span = tracing::span!(tracing::Level::TRACE, "basic-transformer");
        Ok(Self {
            attn1,
            ff,
            attn2,
            norm1,
            norm2,
            norm3,
            span,
        })
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        self.forward_nag(xs, context, None)
    }

    /// The block with the NAG negative text bound: only `attn2` reads it.
    fn forward_nag(
        &self,
        xs: &Tensor,
        context: Option<&Tensor>,
        nag: Option<&NagText>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let xs = (self
            .attn1
            .forward(&layer_norm_training(&self.norm1, xs)?, None)?
            + xs)?;
        let xs =
            (self
                .attn2
                .forward_nag(&layer_norm_training(&self.norm2, &xs)?, context, nag)?
                + xs)?;
        self.ff.forward(&layer_norm_training(&self.norm3, &xs)?)? + xs
    }

    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.attn1.visit_lora_mut(f)?;
        self.attn2.visit_lora_mut(f)?;
        // sc-11103: the FF projections join the adaptable walk so a packed-tier distill LoRA rides them
        // additively. The trainer's `build_lora_targets` matches only `SDXL_ATTN_TARGETS`, so these extra
        // leaves are visited-but-unmatched during training (no behavior change there).
        self.ff.visit_lora_mut(f)?;
        Ok(())
    }

    /// Visit this block's **cross-attention** (`attn2` only — never the self-attn `attn1`) for the
    /// IP-Adapter install / token-set walk (sc-5491).
    fn visit_cross_attn_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CrossAttention) -> Result<()>,
    ) -> Result<()> {
        f(&mut self.attn2)
    }

    fn visit_attention_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CrossAttention) -> Result<()>,
    ) -> Result<()> {
        f(&mut self.attn1)?;
        f(&mut self.attn2)
    }

    fn move_norms_to(&mut self, device: &candle_core::Device) -> Result<()> {
        layer_norm_to_device(&mut self.norm1, device)?;
        layer_norm_to_device(&mut self.norm2, device)?;
        layer_norm_to_device(&mut self.norm3, device)
    }

    fn base_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::layer_norm_bytes;
        self.attn1
            .base_weight_bytes()
            .saturating_add(self.attn2.base_weight_bytes())
            .saturating_add(self.ff.project_in.proj.base_weight_bytes())
            .saturating_add(self.ff.linear.base_weight_bytes())
            .saturating_add(layer_norm_bytes(&self.norm1))
            .saturating_add(layer_norm_bytes(&self.norm2))
            .saturating_add(layer_norm_bytes(&self.norm3))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpatialTransformerConfig {
    pub depth: usize,
    pub num_groups: usize,
    pub context_dim: Option<usize>,
    pub use_linear_projection: bool,
}

impl Default for SpatialTransformerConfig {
    fn default() -> Self {
        Self {
            depth: 1,
            num_groups: 32,
            context_dim: None,
            use_linear_projection: false,
        }
    }
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum Proj {
    Conv2d(nn::Conv2d),
    // sc-9416: the linear projection variant (SDXL's `use_linear_projection = true`) packed-detects.
    // sc-11103: as a `LoraLinear` (frozen packed/dense base + optional additive residual) so a distill
    // LoRA rides `proj_in`/`proj_out` additively on a packed tier. Byte-identical with no residual.
    Linear(LoraLinear),
}

/// File-backed streaming source for `SpatialTransformer` blocks (`CandleBlockStack`).
#[derive(Debug, Clone)]
pub struct SpatialTransformerStreamSource {
    pub files: Vec<std::path::PathBuf>,
    pub dtype: DType,
    pub device: candle_core::Device,
    pub group_size: usize,
    pub window_size: usize,
}

thread_local! {
    static ACTIVE_SPATIAL_STREAM_SOURCE: std::cell::RefCell<
        Option<std::sync::Arc<SpatialTransformerStreamSource>>,
    > = const { std::cell::RefCell::new(None) };
}

/// Scope a [`SpatialTransformerStreamSource`] while constructing an SDXL-family UNet so every
/// `SpatialTransformer` sub-stack defers its `BasicTransformerBlock`s to `CandleBlockStack`.
pub fn with_spatial_transformer_stream_source<T>(
    source: Option<std::sync::Arc<SpatialTransformerStreamSource>>,
    f: impl FnOnce() -> T,
) -> T {
    struct Guard(Option<std::sync::Arc<SpatialTransformerStreamSource>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE_SPATIAL_STREAM_SOURCE.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let previous = ACTIVE_SPATIAL_STREAM_SOURCE
        .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), source));
    let _guard = Guard(previous);
    f()
}

#[derive(Debug, Clone)]
struct StreamedCrossAttnIp {
    heads: usize,
    to_k_ip: Option<nn::Linear>,
    to_v_ip: Option<nn::Linear>,
    ip_scale: f64,
    ip_kv: Option<(Tensor, Tensor)>,
}

impl StreamedCrossAttnIp {
    fn new(heads: usize) -> Self {
        Self {
            heads,
            to_k_ip: None,
            to_v_ip: None,
            ip_scale: 0.0,
            ip_kv: None,
        }
    }

    fn install_ip(&mut self, k_ip: nn::Linear, v_ip: nn::Linear) {
        self.to_k_ip = Some(k_ip);
        self.to_v_ip = Some(v_ip);
        self.ip_kv = None;
    }

    fn set_ip(&mut self, tokens: Option<&Tensor>, scale: f64) -> Result<()> {
        self.ip_scale = scale;
        self.ip_kv = match (&self.to_k_ip, &self.to_v_ip, tokens) {
            (Some(to_k_ip), Some(to_v_ip), Some(ip_tokens)) => {
                let reshape = |t: Tensor| -> Result<Tensor> {
                    let (b, seq, dim) = t.dims3()?;
                    t.reshape((b, seq, self.heads, dim / self.heads))?
                        .transpose(1, 2)?
                        .reshape((b * self.heads, seq, dim / self.heads))
                };
                let key_ip = reshape(to_k_ip.forward(ip_tokens)?)?;
                let value_ip = reshape(to_v_ip.forward(ip_tokens)?)?;
                Some((key_ip, value_ip))
            }
            _ => None,
        };
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct StreamedSpatialBlocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    source: std::sync::Arc<SpatialTransformerStreamSource>,
    prefix: String,
    inner_dim: usize,
    n_heads: usize,
    d_head: usize,
    context_dim: Option<usize>,
    use_flash_attn: bool,
    group_size: usize,
    ip_states: Vec<StreamedCrossAttnIp>,
}

// Aka Transformer2DModel
#[derive(Clone, Debug)]
pub struct SpatialTransformer {
    norm: DenseGroupNorm,
    proj_in: Proj,
    transformer_blocks: Vec<BasicTransformerBlock>,
    streamed_blocks: Option<StreamedSpatialBlocks>,
    proj_out: Proj,
    span: tracing::Span,
    pub config: SpatialTransformerConfig,
}

impl SpatialTransformer {
    pub fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        n_heads: usize,
        d_head: usize,
        use_flash_attn: bool,
        config: SpatialTransformerConfig,
    ) -> Result<Self> {
        Self::new_gs(
            vs,
            in_channels,
            n_heads,
            d_head,
            use_flash_attn,
            config,
            candle_gen::quant::MLX_GROUP_SIZE,
        )
    }

    /// As [`new`](Self::new), but at an explicit MLX packed `group_size` (sc-9416). The linear
    /// `proj_in`/`proj_out` (SDXL's `use_linear_projection = true`) packed-detect; the conv-projection
    /// variant stays dense (SDXL doesn't use it, and MLX affine-packs only Linear/matmul weights).
    #[allow(clippy::too_many_arguments)]
    pub fn new_gs(
        vs: nn::VarBuilder,
        in_channels: usize,
        n_heads: usize,
        d_head: usize,
        use_flash_attn: bool,
        config: SpatialTransformerConfig,
        group_size: usize,
    ) -> Result<Self> {
        let inner_dim = n_heads * d_head;
        let norm = DenseGroupNorm::new(config.num_groups, in_channels, 1e-6, vs.pp("norm"))?;
        let proj_in = if config.use_linear_projection {
            Proj::Linear(lora_linear_detect(
                in_channels,
                inner_dim,
                &vs,
                "proj_in",
                group_size,
            )?)
        } else {
            Proj::Conv2d(nn::conv2d(
                in_channels,
                inner_dim,
                1,
                Default::default(),
                vs.pp("proj_in"),
            )?)
        };
        let stream_source = ACTIVE_SPATIAL_STREAM_SOURCE.with(|cell| cell.borrow().clone());
        let vs_tb = vs.pp("transformer_blocks");
        let (transformer_blocks, streamed_blocks) = if let Some(source) = stream_source {
            let layout = candle_gen::block_stack::BlockStackLayout::single_group(
                "sdxl_spatial_transformer",
                candle_gen::block_stack::BlockGroupLayout::new(
                    "transformer_blocks",
                    "transformer_blocks.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    config.depth,
                )
                .with_streamable(true),
            );
            let stack = candle_gen::block_stack::CandleBlockStack::new(layout)
                .map_err(|err| candle_core::Error::Msg(err.to_string()))?;
            (
                Vec::new(),
                Some(StreamedSpatialBlocks {
                    stack,
                    group_size: source.group_size,
                    source,
                    prefix: vs_tb.prefix(),
                    inner_dim,
                    n_heads,
                    d_head,
                    context_dim: config.context_dim,
                    use_flash_attn,
                    ip_states: (0..config.depth)
                        .map(|_| StreamedCrossAttnIp::new(n_heads))
                        .collect(),
                }),
            )
        } else {
            let mut transformer_blocks = Vec::with_capacity(config.depth);
            for index in 0..config.depth {
                let tb = BasicTransformerBlock::new(
                    vs_tb.pp(index.to_string()),
                    inner_dim,
                    n_heads,
                    d_head,
                    config.context_dim,
                    use_flash_attn,
                    group_size,
                )?;
                transformer_blocks.push(tb);
            }
            (transformer_blocks, None)
        };
        let proj_out = if config.use_linear_projection {
            Proj::Linear(lora_linear_detect(
                in_channels,
                inner_dim,
                &vs,
                "proj_out",
                group_size,
            )?)
        } else {
            Proj::Conv2d(nn::conv2d(
                inner_dim,
                in_channels,
                1,
                Default::default(),
                vs.pp("proj_out"),
            )?)
        };
        let span = tracing::span!(tracing::Level::TRACE, "spatial-transformer");
        Ok(Self {
            norm,
            proj_in,
            transformer_blocks,
            streamed_blocks,
            proj_out,
            span,
            config,
        })
    }

    pub fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        self.forward_nag(xs, context, None)
    }

    /// [`forward`](Self::forward) with the NAG negative text bound on every block's `attn2`.
    pub fn forward_nag(
        &self,
        xs: &Tensor,
        context: Option<&Tensor>,
        nag: Option<&NagText>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (batch, _channel, height, weight) = xs.dims4()?;
        let residual = xs;
        let xs = self.norm.forward(xs)?;
        let (inner_dim, xs) = match &self.proj_in {
            Proj::Conv2d(p) => {
                let xs = p.forward(&xs)?;
                let inner_dim = xs.dim(1)?;
                let xs = xs
                    .transpose(1, 2)?
                    .t()?
                    .reshape((batch, height * weight, inner_dim))?;
                (inner_dim, xs)
            }
            Proj::Linear(p) => {
                let inner_dim = xs.dim(1)?;
                let xs = xs
                    .transpose(1, 2)?
                    .t()?
                    .reshape((batch, height * weight, inner_dim))?;
                (inner_dim, p.forward(&xs)?)
            }
        };
        let xs = if let Some(streamed) = &self.streamed_blocks {
            let config =
                candle_gen::block_stack::BlockStackConfig::windowed(streamed.source.window_size);
            let cancel = candle_gen::gen_core::CancelFlag::default();
            let (out, _diag) = candle_gen::block_stack::run_streamed(
                &streamed.stack,
                &streamed.source.device,
                0,
                &config,
                &cancel,
                xs,
                &mut candle_gen::block_stack::NoopBlockHooks,
                || {
                    candle_gen::mmap_var_builder(
                        &streamed.source.files,
                        streamed.source.dtype,
                        &streamed.source.device,
                    )
                },
                |vb, idx| {
                    let block_vb = if streamed.prefix.is_empty() {
                        vb.pp(idx.to_string())
                    } else {
                        vb.pp(&streamed.prefix).pp(idx.to_string())
                    };
                    let mut block = BasicTransformerBlock::new(
                        block_vb,
                        streamed.inner_dim,
                        streamed.n_heads,
                        streamed.d_head,
                        streamed.context_dim,
                        streamed.use_flash_attn,
                        streamed.group_size,
                    )?;
                    if let Some(ip) = streamed.ip_states.get(idx) {
                        block
                            .attn2
                            .apply_precomputed_ip(ip.ip_kv.clone(), ip.ip_scale);
                    }
                    Ok(block)
                },
                |block, cur_xs, _kv, _ctx| Ok(block.forward_nag(&cur_xs, context, nag)?),
            )
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?;
            out
        } else {
            let mut xs = xs;
            for block in self.transformer_blocks.iter() {
                xs = block.forward_nag(&xs, context, nag)?;
            }
            xs
        };
        let xs = match &self.proj_out {
            Proj::Conv2d(p) => p.forward(
                &xs.reshape((batch, height, weight, inner_dim))?
                    .t()?
                    .transpose(1, 2)?,
            )?,
            Proj::Linear(p) => p
                .forward(&xs)?
                .reshape((batch, height, weight, inner_dim))?
                .t()?
                .transpose(1, 2)?,
        };
        xs + residual
    }

    pub(crate) fn install_ip_from_iter<P: Into<nn::Linear>>(
        &mut self,
        pairs: &mut impl Iterator<Item = (P, P)>,
    ) -> Result<()> {
        if let Some(streamed) = &mut self.streamed_blocks {
            for slot in &mut streamed.ip_states {
                match pairs.next() {
                    Some((k, v)) => slot.install_ip(k.into(), v.into()),
                    None => {
                        candle_core::bail!("ip_adapter: fewer K/V pairs than UNet cross-attentions")
                    }
                }
            }
            return Ok(());
        }
        for block in &mut self.transformer_blocks {
            match pairs.next() {
                Some((k, v)) => block.attn2.install_ip(k, v),
                None => {
                    candle_core::bail!("ip_adapter: fewer K/V pairs than UNet cross-attentions")
                }
            }
        }
        Ok(())
    }

    pub(crate) fn set_ip_all(&mut self, tokens: Option<&Tensor>, scale: f64) -> Result<()> {
        if let Some(streamed) = &mut self.streamed_blocks {
            for slot in &mut streamed.ip_states {
                slot.set_ip(tokens, scale)?;
            }
            return Ok(());
        }
        for block in &mut self.transformer_blocks {
            block.attn2.set_ip(tokens, scale)?;
        }
        Ok(())
    }

    /// Visit every adaptable projection in this transformer (sc-5165): the linear `proj_in`/`proj_out`
    /// (sc-11103 — when `use_linear_projection`, the SDXL case; the conv-projection variant is not a
    /// Linear adapter target) and every block's attention + FF projections.
    pub fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        if let Proj::Linear(p) = &mut self.proj_in {
            f(p)?;
        }
        for block in self.transformer_blocks.iter_mut() {
            block.visit_lora_mut(f)?;
        }
        if let Proj::Linear(p) = &mut self.proj_out {
            f(p)?;
        }
        Ok(())
    }

    pub(crate) fn move_norms_to(&mut self, device: &candle_core::Device) -> Result<()> {
        self.norm.move_to_device(device)?;
        if let Proj::Conv2d(c) = &mut self.proj_in {
            *c = candle_gen::train::block_swap::conv2d_to_device(c, device)?;
        }
        if let Proj::Conv2d(c) = &mut self.proj_out {
            *c = candle_gen::train::block_swap::conv2d_to_device(c, device)?;
        }
        for block in &mut self.transformer_blocks {
            block.move_norms_to(device)?;
        }
        Ok(())
    }

    pub(crate) fn base_weight_bytes(&self) -> u64 {
        let proj_bytes = |p: &Proj| match p {
            Proj::Conv2d(c) => candle_gen::train::block_swap::conv2d_bytes(c),
            Proj::Linear(l) => l.base_weight_bytes(),
        };
        let blocks: u64 = self
            .transformer_blocks
            .iter()
            .map(BasicTransformerBlock::base_weight_bytes)
            .sum();
        self.norm
            .base_weight_bytes()
            .saturating_add(proj_bytes(&self.proj_in))
            .saturating_add(blocks)
            .saturating_add(proj_bytes(&self.proj_out))
    }

    /// Visit every transformer block's cross-attention for the IP-Adapter install / token-set walk
    /// (sc-5491) — in block order, so an install consumes the K/V pairs in the diffusers attn order.
    pub fn visit_cross_attn_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CrossAttention) -> Result<()>,
    ) -> Result<()> {
        for block in self.transformer_blocks.iter_mut() {
            block.visit_cross_attn_mut(f)?;
        }
        Ok(())
    }

    pub fn visit_attention_mut(
        &mut self,
        f: &mut dyn FnMut(&mut CrossAttention) -> Result<()>,
    ) -> Result<()> {
        for block in self.transformer_blocks.iter_mut() {
            block.visit_attention_mut(f)?;
        }
        Ok(())
    }

    /// Test-only: whether the linear `proj_in`/`proj_out` loaded packed (sc-9416). Conv-projection
    /// variants are never packed (MLX affine-packs only Linear weights), so this is `false` for them.
    /// sc-11103: `proj_in`/`proj_out` are `LoraLinear` now, so the packed check is `is_packed` (the
    /// packed base) rather than the old `QLinear::is_quantized`.
    #[cfg(test)]
    pub(crate) fn linear_projs_packed(&self) -> bool {
        matches!(&self.proj_in, Proj::Linear(q) if q.is_packed())
            && matches!(&self.proj_out, Proj::Linear(q) if q.is_packed())
    }

    /// Test-only: whether every transformer block's self- and cross-attention projections loaded packed.
    #[cfg(test)]
    pub(crate) fn all_block_attn_packed(&self) -> bool {
        self.transformer_blocks
            .iter()
            .all(|b| b.attn1.all_projections_packed() && b.attn2.all_projections_packed())
    }
}

/// Configuration for an attention block.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub struct AttentionBlockConfig {
    pub num_head_channels: Option<usize>,
    pub num_groups: usize,
    pub rescale_output_factor: f64,
    pub eps: f64,
}

#[cfg(test)]
impl Default for AttentionBlockConfig {
    fn default() -> Self {
        Self {
            num_head_channels: None,
            num_groups: 32,
            rescale_output_factor: 1.,
            eps: 1e-5,
        }
    }
}

#[cfg(test)]
#[derive(Debug)]
pub struct AttentionBlock {
    group_norm: nn::GroupNorm,
    query: nn::Linear,
    key: nn::Linear,
    value: nn::Linear,
    proj_attn: nn::Linear,
    channels: usize,
    num_heads: usize,
    span: tracing::Span,
    config: AttentionBlockConfig,
}

// In the .safetensor weights of official Stable Diffusion 3 Medium Huggingface repo
// https://huggingface.co/stabilityai/stable-diffusion-3-medium
// Linear layer may use a different dimension for the weight in the linear, which is
// incompatible with the current implementation of the nn::linear constructor.
// This is a workaround to handle the different dimensions.
#[cfg(test)]
fn get_qkv_linear(channels: usize, vs: nn::VarBuilder) -> Result<nn::Linear> {
    match vs.get((channels, channels), "weight") {
        Ok(_) => nn::linear(channels, channels, vs),
        Err(_) => {
            let weight = vs
                .get((channels, channels, 1, 1), "weight")?
                .reshape((channels, channels))?;
            let bias = vs.get((channels,), "bias")?;
            Ok(nn::Linear::new(weight, Some(bias)))
        }
    }
}

#[cfg(test)]
impl AttentionBlock {
    pub fn new(vs: nn::VarBuilder, channels: usize, config: AttentionBlockConfig) -> Result<Self> {
        let num_head_channels = config.num_head_channels.unwrap_or(channels);
        let num_heads = channels / num_head_channels;
        let group_norm =
            nn::group_norm(config.num_groups, channels, config.eps, vs.pp("group_norm"))?;
        let (q_path, k_path, v_path, out_path) = if vs.contains_tensor("to_q.weight") {
            ("to_q", "to_k", "to_v", "to_out.0")
        } else {
            ("query", "key", "value", "proj_attn")
        };
        let query = get_qkv_linear(channels, vs.pp(q_path))?;
        let key = get_qkv_linear(channels, vs.pp(k_path))?;
        let value = get_qkv_linear(channels, vs.pp(v_path))?;
        let proj_attn = get_qkv_linear(channels, vs.pp(out_path))?;
        let span = tracing::span!(tracing::Level::TRACE, "attn-block");
        Ok(Self {
            group_norm,
            query,
            key,
            value,
            proj_attn,
            channels,
            num_heads,
            span,
            config,
        })
    }

    fn transpose_for_scores(&self, xs: Tensor) -> Result<Tensor> {
        let (batch, t, h_times_d) = xs.dims3()?;
        xs.reshape((batch, t, self.num_heads, h_times_d / self.num_heads))?
            .transpose(1, 2)
    }
}

#[cfg(test)]
impl Module for AttentionBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let in_dtype = xs.dtype();
        let residual = xs;
        let (batch, channel, height, width) = xs.dims4()?;
        let xs = __model_proof_output!(self.group_norm.forward(xs))?
            .reshape((batch, channel, height * width))?
            .transpose(1, 2)?;

        let query_proj = __model_proof_output!(self.query.forward(&xs))?;
        let key_proj = __model_proof_output!(self.key.forward(&xs))?;
        let value_proj = __model_proof_output!(self.value.forward(&xs))?;

        let query_states = self
            .transpose_for_scores(query_proj)?
            .to_dtype(DType::F32)?;
        let key_states = self.transpose_for_scores(key_proj)?.to_dtype(DType::F32)?;
        let value_states = self
            .transpose_for_scores(value_proj)?
            .to_dtype(DType::F32)?;

        // Diffusers applies the head-dimension scale to both q and k (hence -0.25 rather than
        // -0.5). Keep that operation order, then let the shared seam split only independent query
        // rows. The SDXL VAE encoder and decoder both construct this block at their 256x256
        // bottleneck for an accepted 2048-square request: an unguarded one-head score tensor would
        // be 65536^2 elements, over candle CUDA's i32 indexing envelope.
        // https://github.com/huggingface/diffusers/blob/d3d22ce5a894becb951eec03e663951b28d45135/src/diffusers/models/attention.py#L87
        let scale = f64::powf(self.channels as f64 / self.num_heads as f64, -0.25);
        let query_states = (query_states * scale)?;
        let key_states = (key_states * scale)?;
        // `sdpa_budgeted_bhsd` is a single pass for normal shapes, preserving the previous
        // arithmetic. At the advertised 2048-square VAE geometry it bounds each scores/probs
        // allocation below the shared i32-safe budget without changing the all-key softmax for any
        // query row.
        let xs = candle_gen::sdpa_budgeted_bhsd(
            &query_states,
            &key_states,
            &value_states,
            1.,
            None,
            |scores| nn::ops::softmax(scores, D::Minus1),
            crate::request_attention_budget(),
        )?;

        let xs = xs.to_dtype(in_dtype)?;
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let xs = xs.flatten_from(D::Minus2)?;
        let xs = __model_proof_output!(self.proj_attn.forward(&xs))?
            .t()?
            .reshape((batch, channel, height, width))?;
        (xs + residual)? / self.config.rescale_output_factor
    }
}

#[cfg(test)]
mod vae_attention_budget_tests {
    use super::*;
    use candle_core::Device;
    use candle_gen::attention::{attention_budget_from_usize, chunk_probe, ATTN_SCORES_BUDGET};
    use candle_gen::gen_core::{GenerationMemory, GenerationRequest};
    use candle_gen::testkit::tensor_max_abs_diff;
    use candle_nn::{VarBuilder, VarMap};

    /// The prior, unguarded VAE attention arithmetic. This is deliberately kept only in the test
    /// oracle: production must route both VAE mid-block sites through `sdpa_budgeted_bhsd`.
    fn pre_budget_attention_forward(attn: &AttentionBlock, xs: &Tensor) -> Result<Tensor> {
        let in_dtype = xs.dtype();
        let residual = xs;
        let (batch, channel, height, width) = xs.dims4()?;
        let xs = __model_proof_output!(attn.group_norm.forward(xs))?
            .reshape((batch, channel, height * width))?
            .transpose(1, 2)?;

        let query_states = attn
            .transpose_for_scores(__model_proof_output!(attn.query.forward(&xs))?)?
            .to_dtype(DType::F32)?;
        let key_states = attn
            .transpose_for_scores(__model_proof_output!(attn.key.forward(&xs))?)?
            .to_dtype(DType::F32)?;
        let value_states = attn
            .transpose_for_scores(__model_proof_output!(attn.value.forward(&xs))?)?
            .to_dtype(DType::F32)?;
        let scale = f64::powf(attn.channels as f64 / attn.num_heads as f64, -0.25);
        let scores = (query_states * scale)?.matmul(&(key_states.t()? * scale)?)?;
        let xs = nn::ops::softmax(&scores, D::Minus1)?.matmul(&value_states)?;
        let xs = xs.to_dtype(in_dtype)?.transpose(1, 2)?.contiguous()?;
        let xs = xs.flatten_from(D::Minus2)?;
        let xs = __model_proof_output!(attn.proj_attn.forward(&xs))?
            .t()?
            .reshape((batch, channel, height, width))?;
        (xs + residual)? / attn.config.rescale_output_factor
    }

    fn vae_attention(device: &Device) -> AttentionBlock {
        AttentionBlock::new(
            VarBuilder::from_varmap(&VarMap::new(), DType::F32, device),
            4,
            AttentionBlockConfig {
                num_head_channels: None,
                num_groups: 1,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn vae_mid_attention_bounds_accepted_2048_square_and_i32_boundary() {
        let request = GenerationRequest {
            prompt: "budget boundary".into(),
            width: 2048,
            height: 2048,
            ..Default::default()
        };
        crate::descriptor()
            .capabilities
            .validate_request(crate::MODEL_ID, &request)
            .expect("2048-square is advertised and must remain accepted");

        // SDXL VAE's /8 bottleneck is the token grid attended by both its encode and decode mid
        // blocks. This is pure planner arithmetic: no 2048-square tensor is allocated in the test.
        let tokens = (2048usize / crate::SIZE_MULTIPLE as usize).pow(2);
        assert_eq!(tokens, 65_536);
        let block = attention_budget_from_usize(ATTN_SCORES_BUDGET)
            .query_block_rows(tokens as u64, tokens as u64);
        assert!(
            block < tokens as u64,
            "2048-square VAE attention must be chunked"
        );
        assert!(
            block * tokens as u64 <= ATTN_SCORES_BUDGET as u64,
            "every planned VAE score chunk must fit the configured allocation budget"
        );
        assert!(
            block * tokens as u64 <= i32::MAX as u64,
            "every planned VAE score chunk must fit candle's i32 index envelope"
        );

        // Mutation around the old unguarded one-head VAE overflow threshold. A single 46_340²
        // score tensor fits i32; 46_341² does not. Both now take the bounded arm, proving the
        // planner discriminates the formerly unsafe geometry without constructing either tensor.
        for sequence in [46_340_u64, 46_341] {
            let chunk = attention_budget_from_usize(ATTN_SCORES_BUDGET)
                .query_block_rows(sequence, sequence);
            assert!(
                chunk < sequence,
                "{sequence}-token VAE attention must be chunked"
            );
            assert!(chunk * sequence <= i32::MAX as u64);
        }
        assert!(46_340_u64.pow(2) <= i32::MAX as u64);
        assert!(46_341_u64.pow(2) > i32::MAX as u64);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vae_mid_attention_chunks_and_matches_the_small_shape_pre_budget_oracle() {
        let device = Device::Cpu;
        let attention = vae_attention(&device);
        let values = (0..32)
            .map(|i| (i as f32 * 0.17).sin() - 0.2)
            .collect::<Vec<_>>();
        let xs = Tensor::from_vec(values, (1, 4, 2, 4), &device).unwrap(); // 8 VAE spatial tokens

        let oracle = pre_budget_attention_forward(&attention, &xs).unwrap();
        chunk_probe::reset();
        let chunked = crate::with_attention_memory(
            Some(GenerationMemory {
                chunk_attention: true,
                // `B * heads * Sk = 1 * 1 * 8`, so 24 elements gives 3 query rows per
                // chunk and therefore the mutation-sensitive [3, 3, 2] execution.
                attention_chunk_size: Some(24),
                ..Default::default()
            }),
            || attention.forward(&xs),
        )
        .unwrap();
        assert_eq!(
            chunk_probe::last_chunk_count(),
            3,
            "the VAE seam must actually chunk"
        );
        assert!(
            tensor_max_abs_diff(&chunked, &oracle) < 1e-5,
            "small VAE attention must remain numerically pinned to the pre-budget implementation"
        );

        // The nearby budget mutation disables chunking for the same shape. This prevents a false
        // green where the planner or request-scoped budget is ignored by the VAE call site.
        chunk_probe::reset();
        crate::with_attention_memory(
            Some(GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(64),
                ..Default::default()
            }),
            || attention.forward(&xs),
        )
        .unwrap();
        assert_eq!(
            chunk_probe::last_chunk_count(),
            1,
            "the nearby in-budget mutation is single-pass"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::attention::vae_attention_budget_tests::vae_mid_attention_chunks_and_matches_the_small_shape_pre_budget_oracle");
    }
}

#[cfg(test)]
mod ip_tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::{VarBuilder, VarMap};

    /// sc-5491: the decoupled IP-Adapter branch is a no-op until installed AND tokens are set; at
    /// `ip_scale = 0` it is byte-identical to the plain cross-attention (so the stock/training path is
    /// untouched); a positive scale changes the output; clearing the tokens reverts it. This pins the
    /// `o += ip_scale·sdpa(q, k_ip, v_ip)` injection that the whole InstantID identity path rides on.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cross_attention_ip_branch_is_gated_and_scaled() {
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev);
        let (query_dim, ctx_dim, heads, dim_head) = (16usize, 24usize, 4usize, 4usize);
        let inner = heads * dim_head; // 16
        let mut xa = CrossAttention::new(
            vb,
            query_dim,
            Some(ctx_dim),
            heads,
            dim_head,
            false,
            candle_gen::quant::MLX_GROUP_SIZE,
        )
        .unwrap();

        let xs = Tensor::randn(0f32, 1f32, (2, 5, query_dim), &dev).unwrap(); // [B, Nq, query_dim]
        let ctx = Tensor::randn(0f32, 1f32, (2, 7, ctx_dim), &dev).unwrap(); // [B, S, cross_attention_dim]
        let base = xa.forward(&xs, Some(&ctx)).unwrap();
        let maxdiff = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        // Install the decoupled K/V (`[inner, cross_attention_dim]`) and set tokens at scale 0.
        let k_ip = Tensor::randn(0f32, 1f32, (inner, ctx_dim), &dev).unwrap();
        let v_ip = Tensor::randn(0f32, 1f32, (inner, ctx_dim), &dev).unwrap();
        xa.install_ip(k_ip, v_ip);
        let ip_tokens = Tensor::randn(0f32, 1f32, (2, 3, ctx_dim), &dev).unwrap(); // [B, N_ip, cross_attention_dim]
        xa.set_ip(Some(&ip_tokens), 0.0).unwrap();
        assert!(
            maxdiff(&xa.forward(&xs, Some(&ctx)).unwrap(), &base) < 1e-6,
            "ip_scale=0 must equal the no-IP output"
        );

        // A positive scale shifts the output.
        xa.set_ip(Some(&ip_tokens), 0.8).unwrap();
        assert!(
            maxdiff(&xa.forward(&xs, Some(&ctx)).unwrap(), &base) > 1e-4,
            "ip_scale>0 must change the output"
        );

        // Clearing the tokens reverts to the plain cross-attention.
        xa.set_ip(None, 0.0).unwrap();
        assert!(
            maxdiff(&xa.forward(&xs, Some(&ctx)).unwrap(), &base) < 1e-6,
            "clearing the IP tokens reverts to base"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::attention::ip_tests::cross_attention_ip_branch_is_gated_and_scaled");
    }

    /// sc-9424 (F-054 sibling): the IP K/V precomputed once in `set_ip` and reused across steps must be
    /// **bit-identical** to projecting `to_k_ip(ip_tokens)` / `to_v_ip(ip_tokens)` every step. We call
    /// `forward` repeatedly with DISTINCT queries (as the denoise loop does — the query changes, the
    /// image tokens do not) and compare, at each step, the cached output against a from-scratch reference
    /// that reprojects the tokens with the same weights. Also asserts `set_ip` populates the cache and
    /// `set_ip(None)` clears it, so the cache is scoped to a single render.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn ip_kv_cache_is_bit_identical_across_steps() {
        let dev = Device::Cpu;
        let vb = VarBuilder::from_varmap(&VarMap::new(), DType::F32, &dev);
        let (query_dim, ctx_dim, heads, dim_head) = (16usize, 24usize, 4usize, 4usize);
        let inner = heads * dim_head; // 16
        let mut xa = CrossAttention::new(
            vb,
            query_dim,
            Some(ctx_dim),
            heads,
            dim_head,
            false,
            candle_gen::quant::MLX_GROUP_SIZE,
        )
        .unwrap();

        let ctx = Tensor::randn(0f32, 1f32, (2, 7, ctx_dim), &dev).unwrap();
        let k_ip = Tensor::randn(0f32, 1f32, (inner, ctx_dim), &dev).unwrap();
        let v_ip = Tensor::randn(0f32, 1f32, (inner, ctx_dim), &dev).unwrap();
        xa.install_ip(k_ip.clone(), v_ip.clone());
        let ip_tokens = Tensor::randn(0f32, 1f32, (2, 3, ctx_dim), &dev).unwrap();

        // Cache is empty before `set_ip`, populated after, cleared on `set_ip(None)`.
        assert!(xa.ip_kv.is_none(), "no cache before set_ip");
        xa.set_ip(Some(&ip_tokens), 0.7).unwrap();
        assert!(xa.ip_kv.is_some(), "set_ip must populate the K/V cache");

        // The cached head-shaped K/V must equal a fresh reshape of the raw projections.
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want_k = xa
            .reshape_heads_to_batch_dim(&nn::Linear::new(k_ip, None).forward(&ip_tokens).unwrap())
            .unwrap();
        let want_v = xa
            .reshape_heads_to_batch_dim(&nn::Linear::new(v_ip, None).forward(&ip_tokens).unwrap())
            .unwrap();
        let (cached_k, cached_v) = xa.ip_kv.as_ref().unwrap();
        assert_eq!(
            flat(cached_k),
            flat(&want_k),
            "cached K must match recompute"
        );
        assert_eq!(
            flat(cached_v),
            flat(&want_v),
            "cached V must match recompute"
        );

        // Across multiple steps (distinct queries), the cached branch equals a per-step recompute.
        for _step in 0..3 {
            let xs = Tensor::randn(0f32, 1f32, (2, 5, query_dim), &dev).unwrap();
            let got = xa.forward(&xs, Some(&ctx)).unwrap();
            // Reference: manually run the decoupled branch reprojecting the tokens THIS step.
            let query = xa
                .reshape_heads_to_batch_dim(&xa.to_q.forward(&xs).unwrap())
                .unwrap();
            let context = ctx.contiguous().unwrap();
            let key = xa
                .reshape_heads_to_batch_dim(&xa.to_k.forward(&context).unwrap())
                .unwrap();
            let value = xa
                .reshape_heads_to_batch_dim(&xa.to_v.forward(&context).unwrap())
                .unwrap();
            let base = xa.attention(&query, &key, &value).unwrap();
            let key_ip = xa
                .reshape_heads_to_batch_dim(
                    &__model_proof_output!(xa.to_k_ip.as_ref().unwrap().forward(&ip_tokens))
                        .unwrap(),
                )
                .unwrap();
            let value_ip = xa
                .reshape_heads_to_batch_dim(
                    &__model_proof_output!(xa.to_v_ip.as_ref().unwrap().forward(&ip_tokens))
                        .unwrap(),
                )
                .unwrap();
            let ip_out = xa.attention(&query, &key_ip, &value_ip).unwrap();
            let want = xa
                .to_out
                .forward(&(base + (ip_out * xa.ip_scale).unwrap()).unwrap())
                .unwrap();
            assert_eq!(
                flat(&got),
                flat(&want),
                "cached IP-K/V forward must be bit-identical to a per-step recompute"
            );
        }

        xa.set_ip(None, 0.0).unwrap();
        assert!(xa.ip_kv.is_none(), "set_ip(None) must clear the cache");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::attention::ip_tests::ip_kv_cache_is_bit_identical_across_steps");
    }
}

#[cfg(test)]
mod packed_tests {
    //! sc-9416: the vendored SDXL UNet's Linear surface packed-detects through `candle_gen::quant`.
    //! These build a synthetic **packed** `SpatialTransformer` checkpoint (the MLX-tier key layout:
    //! attn `to_q/k/v/out.0`, GEGLU `ff.net.0.proj`, `ff.net.2`, linear `proj_in/proj_out` — each a
    //! `{weight u32, scales, biases}` triple) and assert every Linear loaded packed while the
    //! GroupNorm/LayerNorm stay dense, then forward to a coherent shape. A dense checkpoint (no
    //! `.scales`) is covered by the vendored-vs-stock parity test.
    use super::{SpatialTransformer, SpatialTransformerConfig};
    use candle_core::safetensors::MmapedSafetensors;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarBuilder;
    use std::collections::HashMap;

    const GS: usize = 64;

    /// Pack an `[out, in]` weight as an MLX Q4 triple (LSB-first nibbles, per-group affine scales/biases).
    fn pack(map: &mut HashMap<String, Tensor>, base: &str, out_f: usize, in_f: usize, bias: bool) {
        let dev = Device::Cpu;
        let codes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 5 + 3) % 16) as u8)
            .collect();
        let words: Vec<u32> = codes
            .chunks_exact(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &q)| acc | ((q as u32 & 0xF) << (4 * i)))
            })
            .collect();
        let groups = out_f * in_f / GS;
        let scales: Vec<f32> = (0..groups).map(|g| 0.03125 * (g as f32 + 1.0)).collect();
        let biases: Vec<f32> = (0..groups).map(|g| -0.25 - 0.1 * g as f32).collect();
        let gpr = in_f / GS;
        map.insert(
            format!("{base}.weight"),
            Tensor::from_vec(words, (out_f, in_f / 8), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.scales"),
            Tensor::from_vec(scales, (out_f, gpr), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.biases"),
            Tensor::from_vec(biases, (out_f, gpr), &dev).unwrap(),
        );
        if bias {
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((out_f,), DType::F32, &dev).unwrap(),
            );
        }
    }

    fn dense(map: &mut HashMap<String, Tensor>, key: &str, shape: &[usize]) {
        map.insert(
            key.to_string(),
            Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap(),
        );
    }

    /// Build a fully-packed `SpatialTransformer` (linear projection, depth 1) and assert every Linear
    /// loaded packed (attn, FF, proj_in/out) while the norms are dense, then forward `[B,C,H,W]`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn spatial_transformer_packed_detect_and_forward() {
        let dev = Device::Cpu;
        // in_channels == inner_dim so `use_linear_projection` shapes line up; group 64 divides 128.
        let (channels, n_heads, d_head) = (128usize, 4usize, 32usize); // inner = 128
        let ctx = 64usize;
        let mut map: HashMap<String, Tensor> = HashMap::new();

        // Linear proj_in / proj_out (use_linear_projection = true, as SDXL).
        pack(&mut map, "proj_in", channels, channels, true);
        pack(&mut map, "proj_out", channels, channels, true);
        // GroupNorm (dense — MLX packs no norms).
        dense(&mut map, "norm.weight", &[channels]);
        dense(&mut map, "norm.bias", &[channels]);

        let tb = "transformer_blocks.0";
        // attn1 (self): to_q/k/v [inner,inner], to_out.0 [inner,inner] (+bias).
        for p in ["attn1.to_q", "attn1.to_k", "attn1.to_v"] {
            pack(&mut map, &format!("{tb}.{p}"), channels, channels, false);
        }
        pack(
            &mut map,
            &format!("{tb}.attn1.to_out.0"),
            channels,
            channels,
            true,
        );
        // attn2 (cross): to_q [inner,inner]; to_k/to_v [inner, ctx]; to_out.0 [inner,inner].
        pack(
            &mut map,
            &format!("{tb}.attn2.to_q"),
            channels,
            channels,
            false,
        );
        pack(&mut map, &format!("{tb}.attn2.to_k"), channels, ctx, false);
        pack(&mut map, &format!("{tb}.attn2.to_v"), channels, ctx, false);
        pack(
            &mut map,
            &format!("{tb}.attn2.to_out.0"),
            channels,
            channels,
            true,
        );
        // FF: net.0.proj GEGLU [2*inner*4, inner]; net.2 [inner, inner*4].
        pack(
            &mut map,
            &format!("{tb}.ff.net.0.proj"),
            channels * 4 * 2,
            channels,
            true,
        );
        pack(
            &mut map,
            &format!("{tb}.ff.net.2"),
            channels,
            channels * 4,
            true,
        );
        // LayerNorms (dense).
        for n in ["norm1", "norm2", "norm3"] {
            dense(&mut map, &format!("{tb}.{n}.weight"), &[channels]);
            dense(&mut map, &format!("{tb}.{n}.bias"), &[channels]);
        }

        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().join("sc9416_sdxl_st_packed.safetensors");
        candle_core::safetensors::save(&map, &tmp).unwrap();
        // SAFETY: we just wrote this file and nothing else touches it during the test.
        let st = unsafe { MmapedSafetensors::new(&tmp).unwrap() };
        let vb = VarBuilder::from_backend(Box::new(st), DType::F32, dev.clone());

        let cfg = SpatialTransformerConfig {
            depth: 1,
            num_groups: 32,
            context_dim: Some(ctx),
            use_linear_projection: true,
        };
        let xf = SpatialTransformer::new_gs(vb, channels, n_heads, d_head, false, cfg, GS).unwrap();

        // Packed-detect fired on the whole Linear surface.
        assert!(
            xf.linear_projs_packed(),
            "proj_in/proj_out must load packed on a packed tier"
        );
        assert!(
            xf.all_block_attn_packed(),
            "every attn projection (to_q/k/v/out.0) must load packed"
        );

        // Forward `[B, C, H, W]` with cross context — a coherent, finite output the same shape as input.
        let x = Tensor::randn(0f32, 1f32, (1, channels, 8, 8), &dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 5, ctx), &dev).unwrap();
        let y = xf.forward(&x, Some(&context)).unwrap();
        assert_eq!(y.dims(), &[1, channels, 8, 8]);
        let finite = y
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite());
        assert!(
            finite,
            "packed SpatialTransformer forward produced non-finite values"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED unet::attention::packed_tests::spatial_transformer_packed_detect_and_forward");
    }
}

/// The native-dtype fused route of the UNet attention (PR #1530 review): pure routing, no attention
/// compute, so it runs in normal CI.
#[cfg(test)]
mod fused_route_tests {
    use super::takes_native_fused_path;
    use candle_core::DType;
    use candle_gen::fused_attention::{
        int8_eligibility, int8_operand_adapt, int8_route, sol_eligibility, sol_operand_adapt,
        FlashGate, FlashOperand, FlashRefusal, Int8Device, SolConfig, SolRouteRefusal,
    };
    use candle_gen::AttentionKernel;

    /// The gate a CUDA inference call passes (flash enabled, untracked, no training scope).
    const OPEN: FlashGate = FlashGate {
        materialized: false,
        enabled: true,
        grad_tracked: false,
    };

    /// An SDXL 1024² f16 UNet call on sm_120 with INT8 opted in: the self-attention (4096 tokens)
    /// and the text cross-attention (77 tokens) of a 64-wide, 10-head block are both INT8-eligible,
    /// and that route keeps the native-dtype shared-helper path instead of the f32-upcast fallback
    /// (before the fix the call lost flash and ran the materialized path). Sol-Attn takes the
    /// self-attention with its 64-wide heads zero-padded to 128, and Kolors' f32 packed UNet takes
    /// INT8 at bf16.
    #[test]
    fn an_int8_route_keeps_the_native_dtype_shared_helper_path() {
        static Q: [usize; 4] = [2, 10, 4096, 64];
        static Q_ST: [usize; 4] = [10 * 4096 * 64, 4096 * 64, 64, 1];
        static TEXT: [usize; 4] = [2, 10, 77, 64];
        static TEXT_ST: [usize; 4] = [10 * 77 * 64, 77 * 64, 64, 1];
        let op = |dtype, dims: &'static [usize; 4], strides: &'static [usize]| FlashOperand {
            dtype,
            dims,
            strides,
        };
        let sm120 = Int8Device::Cuda(Some(120));
        for dtype in [DType::F16, DType::BF16] {
            let (q, text) = (op(dtype, &Q, &Q_ST), op(dtype, &TEXT, &TEXT_ST));
            for (k, v) in [(q, q), (text, text)] {
                let routed = int8_route(true, OPEN, || {
                    int8_eligibility(true, sm120, true, q, k, v, false)
                });
                assert_eq!(routed, Some(Ok(())), "{dtype:?} {:?}", k.dims);
            }
            // Sol-Attn: the self-attention, its 64-wide heads zero-padded to 128; never the
            // 77-token cross-attention.
            let sol = SolConfig::top_k(0.25);
            assert_eq!(
                sol_eligibility(true, sm120, true, q, q, q, false, &sol),
                Ok(())
            );
            assert_eq!(
                sol_eligibility(true, sm120, true, q, text, text, false, &sol),
                Err(SolRouteRefusal::CrossAttention)
            );
            assert_eq!(sol_operand_adapt(dtype, 64).pad_head_dim, Some(128));
            assert!(int8_operand_adapt(dtype, 64).is_identity());
        }
        // Kolors' packed UNet runs this attention at f32: INT8 takes it at bf16.
        let f32_q = op(DType::F32, &Q, &Q_ST);
        assert_eq!(
            int8_eligibility(true, sm120, true, f32_q, f32_q, f32_q, false),
            Ok(())
        );
        assert!(int8_operand_adapt(DType::F32, 64).cast_f32);
        assert!(takes_native_fused_path(AttentionKernel::Int8));
        assert!(takes_native_fused_path(AttentionKernel::Sol));
        assert!(takes_native_fused_path(AttentionKernel::Flash));
        assert!(!takes_native_fused_path(AttentionKernel::Budgeted(
            FlashRefusal::Disabled
        )));
    }
}

#[cfg(test)]
#[path = "nag_tests.rs"]
mod nag_tests;
