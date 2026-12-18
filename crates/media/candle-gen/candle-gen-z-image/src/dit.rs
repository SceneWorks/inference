//! Z-Image DiT shared by native render, control, and training.
//!
//! Checkpoint names and block topology are the same for all routes. Ordinary packed
//! and additive inference use the shared Candle projection, including prepared sidecars
//! for streamed blocks. Dense edit, the VACE side blocks, and the trainer keep the
//! differentiable normalization and attention path. Their trainable projection leaves
//! preserve LoRA/LoKr, frozen training adapters, and the trainer's packed QKV preparation.

use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor, TensorId, D};
use candle_gen::attention::{attend_nag, AttnInputs, AttnMask, AttnPolicy};
use candle_gen::block_stack::{
    AttnPerturbationSerde, BlockGroupKind, BlockGroupLayout, BlockHookContext,
    BlockPerturbationAction, BlockPostResult, BlockStackConfig, BlockStackDiagnostics,
    BlockStackHooks, BlockStackLayout, CandleBlockStack, CandlePostBlockHook, CompositeBlockHooks,
    NoopBlockHooks,
};
use candle_gen::candle_layers::attention::AttentionOp;
use candle_gen::gen_core;
#[cfg(test)]
use candle_gen::gen_core::attention_budget::AttentionBudget;
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan, NagTextShift};
use candle_gen::modulate::{adaln_chain_scale_only, adaln_scale_only, AdaLn, AdaLnChain};
use candle_gen::op_mode::{with_op_mode, OpMode};
use candle_gen::quant::{AdaptLinear, PackedWeightSidecars};
use candle_gen::train::gradient_checkpoint::Segment;
use candle_gen::train::lora::{
    lora_linear, lora_linear_detect, lora_linear_no_bias, lora_linear_no_bias_detect, LoraHost,
    LoraLinear,
};
use candle_gen::train::projection::FrozenProjectionPack;
use candle_nn::{RmsNorm, VarBuilder};
use candle_transformers::models::z_image::preprocess::{prepare_inputs, PreparedInputs};
use candle_transformers::models::z_image::transformer::{
    create_coordinate_grid, patchify, unpatchify, Config, RopeEmbedder, ADALN_EMBED_DIM,
    FREQUENCY_EMBEDDING_SIZE, MAX_PERIOD,
};

/// Z-Image's DiT RoPE (candle-transformers' `z_image::apply_rotary_emb`): complex-interleaved pairs on
/// `[B, S, H, D]`, half tables `[S, D/2]` already in the compute dtype, rotated in that dtype.
pub(crate) const Z_IMAGE_ROPE: candle_gen::rope::RopeSpec =
    candle_gen::rope::RopeSpec::interleaved(candle_gen::rope::RopeLayout::Bshd)
        .with_math(candle_gen::rope::RopeMath::Native);

/// Apply Z-Image's RoPE to a `[B, S, H, D]` q or k: the shared [`candle_gen::rope::apply_rope`] with
/// [`Z_IMAGE_ROPE`] (SW-6129) — the fused strided kernel on CUDA, elsewhere the shared reference
/// chain, op for op candle-transformers' `apply_rotary_emb` (`z_image_rope_route_tests`).
fn apply_rotary_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    candle_gen::rope::apply_rope(x, cos, sin, &Z_IMAGE_ROPE)
}

/// Load one projection in a streamed block. Packed triples must resolve through the prepared
/// device-format cache; dense tensors keep the exact historical `VarBuilder` path.
fn streamed_linear_detect(
    in_dim: usize,
    out_dim: usize,
    vb: &VarBuilder,
    base: &str,
    bias: bool,
    sidecars: &PackedWeightSidecars,
    sidecar_prefix: &str,
) -> Result<AdaptLinear> {
    let scales_key = format!("{base}.scales");
    if !vb.contains_tensor(&scales_key) {
        return AdaptLinear::linear_detect(in_dim, out_dim, vb, base, bias);
    }

    let sidecar_base = format!("{sidecar_prefix}.{base}");
    if !sidecars.contains(&sidecar_base) {
        candle_gen::candle_core::bail!(
            "z-image streamed packed projection `{sidecar_base}` has no prepared device-format \
             sidecar"
        );
    }
    let dense_bias = if bias {
        Some(vb.get(out_dim, &format!("{base}.bias"))?)
    } else {
        None
    };
    let qtensor = sidecars.load(&sidecar_base, vb.device())?;
    let packed = candle_gen::quant::QLinear::from_qtensor_dequant(Arc::new(qtensor), dense_bias);
    Ok(AdaptLinear::from_packed(packed, in_dim, out_dim))
}

fn plan_from_budget(budget: usize) -> AttentionPlan<'static> {
    AttentionPlan::budgeted(candle_gen::attention::attention_budget_from_usize(budget))
}

fn into_candle_core(result: candle_gen::Result<Tensor>) -> Result<Tensor> {
    result.map_err(|error| match error {
        candle_gen::CandleError::Candle(error) => error,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    })
}

fn rms_diff(norm: &RmsNorm, x: &Tensor) -> Result<Tensor> {
    candle_gen::train::profile::cohort_reuse("z-image:shared-differentiable-RMS");
    candle_gen::train::norm::rms_norm_cast_before_weight(x, norm.weight(), norm.eps())
}

fn default_attention_plan() -> AttentionPlan<'static> {
    plan_from_budget(candle_gen::ATTN_SCORES_BUDGET)
}

/// Z-Image's per-mode helpers unified onto the shared Layer Kit II [`OpMode`] (`SW-6988`):
/// `OpMode::Composable` selects the differentiable training path and `OpMode::Fused` selects the
/// inference path.
trait OpModeExt {
    fn rms(self, norm: &RmsNorm, input: &Tensor) -> Result<Tensor>;
    fn rms_scale(self, norm: &RmsNorm, input: &Tensor, scale: &Tensor) -> Result<Tensor>;
    fn attention_plan(self, requested: AttentionPlan<'_>) -> AttentionPlan<'_>;
}

impl OpModeExt for OpMode {
    fn rms(self, norm: &RmsNorm, input: &Tensor) -> Result<Tensor> {
        match self {
            OpMode::Composable => rms_diff(norm, input),
            OpMode::Fused => __model_proof_output!(norm.forward(input)),
        }
    }

    /// `rms(norm, input) · (1 + scale)` (`scale` the raw modulation chunk). Inference on a
    /// contiguous `input` (where `RmsNorm::forward` is candle's `ops::rms_norm`) is the shared
    /// fused scale-only AdaLN (SW-6129, [`AdaLn::rms`] with the norm weight), bit-identical to that
    /// norm then `broadcast_mul(scale + 1)`; training (`rms_diff`) and a non-contiguous input keep
    /// the chain.
    fn rms_scale(self, norm: &RmsNorm, input: &Tensor, scale: &Tensor) -> Result<Tensor> {
        match self {
            OpMode::Fused if input.is_contiguous() => {
                let spec = AdaLn::rms(norm.eps()).with_weight(norm.weight());
                __model_proof_output!(adaln_scale_only(input, &spec, scale))
            }
            _ => self.rms(norm, input)?.broadcast_mul(&(scale + 1.0)?),
        }
    }

    fn attention_plan(self, requested: AttentionPlan<'_>) -> AttentionPlan<'_> {
        match self {
            OpMode::Composable => default_attention_plan(),
            OpMode::Fused => requested,
        }
    }
}

#[derive(Debug, Clone)]
enum Projection {
    Trainable(LoraLinear),
    Inference(AdaptLinear),
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn combined_fp8_attention_projection(
    vb: &VarBuilder,
    name: &str,
) -> Result<AdaptLinear> {
    let cfg = Config::z_image_turbo();
    let projection = Projection::load(
        cfg.dim,
        cfg.n_heads * cfg.head_dim(),
        vb,
        name,
        false,
        OpMode::Fused,
        true,
        None,
    )?;
    let Projection::Inference(linear) = projection else {
        unreachable!("imported attention uses the inference projection");
    };
    Ok(linear)
}

impl Projection {
    #[allow(clippy::too_many_arguments)]
    fn load(
        in_dim: usize,
        out_dim: usize,
        vb: &VarBuilder,
        key: &str,
        bias: bool,
        execution: OpMode,
        detect_packed: bool,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        match execution {
            OpMode::Composable => {
                let linear = if detect_packed {
                    if bias {
                        lora_linear_detect(
                            in_dim,
                            out_dim,
                            vb,
                            key,
                            candle_gen::quant::MLX_GROUP_SIZE,
                        )?
                    } else {
                        lora_linear_no_bias_detect(
                            in_dim,
                            out_dim,
                            vb,
                            key,
                            candle_gen::quant::MLX_GROUP_SIZE,
                        )?
                    }
                } else {
                    let weights = vb.pp(key);
                    if bias {
                        lora_linear(in_dim, out_dim, weights)?
                    } else {
                        lora_linear_no_bias(in_dim, out_dim, weights)?
                    }
                };
                Ok(Self::Trainable(linear))
            }
            OpMode::Fused => {
                let linear = match sidecars {
                    Some((sidecars, prefix)) => {
                        streamed_linear_detect(in_dim, out_dim, vb, key, bias, sidecars, prefix)?
                    }
                    None => AdaptLinear::linear_detect(in_dim, out_dim, vb, key, bias)?,
                };
                Ok(Self::Inference(linear))
            }
        }
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            Self::Trainable(linear) => linear.forward(input),
            Self::Inference(linear) => linear.forward(input),
        }
    }

    fn trainable(&self) -> &LoraLinear {
        match self {
            Self::Trainable(linear) => linear,
            Self::Inference(_) => unreachable!("training projection required"),
        }
    }

    fn trainable_mut(&mut self) -> &mut LoraLinear {
        match self {
            Self::Trainable(linear) => linear,
            Self::Inference(_) => unreachable!("training projection required"),
        }
    }

    fn visit_inference(
        &mut self,
        path: &str,
        visit: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        match self {
            Self::Inference(linear) => visit(path, linear),
            Self::Trainable(_) => Err(candle_gen::CandleError::Msg(
                "z-image: additive inference requires inference projections".into(),
            )),
        }
    }

    fn base_weight_bytes(&self) -> u64 {
        match self {
            Self::Trainable(linear) => linear.base_weight_bytes(),
            Self::Inference(linear) => linear.base_weight_bytes(),
        }
    }

    fn offload_frozen_base_to_host(&mut self) -> Result<()> {
        match self {
            Self::Trainable(linear) => linear.offload_frozen_base_to_host(),
            Self::Inference(linear) => linear.offload_frozen_base_to_host(),
        }
    }

    fn copy_base_to_device(&self, device: &Device) -> Result<Self> {
        match self {
            Self::Trainable(linear) => Ok(Self::Trainable(linear.copy_base_to_device(device)?)),
            Self::Inference(linear) => Ok(Self::Inference(linear.copy_base_to_device(device)?)),
        }
    }
}

/// Embedders and the final layer have no trainable adapter targets. Their differentiable
/// route explicitly loads dense frozen projections rather than probing for packed siblings.
fn frozen_projection(
    in_dim: usize,
    out_dim: usize,
    vb: &VarBuilder,
    key: &str,
    execution: OpMode,
    detect_packed: bool,
) -> Result<AdaptLinear> {
    match execution {
        OpMode::Composable if !detect_packed => AdaptLinear::linear(in_dim, out_dim, vb.pp(key)),
        OpMode::Composable => AdaptLinear::linear_detect(in_dim, out_dim, vb, key, true),
        OpMode::Fused => AdaptLinear::linear_detect(in_dim, out_dim, vb, key, true),
    }
}

struct TimestepEmbedder {
    linear1: AdaptLinear,
    linear2: AdaptLinear,
    frequency_embedding_size: usize,
    /// The MLP input dtype — the model's compute dtype (`vb.dtype()`), matching the stock embedder's
    /// `self.linear1.weight().dtype()` (dense bf16 tier ⇒ bf16). AdaptLinear's dense arm requires the
    /// activation dtype to match the weight; its packed arm dequants the weight to this dtype (parity).
    dtype: DType,
}

impl TimestepEmbedder {
    fn new(
        out_size: usize,
        mid_size: usize,
        vb: VarBuilder,
        execution: OpMode,
        detect_packed: bool,
    ) -> Result<Self> {
        let dtype = vb.dtype();
        let mlp = vb.pp("mlp");
        let linear1 = frozen_projection(
            FREQUENCY_EMBEDDING_SIZE,
            mid_size,
            &mlp,
            "0",
            execution,
            detect_packed,
        )?;
        let linear2 = frozen_projection(mid_size, out_size, &mlp, "2", execution, detect_packed)?;
        Ok(Self {
            linear1,
            linear2,
            frequency_embedding_size: FREQUENCY_EMBEDDING_SIZE,
            dtype,
        })
    }

    fn timestep_embedding(&self, t: &Tensor, device: &Device, dtype: DType) -> Result<Tensor> {
        let half = self.frequency_embedding_size / 2;
        let freqs = Tensor::arange(0u32, half as u32, device)?.to_dtype(DType::F32)?;
        let freqs = (freqs * (-MAX_PERIOD.ln() / half as f64))?.exp()?;
        let args = t
            .unsqueeze(1)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&freqs.unsqueeze(0)?)?;
        let embedding = Tensor::cat(&[args.cos()?, args.sin()?], D::Minus1)?;
        embedding.to_dtype(dtype)
    }

    fn forward(&self, t: &Tensor) -> Result<Tensor> {
        let device = t.device();
        let t_freq = self.timestep_embedding(t, device, self.dtype)?;
        let h = self.linear1.forward(&t_freq)?.silu()?;
        self.linear2.forward(&h)
    }

    /// Visit the two timestep-embedder projections (`{prefix}.mlp.0`, `{prefix}.mlp.2`) — dense in the
    /// MLX tier, but part of the general adaptable surface so a user LoRA that targets them applies
    /// additively on the dense base (equals the fold to f32 tolerance — sc-11105).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.mlp.0"), &mut self.linear1)?;
        f(&format!("{prefix}.mlp.2"), &mut self.linear2)?;
        Ok(())
    }
}

/// The default LoRA target suffixes — the attention projections, matching the SDXL trainer's
/// [`SDXL_ATTN_TARGETS`](candle_gen::train::lora::SDXL_ATTN_TARGETS), the torch
/// `DEFAULT_LORA_TARGET_MODULES`, and the MLX Z-Image trainer. `to_out.0` is the first element of
/// diffusers' `to_out` `ModuleList`, so its path segment literally contains the `.0`.
pub const Z_IMAGE_ATTN_TARGETS: [&str; 4] = ["to_q", "to_k", "to_v", "to_out.0"];

#[derive(Debug, Clone)]
struct QkNorm {
    norm_q: RmsNorm,
    norm_k: RmsNorm,
}

impl QkNorm {
    fn new(head_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm_q: candle_nn::rms_norm(head_dim, eps, vb.pp("norm_q"))?,
            norm_k: candle_nn::rms_norm(head_dim, eps, vb.pp("norm_k"))?,
        })
    }

    fn forward(&self, q: &Tensor, k: &Tensor, execution: OpMode) -> Result<(Tensor, Tensor)> {
        Ok((
            execution.rms(&self.norm_q, q)?,
            execution.rms(&self.norm_k, k)?,
        ))
    }

    fn weight_bytes(&self) -> u64 {
        candle_gen::train::block_swap::rms_norm_bytes(&self.norm_q)
            + candle_gen::train::block_swap::rms_norm_bytes(&self.norm_k)
    }

    fn copy_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            norm_q: candle_gen::train::block_swap::rms_norm_to_device(&self.norm_q, 1e-5, device)?,
            norm_k: candle_gen::train::block_swap::rms_norm_to_device(&self.norm_k, 1e-5, device)?,
        })
    }
}

#[derive(Debug, Clone)]
struct ZImageAttention {
    qkv_pack: Option<FrozenProjectionPack>,
    to_q: Projection,
    to_k: Projection,
    to_v: Projection,
    to_out: Projection,
    qk_norm: Option<QkNorm>,
    n_heads: usize,
    head_dim: usize,
    use_accelerated_attn: bool,
    execution: OpMode,
}

impl ZImageAttention {
    fn new(
        cfg: &Config,
        vb: VarBuilder,
        execution: OpMode,
        detect_packed: bool,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        if execution == OpMode::Composable {
            debug_assert_eq!(cfg.n_kv_heads, cfg.n_heads);
        }
        let dim = cfg.dim;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();

        // Packed bases are the full dotted key prefixes (the `.scales` siblings live directly under
        // `attention.to_q` … `attention.to_out.0`), so the detect uses the base string — never `.pp()`
        // past the sibling (the key-remap trap for `to_out.0`).
        let load = |in_dim, out_dim, base| {
            Projection::load(
                in_dim,
                out_dim,
                &vb,
                base,
                false,
                execution,
                detect_packed,
                sidecars,
            )
        };
        let to_q = load(dim, n_heads * head_dim, "to_q")?;
        let to_k = load(dim, cfg.n_kv_heads * head_dim, "to_k")?;
        let to_v = load(dim, cfg.n_kv_heads * head_dim, "to_v")?;
        let to_out = load(n_heads * head_dim, dim, "to_out.0")?;

        // The stock `QkNorm::new(head_dim, eps, vb.clone())` loads `attention.norm_q`/`norm_k` as
        // siblings of the projections (NOT nested under a `qk_norm` prefix) — reproduce exactly.
        let qk_norm = if cfg.qk_norm {
            Some(QkNorm::new(head_dim, 1e-5, vb.clone())?)
        } else {
            None
        };

        Ok(Self {
            qkv_pack: None,
            to_q,
            to_k,
            to_v,
            to_out,
            qk_norm,
            n_heads,
            head_dim,
            use_accelerated_attn: cfg.use_accelerated_attn,
            execution,
        })
    }

    fn forward_with_guidance(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
        guidance: BlockGuidance<'_>,
    ) -> candle_gen::Result<Tensor> {
        let (b, seq_len, _) = hidden_states.dims3()?;

        let (q, k, v) = match &self.qkv_pack {
            Some(pack) => {
                let [q, k, v] = pack
                    .forward_lora(
                        hidden_states,
                        &[
                            self.to_q.trainable(),
                            self.to_k.trainable(),
                            self.to_v.trainable(),
                        ],
                    )?
                    .try_into()
                    .map_err(|_| {
                        candle_gen::CandleError::Msg(
                            "z-image: packed QKV did not return three projections".into(),
                        )
                    })?;
                candle_gen::train::profile::cohort_reuse("zimage:actual-frozen-QKV-pack");
                (q, k, v)
            }
            None => (
                self.to_q.forward(hidden_states)?,
                self.to_k.forward(hidden_states)?,
                self.to_v.forward(hidden_states)?,
            ),
        };

        let q = q.reshape((b, seq_len, self.n_heads, self.head_dim))?;
        let k = k.reshape((b, seq_len, self.n_heads, self.head_dim))?;
        let v = v.reshape((b, seq_len, self.n_heads, self.head_dim))?;

        let (q, k) = if let Some(ref norm) = self.qk_norm {
            norm.forward(&q, &k, self.execution)?
        } else {
            (q, k)
        };

        let q = apply_rotary_emb(&q, cos, sin)?;
        let k = apply_rotary_emb(&k, cos, sin)?;

        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let context = match guidance {
            BlockGuidance::Ordinary(pag_x_len) => {
                crate::common::apply_attention_with_pag(&q, &k, &v, pag_x_len, |q, k, v| {
                    self.attention_dispatch(q, k, v, attention_mask, scale, attention_plan)
                })?
            }
            BlockGuidance::Nag(nag) => {
                let mask = Self::additive_mask(attention_mask, q.dtype())?;
                let inputs = AttnInputs::new(&q, &k, &v).with_nag(nag);
                attend_nag(
                    "z-image",
                    match &mask {
                        Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                        None => inputs,
                    },
                    self.attention_policy(attention_plan),
                )?
            }
        };
        let context = context.transpose(1, 2)?.reshape((b, seq_len, ()))?;
        Ok(self.to_out.forward(&context)?)
    }

    /// Visit the four attention projections (`{prefix}.to_q/to_k/to_v/to_out.0`) — the surface the
    /// Z-Image trainer's LoRA/LoKr adapts (sc-11105). `to_out` carries the diffusers `.0` suffix.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.to_q.visit_inference(&format!("{prefix}.to_q"), f)?;
        self.to_k.visit_inference(&format!("{prefix}.to_k"), f)?;
        self.to_v.visit_inference(&format!("{prefix}.to_v"), f)?;
        self.to_out
            .visit_inference(&format!("{prefix}.to_out.0"), f)?;
        Ok(())
    }

    /// The policy of every non-training attention call, ordinary and NAG. `use_accelerated_attn`
    /// asks the shared op for Candle's fused Metal SDPA, which it ignores off Metal.
    fn attention_policy<'a>(&self, plan: AttentionPlan<'a>) -> AttnPolicy<'a> {
        AttnPolicy::dense()
            .with_plan(plan)
            .with_metal_sdpa(self.use_accelerated_attn)
    }

    /// Attention dispatch. The Z-Image DiT **always** passes an attention mask (from `prepare_inputs`),
    /// and the stock model's CUDA flash-attn path falls back to `attention_basic` whenever a mask is
    /// present (flash-attn can't take a custom mask) — so on CUDA the flash path is never actually taken
    /// here and this vendored copy needs no `candle-flash-attn` dependency. Metal keeps the fused SDPA
    /// path (it accepts an additive mask); everything else runs the materialized `attention_basic`. This
    /// is behaviorally identical to the stock dispatch for the mask-always inputs the DiT feeds.
    fn attention_dispatch(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f64,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<Tensor> {
        if self.execution == OpMode::Composable {
            let mask = Self::additive_mask(mask, q.dtype())?;
            // Pinned to the materialized path (SW-6130; the fused kernel has no backward).
            return candle_gen::fused_attention::with_materialized_attention(|| {
                candle_gen::fused_attention::training_sdpa_bhsd(
                    q,
                    k,
                    v,
                    scale,
                    mask.as_ref(),
                    |scores| candle_nn::ops::softmax(scores, D::Minus1),
                    attention_plan,
                )
            });
        }
        // Off Metal, `attention_basic` keeps its softmax for gradient-tracked operands, which
        // `AttentionOp::attend` would change.
        if self.use_accelerated_attn && q.device().is_metal() {
            let mask = Self::additive_mask(mask, q.dtype())?;
            let inputs = AttnInputs::new(q, k, v);
            return AttentionOp::attend(
                match &mask {
                    Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                    None => inputs,
                },
                self.attention_policy(attention_plan),
            );
        }
        self.attention_basic(q, k, v, mask, scale, attention_plan)
    }

    fn attention_basic(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f64,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<Tensor> {
        // Build the optional additive `[B,1,1,seq]` mask up front. i32-overflow guard (sc-9116): the
        // image-token scores `[B, n, seq, seq]` reach `~24·16384² ≈ 6.4e9 > i32::MAX` at a 2048² render
        // (this is the CPU/CUDA `basic` fallback — the Metal path uses candle's fused `sdpa`), so chunk
        // over the query rows (byte-identical for common sizes) via the shared helper.
        let m = Self::additive_mask(mask, q.dtype())?;
        candle_gen::sdpa_planned_bhsd(
            q,
            k,
            v,
            scale,
            m.as_ref(),
            candle_gen::candle_nn::ops::softmax_last_dim,
            attention_plan,
        )
    }

    fn additive_mask(mask: Option<&Tensor>, dtype: DType) -> Result<Option<Tensor>> {
        mask.map(|mask| {
            let mask = mask.unsqueeze(1)?.unsqueeze(2)?.to_dtype(dtype)?;
            (mask - 1.0)? * 1e9
        })
        .transpose()
    }

    fn base_weight_bytes(&self) -> u64 {
        self.to_q.base_weight_bytes()
            + self.to_k.base_weight_bytes()
            + self.to_v.base_weight_bytes()
            + self.to_out.base_weight_bytes()
            + self.qk_norm.as_ref().map_or(0, QkNorm::weight_bytes)
    }

    fn offload_frozen_base_to_host(&mut self) -> Result<()> {
        self.qkv_pack = None;
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        if let Some(ref mut qk) = self.qk_norm {
            *qk = qk.copy_to_device(&Device::Cpu)?;
        }
        Ok(())
    }

    fn copy_base_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            qkv_pack: None,
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            qk_norm: self
                .qk_norm
                .as_ref()
                .map(|qk| qk.copy_to_device(device))
                .transpose()?,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            use_accelerated_attn: self.use_accelerated_attn,
            execution: self.execution,
        })
    }
}

#[derive(Debug, Clone)]
struct FeedForward {
    w1: Projection,
    w2: Projection,
    w3: Projection,
}

impl FeedForward {
    fn new(
        dim: usize,
        hidden_dim: usize,
        vb: VarBuilder,
        execution: OpMode,
        detect_packed: bool,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        Ok(Self {
            w1: Projection::load(
                dim,
                hidden_dim,
                &vb,
                "w1",
                false,
                execution,
                detect_packed,
                sidecars,
            )?,
            w2: Projection::load(
                hidden_dim,
                dim,
                &vb,
                "w2",
                false,
                execution,
                detect_packed,
                sidecars,
            )?,
            w3: Projection::load(
                dim,
                hidden_dim,
                &vb,
                "w3",
                false,
                execution,
                detect_packed,
                sidecars,
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x1 = self.w1.forward(x)?.silu()?;
        let x3 = self.w3.forward(x)?;
        self.w2.forward(&(x1 * x3)?)
    }

    /// Visit the three SwiGLU projections (`{prefix}.w1/w2/w3`) — part of the adaptable surface (sc-11105).
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.w1.visit_inference(&format!("{prefix}.w1"), f)?;
        self.w2.visit_inference(&format!("{prefix}.w2"), f)?;
        self.w3.visit_inference(&format!("{prefix}.w3"), f)?;
        Ok(())
    }

    fn base_weight_bytes(&self) -> u64 {
        self.w1.base_weight_bytes() + self.w2.base_weight_bytes() + self.w3.base_weight_bytes()
    }

    fn offload_frozen_base_to_host(&mut self) -> Result<()> {
        self.w1.offload_frozen_base_to_host()?;
        self.w2.offload_frozen_base_to_host()?;
        self.w3.offload_frozen_base_to_host()
    }

    fn copy_base_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            w1: self.w1.copy_base_to_device(device)?,
            w2: self.w2.copy_base_to_device(device)?,
            w3: self.w3.copy_base_to_device(device)?,
        })
    }
}

/// The final layer's param-free LayerNorm eps (candle-transformers' `LayerNormNoParams::new(1e-6)`).
const FINAL_NORM_EPS: f64 = 1e-6;

/// The final layer's `LayerNormNoParams(x) · (1 + scale)` — candle-transformers' param-free
/// LayerNorm (f32 internal: `sum_keepdim / n` mean, centre, `sqr().sum_keepdim / n`, `+ eps`,
/// `sqrt`, divide, cast back — the composable LayerNorm chain) then the scale-only modulation,
/// as the shared fused AdaLN (SW-6129, [`AdaLnChain::layer`]): bit-identical to that chain,
/// which it runs everywhere else (and for the trainer's gradient-tracked operands).
fn final_norm_scale(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    adaln_chain_scale_only(x, &AdaLnChain::layer(FINAL_NORM_EPS), scale)
}

struct FinalLayer {
    linear: AdaptLinear,
    adaln_silu: AdaptLinear,
}

impl FinalLayer {
    fn new(
        hidden_size: usize,
        out_channels: usize,
        vb: VarBuilder,
        execution: OpMode,
        detect_packed: bool,
    ) -> Result<Self> {
        let linear = frozen_projection(
            hidden_size,
            out_channels,
            &vb,
            "linear",
            execution,
            detect_packed,
        )?;
        let adaln_dim = hidden_size.min(ADALN_EMBED_DIM);
        // The stock builds this at `adaLN_modulation.1` (index `.0` is a param-free SiLU).
        let adaln_silu = frozen_projection(
            adaln_dim,
            hidden_size,
            &vb,
            "adaLN_modulation.1",
            execution,
            detect_packed,
        )?;
        Ok(Self { linear, adaln_silu })
    }

    fn forward(&self, x: &Tensor, c: &Tensor) -> Result<Tensor> {
        let scale = self.adaln_silu.forward(&c.silu()?)?.unsqueeze(1)?;
        let x = final_norm_scale(x, &scale)?;
        self.linear.forward(&x)
    }

    /// Visit the output-head projections (`{prefix}.linear`, `{prefix}.adaLN_modulation.1`) — part of
    /// the adaptable surface (sc-11105). `norm_final` is param-free, not a projection.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f(&format!("{prefix}.linear"), &mut self.linear)?;
        f(
            &format!("{prefix}.adaLN_modulation.1"),
            &mut self.adaln_silu,
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ZImageTransformerBlock {
    execution: OpMode,
    norm_eps: f64,
    attention: ZImageAttention,
    feed_forward: FeedForward,
    attention_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    adaln_modulation: Option<Projection>,
}

impl ZImageTransformerBlock {
    pub(crate) fn new(cfg: &Config, modulation: bool, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, modulation, vb, OpMode::Composable, false, None)
    }

    fn new_inference(cfg: &Config, modulation: bool, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, modulation, vb, OpMode::Fused, true, None)
    }

    fn new_streamed(
        cfg: &Config,
        modulation: bool,
        vb: VarBuilder,
        sidecars: &PackedWeightSidecars,
        block_index: usize,
    ) -> Result<Self> {
        let block_prefix = format!("layers.{block_index}");
        Self::build(
            cfg,
            modulation,
            vb,
            OpMode::Fused,
            true,
            Some((sidecars, &block_prefix)),
        )
    }

    fn build(
        cfg: &Config,
        modulation: bool,
        vb: VarBuilder,
        execution: OpMode,
        detect_packed: bool,
        sidecars: Option<(&PackedWeightSidecars, &str)>,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let hidden_dim = cfg.hidden_dim();

        let attn_prefix = sidecars.map(|(_, prefix)| format!("{prefix}.attention"));
        let ff_prefix = sidecars.map(|(_, prefix)| format!("{prefix}.feed_forward"));
        let attention = ZImageAttention::new(
            cfg,
            vb.pp("attention"),
            execution,
            detect_packed,
            sidecars
                .zip(attn_prefix.as_deref())
                .map(|((cache, _), prefix)| (cache, prefix)),
        )?;
        let feed_forward = FeedForward::new(
            dim,
            hidden_dim,
            vb.pp("feed_forward"),
            execution,
            detect_packed,
            sidecars
                .zip(ff_prefix.as_deref())
                .map(|((cache, _), prefix)| (cache, prefix)),
        )?;

        let attention_norm1 =
            candle_gen::candle_nn::rms_norm(dim, cfg.norm_eps, vb.pp("attention_norm1"))?;
        let attention_norm2 =
            candle_gen::candle_nn::rms_norm(dim, cfg.norm_eps, vb.pp("attention_norm2"))?;
        let ffn_norm1 = candle_gen::candle_nn::rms_norm(dim, cfg.norm_eps, vb.pp("ffn_norm1"))?;
        let ffn_norm2 = candle_gen::candle_nn::rms_norm(dim, cfg.norm_eps, vb.pp("ffn_norm2"))?;

        let adaln_modulation = if modulation {
            let adaln_dim = dim.min(ADALN_EMBED_DIM);
            // Packed base `adaLN_modulation.0` (the `.0` is the linear; the stock nests via `.pp("0")`).
            let adaln = vb.pp("adaLN_modulation");
            let prefix = sidecars.map(|(_, prefix)| format!("{prefix}.adaLN_modulation"));
            Some(Projection::load(
                adaln_dim,
                4 * dim,
                &adaln,
                "0",
                true,
                execution,
                detect_packed,
                sidecars
                    .zip(prefix.as_deref())
                    .map(|((cache, _), prefix)| (cache, prefix)),
            )?)
        } else {
            None
        };

        Ok(Self {
            execution,
            norm_eps: cfg.norm_eps,
            attention,
            feed_forward,
            attention_norm1,
            attention_norm2,
            ffn_norm1,
            ffn_norm2,
            adaln_modulation,
        })
    }

    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        let attention = &mut self.attention;
        for linear in [
            &mut attention.to_q,
            &mut attention.to_k,
            &mut attention.to_v,
            &mut attention.to_out,
        ] {
            f(linear.trainable_mut())?;
        }
        Ok(())
    }

    fn visit_linears(&self, f: &mut dyn FnMut(&LoraLinear)) {
        let a = &self.attention;
        for lin in [&a.to_q, &a.to_k, &a.to_v, &a.to_out] {
            f(lin.trainable());
        }
        let ff = &self.feed_forward;
        for lin in [&ff.w1, &ff.w2, &ff.w3] {
            f(lin.trainable());
        }
        if let Some(adaln) = &self.adaln_modulation {
            f(adaln.trainable());
        }
    }

    /// [`visit_linears`](Self::visit_linears), mutably.
    fn visit_linears_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.visit_lora_mut(f)?;
        let ff = &mut self.feed_forward;
        for lin in [&mut ff.w1, &mut ff.w2, &mut ff.w3] {
            f(lin.trainable_mut())?;
        }
        if let Some(adaln) = &mut self.adaln_modulation {
            f(adaln.trainable_mut())?;
        }
        Ok(())
    }

    fn forward(
        &self,
        x: &Tensor,
        attn_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
    ) -> Result<Tensor> {
        into_candle_core(self.forward_with_attention_plan(
            x,
            attn_mask,
            cos,
            sin,
            adaln_input,
            default_attention_plan(),
        ))
    }

    pub(crate) fn forward_with_attention_plan(
        &self,
        x: &Tensor,
        attn_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<Tensor> {
        self.forward_with_guidance(
            x,
            attn_mask,
            cos,
            sin,
            adaln_input,
            attention_plan,
            BlockGuidance::Ordinary(None),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_guidance(
        &self,
        x: &Tensor,
        attn_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
        attention_plan: AttentionPlan<'_>,
        guidance: BlockGuidance<'_>,
    ) -> candle_gen::Result<Tensor> {
        if let Some(ref adaln) = self.adaln_modulation {
            let adaln_input = adaln_input.expect("adaln_input required when modulation=true");
            let modulation = adaln.forward(adaln_input)?.unsqueeze(1)?;
            let chunks = modulation.chunk(4, D::Minus1)?;
            let (scale_msa, gate_msa, scale_mlp, gate_mlp) =
                (&chunks[0], &chunks[1], &chunks[2], &chunks[3]);

            let gate_msa = gate_msa.tanh()?;
            let gate_mlp = gate_mlp.tanh()?;
            let scaled = self
                .execution
                .rms_scale(&self.attention_norm1, x, scale_msa)?;
            let attn_out = self.attention.forward_with_guidance(
                &scaled,
                attn_mask,
                cos,
                sin,
                attention_plan,
                guidance,
            )?;
            let attn_out = self.execution.rms(&self.attention_norm2, &attn_out)?;
            let x = (x + gate_msa.broadcast_mul(&attn_out)?)?;

            let scaled = self.execution.rms_scale(&self.ffn_norm1, &x, scale_mlp)?;
            let ffn_out = self.feed_forward.forward(&scaled)?;
            let ffn_out = self.execution.rms(&self.ffn_norm2, &ffn_out)?;
            Ok((x + gate_mlp.broadcast_mul(&ffn_out)?)?)
        } else {
            let normed = self.execution.rms(&self.attention_norm1, x)?;
            let attn_out = self.attention.forward_with_guidance(
                &normed,
                attn_mask,
                cos,
                sin,
                attention_plan,
                guidance,
            )?;
            let attn_out = self.execution.rms(&self.attention_norm2, &attn_out)?;
            let x = (x + attn_out)?;

            let normed = self.execution.rms(&self.ffn_norm1, &x)?;
            let ffn_out = self.feed_forward.forward(&normed)?;
            let ffn_out = self.execution.rms(&self.ffn_norm2, &ffn_out)?;
            Ok((x + ffn_out)?)
        }
    }

    /// Visit every adaptable projection in the block under `{prefix}` — the attention + feed-forward
    /// projections, plus the optional `{prefix}.adaLN_modulation.0` (the four RMSNorms are dense, not
    /// projections). sc-11105.
    fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        self.attention
            .visit_adaptable_mut(&format!("{prefix}.attention"), f)?;
        self.feed_forward
            .visit_adaptable_mut(&format!("{prefix}.feed_forward"), f)?;
        if let Some(adaln) = self.adaln_modulation.as_mut() {
            adaln.visit_inference(&format!("{prefix}.adaLN_modulation.0"), f)?;
        }
        Ok(())
    }
}

/// The constant side tensors the **main** transformer layers and the final layer consume, produced
/// once by [`ZImageTransformer2DModel::forward_pre_main`]. None of these depend on an adapter `Var`
/// (the AdaLN conditioning is the frozen `t_embedder`'s output; the RoPE tables + masks are pure
/// functions of the token geometry), so the gradient-checkpointing path captures them as detached
/// constants shared across every recomputed main-layer segment — exactly how the SDXL trainer captures
/// the time embedding + encoder states. The image-token bookkeeping (`img_seq_len`/`orig_size`) is what
/// [`ZImageTransformer2DModel::velocity_out`] needs to narrow + unpatchify the image portion back out.
#[derive(Debug, Clone)]
pub struct MainContext {
    adaln_input: Tensor,
    unified_cos: Tensor,
    unified_sin: Tensor,
    unified_attn_mask: Tensor,
    img_seq_len: usize,
    orig_size: (usize, usize, usize),
}

#[derive(Debug, Clone)]
struct StreamGeometry {
    cos: Tensor,
    sin: Tensor,
    mask: Tensor,
}

pub(crate) struct PositionedGeometry {
    image_positions: Tensor,
    caption_positions: Tensor,
    image: StreamGeometry,
    caption: StreamGeometry,
}

#[derive(Debug, Clone)]
struct ConditioningGeometry {
    image: StreamGeometry,
    caption: StreamGeometry,
    unified: StreamGeometry,
}

impl candle_gen::train::block_swap::SwappableBlock for ZImageTransformerBlock {
    fn base_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::rms_norm_bytes;
        self.attention.base_weight_bytes()
            + self.feed_forward.base_weight_bytes()
            + rms_norm_bytes(&self.attention_norm1)
            + rms_norm_bytes(&self.attention_norm2)
            + rms_norm_bytes(&self.ffn_norm1)
            + rms_norm_bytes(&self.ffn_norm2)
            + self
                .adaln_modulation
                .as_ref()
                .map_or(0, Projection::base_weight_bytes)
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        use candle_gen::train::block_swap::rms_norm_to_device;
        self.attention.offload_frozen_base_to_host()?;
        self.feed_forward.offload_frozen_base_to_host()?;
        self.attention_norm1 =
            rms_norm_to_device(&self.attention_norm1, self.norm_eps, &Device::Cpu)?;
        self.attention_norm2 =
            rms_norm_to_device(&self.attention_norm2, self.norm_eps, &Device::Cpu)?;
        self.ffn_norm1 = rms_norm_to_device(&self.ffn_norm1, self.norm_eps, &Device::Cpu)?;
        self.ffn_norm2 = rms_norm_to_device(&self.ffn_norm2, self.norm_eps, &Device::Cpu)?;
        if let Some(ref mut adaln) = self.adaln_modulation {
            adaln.offload_frozen_base_to_host()?;
        }
        Ok(())
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        use candle_gen::train::block_swap::rms_norm_to_device;
        Ok(Self {
            execution: self.execution,
            norm_eps: self.norm_eps,
            attention: self.attention.copy_base_to_device(device)?,
            feed_forward: self.feed_forward.copy_base_to_device(device)?,
            attention_norm1: rms_norm_to_device(&self.attention_norm1, self.norm_eps, device)?,
            attention_norm2: rms_norm_to_device(&self.attention_norm2, self.norm_eps, device)?,
            ffn_norm1: rms_norm_to_device(&self.ffn_norm1, self.norm_eps, device)?,
            ffn_norm2: rms_norm_to_device(&self.ffn_norm2, self.norm_eps, device)?,
            adaln_modulation: self
                .adaln_modulation
                .as_ref()
                .map(|a| a.copy_base_to_device(device))
                .transpose()?,
        })
    }
}

/// One Z-Image graph with resident or bounded-window main layers.
pub struct ZImageTransformer2DModel {
    t_embedder: TimestepEmbedder,
    execution: OpMode,
    device: Device,
    block_swap_device: Option<Device>,
    preparation_owner: Arc<()>,
    cap_embedder_norm: RmsNorm,
    cap_embedder_linear: AdaptLinear,
    x_embedder: AdaptLinear,
    final_layer: FinalLayer,
    noise_refiner: Vec<ZImageTransformerBlock>,
    context_refiner: Vec<ZImageTransformerBlock>,
    layers: TransformerLayers,
    rope_embedder: RopeEmbedder,
    cfg: Config,
    training_captions: Vec<(TensorId, Tensor, usize)>,
    training_geometry: std::collections::HashMap<
        (usize, usize, usize, usize, TensorId, TensorId),
        ConditioningGeometry,
    >,
    /// Per-instance scheduler trace for mutation-sensitive plain-forward tests. Test-only and
    /// mutex-backed so parallel tests never share recorder state.
    #[cfg(test)]
    streamed_window_trace: std::sync::Mutex<Vec<(usize, usize)>>,
    #[cfg(test)]
    prepare_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

#[derive(Clone, Copy)]
enum BlockGuidance<'a> {
    Ordinary(Option<usize>),
    Nag(AttnNag<'a>),
}

/// NAG declaration of the main-stack rows [image, positive caption, negative caption].
struct PreparedNag {
    config: gen_core::NagConfig,
    layout: NagLayout,
}

/// Request-owned geometry conditioning. RoPE tables and the refined caption stream are independent of
/// the current denoise latent and timestep, so the render creates this once per CFG branch.
pub(crate) struct PreparedConditioning {
    geometry: (usize, usize, usize, usize, usize),
    owner: Arc<()>,
    dtype: DType,
    device: candle_gen::candle_core::DeviceLocation,
    orig_size: (usize, usize, usize),
    img_seq_len: usize,
    x_cos: Tensor,
    x_sin: Tensor,
    /// `None`: the image stream is all-valid (always, by construction), so no mask is applied,
    /// exactly what an all-ones mask's zero additive term does.
    x_attn_mask: Option<Tensor>,
    cap: Tensor,
    nag: Option<PreparedNag>,
    unified_cos: Tensor,
    unified_sin: Tensor,
    /// `None` when the caption padding was trimmed ([`caption_padding_trim`]): every remaining key
    /// is valid. `Some` keeps the original key-padding mask.
    unified_attn_mask: Option<Tensor>,
}

impl PreparedConditioning {
    /// Append the negative caption to this positive conditioning, so one main-stack pass carries
    /// [image, positive caption, negative caption]. `shift` moves each caption's coordinates to the
    /// shared image origin.
    fn bind_negative(
        mut self,
        negative: Self,
        shift: NagTextShift,
        config: &gen_core::NagConfig,
        rope_embedder: &RopeEmbedder,
    ) -> candle_gen::Result<Self> {
        let images = self.img_seq_len;
        let (pos_len, neg_len) = (self.cap.dim(1)?, negative.cap.dim(1)?);
        let caption_rope = |branch: &Self, length, shift| -> Result<(Tensor, Tensor)> {
            if shift == 0 {
                return Ok((
                    branch.unified_cos.narrow(0, images, length)?,
                    branch.unified_sin.narrow(0, images, length)?,
                ));
            }
            let positions =
                create_coordinate_grid((length, 1, 1), (1 + shift, 0, 0), branch.cap.device())?;
            rope_embedder.forward(&positions)
        };
        let (pc, ps) = caption_rope(&self, pos_len, shift.positive)?;
        let (nc, ns) = caption_rope(&negative, neg_len, shift.negative)?;
        // The branch that does not move already has its image rows at the shared origin. Candle
        // patchify produces only real image rows (no synthetic pad rows).
        let image = if shift.positive == 0 {
            &self
        } else {
            &negative
        };
        let cos = Tensor::cat(&[image.unified_cos.narrow(0, 0, images)?, pc, nc], 0)?;
        let sin = Tensor::cat(&[image.unified_sin.narrow(0, 0, images)?, ps, ns], 0)?;
        // A caption without a mask is all valid. Without any mask the fused kernels stay eligible.
        if self.unified_attn_mask.is_some() || negative.unified_attn_mask.is_some() {
            let batch = self.cap.dim(0)?;
            let ones = |rows| Tensor::ones((batch, rows), DType::U8, self.cap.device());
            let pos_mask = match &self.unified_attn_mask {
                Some(mask) => mask.clone(),
                None => ones(images + pos_len)?,
            };
            let neg_mask = match &negative.unified_attn_mask {
                Some(mask) => mask.narrow(1, images, neg_len)?,
                None => ones(neg_len)?,
            };
            self.unified_attn_mask = Some(Tensor::cat(&[pos_mask, neg_mask], 1)?);
        }
        self.unified_cos = cos;
        self.unified_sin = sin;
        self.cap = Tensor::cat(&[self.cap, negative.cap], 1)?;
        self.nag = Some(PreparedNag {
            config: config.clone(),
            layout: NagLayout::joint([
                NagSpan::target(images),
                NagSpan::positive(pos_len),
                NagSpan::negative(neg_len),
            ])?,
        });
        Ok(self)
    }
}

/// The exact key-padding rewrite of one prepared request (SW-6130): `Some(valid)` when every caption
/// row of `cap_mask` (`[B, L]`, `1` = valid) is the same valid **prefix** of `valid > 0` tokens followed
/// only by padding. Then the padded caption tokens can be removed from the joint sequence without
/// changing any output, because:
///
/// - a padded token is only ever a *key* under a `(0 - 1) * 1e9` additive mask, so its softmax weight
///   is exactly zero for every query (the f32 `exp` underflows): removing the key changes no row;
/// - everything else is per token (projections, QK norm, RoPE, FFN, AdaLN from the timestep only), so
///   a padded token's own hidden state never reaches a valid one;
/// - the velocity reads only the leading image tokens (`output_velocity` narrows `0..img_seq_len`);
/// - RoPE positions are computed from the **padded** length before the trim (the image grid starts at
///   `padded_len + 1`), and a valid caption token keeps its row of the caption grid.
///
/// The image refiner, caption refiner and main layers then call attention with no mask, which the
/// shared router can send to the fused kernel. `None` (rows of different valid lengths, a non-prefix
/// mask, or an empty caption) keeps the masked path unchanged.
pub(crate) fn caption_padding_trim(rows: &[Vec<u8>]) -> Option<usize> {
    let mut valid = None;
    for row in rows {
        let n = row.iter().take_while(|&&m| m != 0).count();
        if n == 0 || row[n..].iter().any(|&m| m != 0) || valid.is_some_and(|v| v != n) {
            return None;
        }
        valid = Some(n);
    }
    valid
}

/// Main-stack residency for ladder rung 4. The front-end, refiners, and final projection remain
/// resident; the 30 uniform `layers` blocks can instead be rebuilt from the retained read-only
/// safetensors view one window at a time.
enum TransformerLayers {
    Resident(Vec<ZImageTransformerBlock>),
    Streamed {
        weights: VarBuilder<'static>,
        sidecars: Option<Arc<PackedWeightSidecars>>,
        adapters: Option<crate::adapters::AdditivePlan>,
    },
}

impl ZImageTransformer2DModel {
    pub fn new(cfg: &Config, vb: VarBuilder<'_>) -> Result<Self> {
        Self::build(cfg, vb, OpMode::Composable, false, None)
    }

    /// Build for QLoRA training over a packed Q4/Q8 frozen base (`SW-7436`): keeps packed
    /// `QLinear` bases while preserving composable differentiable forward/backward and trainable
    /// `LoraLinear` adapter slots.
    pub fn new_qlora(cfg: &Config, vb: VarBuilder<'_>) -> Result<Self> {
        Self::build(cfg, vb, OpMode::Composable, true, None)
    }

    /// Whether any base projection in this DiT holds a packed Q4/Q8 quantized weight (`SW-7436`).
    pub fn is_packed(&self) -> bool {
        if self.x_embedder.is_packed() || self.cap_embedder_linear.is_packed() {
            return true;
        }
        let mut packed = false;
        self.visit_block_linears(&mut |lin| {
            if lin.is_packed() {
                packed = true;
            }
        });
        packed
    }

    pub(crate) fn new_inference(cfg: &Config, vb: VarBuilder<'_>) -> Result<Self> {
        Self::build(cfg, vb, OpMode::Fused, true, None)
    }

    /// Keep all main-stack blocks on the host until their admitted window runs.
    pub(crate) fn new_block_streamed(cfg: &Config, vb: VarBuilder<'static>) -> Result<Self> {
        Self::new_streamed(cfg, vb, None)
    }

    pub(crate) fn new_block_streamed_with_sidecars(
        cfg: &Config,
        vb: VarBuilder<'static>,
        sidecars: Arc<PackedWeightSidecars>,
    ) -> Result<Self> {
        Self::new_streamed(cfg, vb, Some(sidecars))
    }

    fn new_streamed(
        cfg: &Config,
        vb: VarBuilder<'static>,
        sidecars: Option<Arc<PackedWeightSidecars>>,
    ) -> Result<Self> {
        let layers = TransformerLayers::Streamed {
            weights: vb.clone(),
            sidecars,
            adapters: None,
        };
        Self::build(cfg, vb, OpMode::Fused, true, Some(layers))
    }

    fn build(
        cfg: &Config,
        vb: VarBuilder<'_>,
        execution: OpMode,
        detect_packed: bool,
        streamed: Option<TransformerLayers>,
    ) -> Result<Self> {
        let device = vb.device();
        let dtype = vb.dtype();

        let adaln_dim = cfg.dim.min(ADALN_EMBED_DIM);
        let t_embedder = TimestepEmbedder::new(
            adaln_dim,
            1024,
            vb.pp("t_embedder"),
            execution,
            detect_packed,
        )?;

        let cap_embedder_norm = candle_gen::candle_nn::rms_norm(
            cfg.cap_feat_dim,
            cfg.norm_eps,
            vb.pp("cap_embedder").pp("0"),
        )?;
        let cap_embedder_linear = frozen_projection(
            cfg.cap_feat_dim,
            cfg.dim,
            &vb.pp("cap_embedder"),
            "1",
            execution,
            detect_packed,
        )?;

        let patch_dim = cfg.all_f_patch_size[0]
            * cfg.all_patch_size[0]
            * cfg.all_patch_size[0]
            * cfg.in_channels;
        let x_embedder = frozen_projection(
            patch_dim,
            cfg.dim,
            &vb.pp("all_x_embedder"),
            "2-1",
            execution,
            detect_packed,
        )?;

        let out_channels = cfg.all_patch_size[0]
            * cfg.all_patch_size[0]
            * cfg.all_f_patch_size[0]
            * cfg.in_channels;
        let final_layer = FinalLayer::new(
            cfg.dim,
            out_channels,
            vb.pp("all_final_layer").pp("2-1"),
            execution,
            detect_packed,
        )?;

        // The pad tokens are required checkpoint keys but are not used by the forward.
        vb.get((1, cfg.dim), "x_pad_token")?;
        vb.get((1, cfg.dim), "cap_pad_token")?;

        let build_stack = |name: &str, count, modulation| {
            (0..count)
                .map(|index| {
                    ZImageTransformerBlock::build(
                        cfg,
                        modulation,
                        vb.pp(name).pp(index),
                        execution,
                        detect_packed,
                        None,
                    )
                })
                .collect::<Result<Vec<_>>>()
        };
        let noise_refiner = build_stack("noise_refiner", cfg.n_refiner_layers, true)?;
        let context_refiner = build_stack("context_refiner", cfg.n_refiner_layers, false)?;
        let layers = match streamed {
            Some(layers) => layers,
            None => TransformerLayers::Resident(build_stack("layers", cfg.n_layers, true)?),
        };

        let rope_embedder = RopeEmbedder::new(
            cfg.rope_theta,
            cfg.axes_dims.clone(),
            cfg.axes_lens.clone(),
            device,
            dtype,
        )?;

        Ok(Self {
            t_embedder,
            execution,
            device: device.clone(),
            block_swap_device: None,
            preparation_owner: Arc::new(()),
            cap_embedder_norm,
            cap_embedder_linear,
            x_embedder,
            final_layer,
            noise_refiner,
            context_refiner,
            layers,
            rope_embedder,
            cfg: cfg.clone(),
            training_captions: Vec::new(),
            training_geometry: std::collections::HashMap::new(),
            #[cfg(test)]
            streamed_window_trace: std::sync::Mutex::new(Vec::new()),
            #[cfg(test)]
            prepare_calls: Default::default(),
        })
    }

    pub(crate) fn prepare_training_projections(&mut self) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        let TransformerLayers::Resident(layers) = &mut self.layers else {
            candle_core::bail!("z-image training requires resident layers")
        };
        for block in self
            .noise_refiner
            .iter_mut()
            .chain(self.context_refiner.iter_mut())
            .chain(layers.iter_mut())
        {
            let attention = &mut block.attention;
            attention.qkv_pack = FrozenProjectionPack::prepare_lora(&mut [
                attention.to_q.trainable_mut(),
                attention.to_k.trainable_mut(),
                attention.to_v.trainable_mut(),
            ])?;
        }
        Ok(())
    }

    /// Cache only the immutable caption embedder, before the adaptable context refiner.
    /// The caller replaces the original caption; no second activation copy is retained here.
    pub(crate) fn prepare_training_caption(
        &mut self,
        x: &Tensor,
        caption: &Tensor,
        dtype: DType,
    ) -> Result<Tensor> {
        let inputs = prepare_inputs(x, std::slice::from_ref(caption), x.device())?;
        let features = inputs.cap_feats.to_dtype(dtype)?;
        let projected = self.embed_caption(&features)?;
        self.training_captions.push((
            projected.id(),
            inputs.cap_mask.clone(),
            inputs.text_lengths[0],
        ));
        Ok(projected)
    }

    pub(crate) fn prepare_training_bucket(&mut self, x: &Tensor, caption: &Tensor) -> Result<()> {
        let inputs = self.training_inputs(x, caption)?;
        let geometry = self.build_geometry(&inputs.latents, &inputs.cap_feats, &inputs.cap_mask)?;
        let (b, _, f, h, w) = inputs.latents.dims5()?;
        self.training_geometry
            .insert((b, f, h, w, caption.id(), inputs.cap_mask.id()), geometry);
        Ok(())
    }

    pub(crate) fn training_inputs(&self, x: &Tensor, caption: &Tensor) -> Result<PreparedInputs> {
        match self
            .training_captions
            .iter()
            .find(|(id, _, _)| *id == caption.id())
        {
            Some((_, mask, length)) => {
                candle_gen::train::profile::cohort_reuse(
                    "zimage:frozen-caption-and-mask-storage-hit",
                );
                Ok(PreparedInputs {
                    latents: x.unsqueeze(2)?,
                    cap_feats: caption.clone(),
                    cap_mask: mask.clone(),
                    text_lengths: vec![*length],
                })
            }
            None => prepare_inputs(x, std::slice::from_ref(caption), x.device()),
        }
    }

    fn positioned_geometry(
        &self,
        x: &Tensor,
        caption: &Tensor,
        mask: &Tensor,
    ) -> Result<PositionedGeometry> {
        let (batch, _, frames, height, width) = x.dims5()?;
        let (patch, frame_patch) = (self.cfg.all_patch_size[0], self.cfg.all_f_patch_size[0]);
        let text_len = caption.dim(1)?;
        let grid = (frames / frame_patch, height / patch, width / patch);
        let image_positions = create_coordinate_grid(grid, (text_len + 1, 0, 0), x.device())?;
        let (image_cos, image_sin) = self.rope_embedder.forward(&image_positions)?;
        let caption_positions = create_coordinate_grid((text_len, 1, 1), (1, 0, 0), x.device())?;
        let (caption_cos, caption_sin) = self.rope_embedder.forward(&caption_positions)?;

        Ok(PositionedGeometry {
            image_positions,
            caption_positions,
            image: StreamGeometry {
                cos: image_cos,
                sin: image_sin,
                mask: Tensor::ones((batch, grid.0 * grid.1 * grid.2), DType::U8, x.device())?,
            },
            caption: StreamGeometry {
                cos: caption_cos,
                sin: caption_sin,
                mask: mask.to_dtype(DType::U8)?,
            },
        })
    }

    /// [`caption_padding_trim`]'s rewrite of the geometry: keep the first `valid` caption rows of the
    /// (padded-length) caption grid, their RoPE tables and mask. The image grid is untouched: it was
    /// already offset by the padded caption length.
    pub(crate) fn trim_caption_geometry(
        &self,
        geometry: PositionedGeometry,
        valid: usize,
    ) -> Result<PositionedGeometry> {
        let caption_positions = geometry.caption_positions.narrow(0, 0, valid)?;
        let (cos, sin) = self.rope_embedder.forward(&caption_positions)?;
        Ok(PositionedGeometry {
            caption: StreamGeometry {
                cos,
                sin,
                mask: geometry.caption.mask.narrow(1, 0, valid)?,
            },
            caption_positions,
            ..geometry
        })
    }

    fn join_geometry(&self, geometry: &PositionedGeometry) -> Result<StreamGeometry> {
        let positions = Tensor::cat(&[&geometry.image_positions, &geometry.caption_positions], 0)?;
        let (cos, sin) = self.rope_embedder.forward(&positions)?;
        let mask = Tensor::cat(&[&geometry.image.mask, &geometry.caption.mask], 1)?;
        Ok(StreamGeometry { cos, sin, mask })
    }

    fn build_geometry(
        &self,
        x: &Tensor,
        caption: &Tensor,
        mask: &Tensor,
    ) -> Result<ConditioningGeometry> {
        let geometry = self.positioned_geometry(x, caption, mask)?;
        let unified = self.join_geometry(&geometry)?;
        Ok(ConditioningGeometry {
            image: geometry.image,
            caption: geometry.caption,
            unified,
        })
    }

    /// Narrow sibling seam for the bespoke Fun-ControlNet provider. Keeping the VACE injection math
    /// in `control.rs` must not expose the packed transformer's weights or layer representation: these
    /// helpers preserve the same packed attention path while containing future residency changes here.
    pub(crate) fn control_config(&self) -> &Config {
        &self.cfg
    }

    pub(crate) fn control_timestep_embedding(&self, t: &Tensor) -> Result<Tensor> {
        self.t_embedder.forward(t)
    }

    pub(crate) fn control_embed_image(&self, patches: &Tensor) -> Result<Tensor> {
        self.x_embedder.forward(patches)
    }

    pub(crate) fn control_rope(&self, position_ids: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rope_embedder.forward(position_ids)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refine_image<F>(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        mut after_layer: F,
    ) -> candle_gen::Result<Tensor>
    where
        F: FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
    {
        if self.noise_refiner.is_empty() {
            return Ok(hidden);
        }
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let group_idx = stack
            .layout()
            .group_index("noise_refiner")
            .expect("z_image layout declares noise_refiner group");
        let uncancelled = candle_gen::gen_core::CancelFlag::default();
        let cancel = attention_plan.cancel.unwrap_or(&uncancelled);
        let config = BlockStackConfig::resident_default();
        let mut hook =
            CandlePostBlockHook::new(|state: Tensor, ctx| after_layer(ctx.local_index, state));
        let (out, _) = stack.run_resident(
            group_idx,
            &self.noise_refiner,
            &config,
            cancel,
            hidden,
            &mut hook,
            |layer, state, _kv, _ctx| {
                layer.forward_with_attention_plan(
                    &state,
                    attention_mask,
                    cos,
                    sin,
                    Some(adaln),
                    attention_plan,
                )
            },
        )?;
        Ok(out)
    }

    pub(crate) fn embed_caption(&self, cap_feats: &Tensor) -> Result<Tensor> {
        let normalized = self.execution.rms(&self.cap_embedder_norm, cap_feats)?;
        self.cap_embedder_linear.forward(&normalized)
    }

    pub(crate) fn refine_caption(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<Tensor> {
        if self.context_refiner.is_empty() {
            return Ok(hidden);
        }
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let group_idx = stack
            .layout()
            .group_index("context_refiner")
            .expect("z_image layout declares context_refiner group");
        let uncancelled = candle_gen::gen_core::CancelFlag::default();
        let cancel = attention_plan.cancel.unwrap_or(&uncancelled);
        let config = BlockStackConfig::resident_default();
        let (out, _) = stack.run_resident(
            group_idx,
            &self.context_refiner,
            &config,
            cancel,
            hidden,
            &mut NoopBlockHooks,
            |layer, state, _kv, _ctx| {
                layer.forward_with_attention_plan(
                    &state,
                    attention_mask,
                    cos,
                    sin,
                    None,
                    attention_plan,
                )
            },
        )?;
        Ok(out)
    }

    /// The main-layer traversal of the VACE control forward. `pag` is `(step context, image prefix
    /// length)`: the shared op perturbs the selected main layers exactly as the base forward does,
    /// while `after_layer` still adds the (unperturbed) control hints after each block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn control_run_layers<F>(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        pag: Option<(crate::common::PagStepContext<'_>, usize)>,
        after_layer: F,
    ) -> candle_gen::Result<Tensor>
    where
        F: FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
    {
        self.run_layers(
            hidden,
            attention_mask,
            cos,
            sin,
            adaln,
            attention_plan,
            transformer_window,
            None,
            pag,
            after_layer,
        )
    }

    /// Declarative [`BlockStackLayout`] for Z-Image given a [`Config`] and streamability.
    pub fn block_stack_layout_for(cfg: &Config, streamable: bool) -> BlockStackLayout {
        let mut groups = Vec::with_capacity(3);
        if cfg.n_refiner_layers > 0 {
            groups.push(
                BlockGroupLayout::new(
                    "noise_refiner",
                    "noise_refiner.",
                    BlockGroupKind::Refiner,
                    cfg.n_refiner_layers,
                )
                .with_checkpoint(true),
            );
            groups.push(
                BlockGroupLayout::new(
                    "context_refiner",
                    "context_refiner.",
                    BlockGroupKind::Refiner,
                    cfg.n_refiner_layers,
                )
                .with_checkpoint(true),
            );
        }
        if cfg.n_layers > 0 {
            groups.push(
                BlockGroupLayout::new(
                    "layers",
                    "layers.",
                    BlockGroupKind::SingleStream,
                    cfg.n_layers,
                )
                .with_streamable(streamable)
                .with_checkpoint(true)
                .with_perturbation(true),
            );
        }
        BlockStackLayout::new("z_image", groups)
    }

    /// Declarative [`BlockStackLayout`] describing Z-Image's refiner and main transformer stacks
    /// (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(
            &self.cfg,
            matches!(self.layers, TransformerLayers::Streamed { .. }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        nag: Option<&PreparedNag>,
        pag: Option<(crate::common::PagStepContext<'_>, usize)>,
        after_layer: impl FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
    ) -> candle_gen::Result<Tensor> {
        let (out, _) = self.run_layers_with_hooks_inner(
            hidden,
            attention_mask,
            cos,
            sin,
            adaln,
            attention_plan,
            transformer_window,
            nag,
            pag,
            None,
            after_layer,
            &mut NoopBlockHooks,
        )?;
        Ok(out)
    }

    /// Hook-accepting main-layer traversal through [`CandleBlockStack`] so callers can attach
    /// `observe`, `perturb`, `checkpoint`, `extra_kv`, and window lifecycle hooks to both resident
    /// and streamed Z-Image trunks.
    #[allow(clippy::too_many_arguments)]
    pub fn run_layers_with_hooks<H>(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        stack_config: Option<BlockStackConfig>,
        hooks: &mut H,
    ) -> candle_gen::Result<(Tensor, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Tensor>,
    {
        self.run_layers_with_hooks_inner(
            hidden,
            attention_mask,
            cos,
            sin,
            adaln,
            attention_plan,
            transformer_window,
            None,
            None,
            stack_config,
            |_, state| Ok(state),
            hooks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layers_with_hooks_inner<H>(
        &self,
        hidden: Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        nag: Option<&PreparedNag>,
        pag: Option<(crate::common::PagStepContext<'_>, usize)>,
        stack_config: Option<BlockStackConfig>,
        mut after_layer: impl FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
        caller_hooks: &mut H,
    ) -> candle_gen::Result<(Tensor, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<Tensor>,
    {
        if self.cfg.n_layers == 0 {
            return Ok((hidden, BlockStackDiagnostics::default()));
        }
        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let main_group = stack
            .layout()
            .group_index("layers")
            .expect("z_image layout declares layers group");
        let main_offset = stack
            .layout()
            .group_offset(main_group)
            .expect("layers group offset");
        let uncancelled = candle_gen::gen_core::CancelFlag::default();
        let cancel = attention_plan.cancel.unwrap_or(&uncancelled);
        let base_config = match stack_config {
            Some(cfg) => cfg,
            None => {
                let mut cfg = BlockStackConfig::resident_default();
                if nag.is_none() {
                    if let Some((pag_ctx, img_seq_len)) = pag {
                        if let Some((branch, policy)) = pag_ctx.to_block_stack_policy(
                            self.cfg.n_layers,
                            main_offset,
                            img_seq_len,
                        ) {
                            cfg = cfg.with_branch(branch).with_perturbation(policy);
                        }
                    }
                }
                cfg
            }
        };
        let guidance_from_ctx = |ctx: &BlockHookContext<'_>| -> BlockGuidance<'_> {
            match nag {
                Some(nag) => BlockGuidance::Nag(AttnNag {
                    layout: &nag.layout,
                    config: &nag.config,
                }),
                None => BlockGuidance::Ordinary(match ctx.perturbation {
                    BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix {
                        prefix_len,
                    }) => Some(prefix_len),
                    _ => None,
                }),
            }
        };
        match &self.layers {
            TransformerLayers::Resident(layers) => {
                let post_hook = CandlePostBlockHook::new(|state: Tensor, ctx| {
                    after_layer(ctx.local_index, state)
                });
                let mut composed = CompositeBlockHooks::new(post_hook, caller_hooks);
                stack.run_resident(
                    main_group,
                    layers,
                    &base_config,
                    cancel,
                    hidden,
                    &mut composed,
                    |layer, state, _kv, ctx| {
                        layer.forward_with_guidance(
                            &state,
                            attention_mask,
                            cos,
                            sin,
                            Some(adaln),
                            attention_plan,
                            guidance_from_ctx(ctx),
                        )
                    },
                )
            }
            TransformerLayers::Streamed {
                weights,
                sidecars,
                adapters,
            } => {
                struct ZImageStreamHooks<'s, F> {
                    #[cfg(test)]
                    trace: &'s std::sync::Mutex<Vec<(usize, usize)>>,
                    #[cfg(not(test))]
                    _marker: std::marker::PhantomData<&'s ()>,
                    after_layer: F,
                }
                impl<F> BlockStackHooks<Tensor> for ZImageStreamHooks<'_, F>
                where
                    F: FnMut(usize, Tensor) -> candle_gen::Result<Tensor>,
                {
                    type ExtraKv = ();

                    fn on_window_open(
                        &mut self,
                        _group_index: usize,
                        range: std::ops::Range<usize>,
                    ) -> gen_core::Result<()> {
                        #[cfg(test)]
                        candle_gen::lock_recover(self.trace).push((range.start, range.end));
                        #[cfg(not(test))]
                        let _ = range;
                        Ok(())
                    }

                    fn post_block(
                        &mut self,
                        state: Tensor,
                        ctx: &BlockHookContext<'_>,
                    ) -> gen_core::Result<BlockPostResult<Tensor>> {
                        let next = (self.after_layer)(ctx.local_index, state)
                            .map_err(gen_core::Error::from)?;
                        Ok(BlockPostResult::Continue(next))
                    }
                }

                let config = base_config
                    .with_window(Some(transformer_window))
                    .with_cancel_per_block(true);
                let stream_hooks = ZImageStreamHooks {
                    #[cfg(test)]
                    trace: &self.streamed_window_trace,
                    #[cfg(not(test))]
                    _marker: std::marker::PhantomData,
                    after_layer: &mut after_layer,
                };
                let mut composed = CompositeBlockHooks::new(stream_hooks, caller_hooks);
                candle_gen::block_stack::run_streamed(
                    &stack,
                    self.device(),
                    main_group,
                    &config,
                    cancel,
                    hidden,
                    &mut composed,
                    || Ok(weights.clone()),
                    |view, index| {
                        let mut block = match sidecars.as_deref() {
                            Some(sidecars) => ZImageTransformerBlock::new_streamed(
                                &self.cfg,
                                true,
                                view.pp("layers").pp(index),
                                sidecars,
                                index,
                            ),
                            None => ZImageTransformerBlock::new_inference(
                                &self.cfg,
                                true,
                                view.pp("layers").pp(index),
                            ),
                        }
                        .map_err(candle_gen::CandleError::from)?;
                        if let Some(plan) = adapters {
                            block.visit_adaptable_mut(
                                &format!("layers.{index}"),
                                &mut |path, linear| {
                                    plan.apply_projection(path, linear, self.device())?;
                                    Ok(())
                                },
                            )?;
                        }
                        Ok(block)
                    },
                    |block, state, _kv, ctx| {
                        block.forward_with_guidance(
                            &state,
                            attention_mask,
                            cos,
                            sin,
                            Some(adaln),
                            attention_plan,
                            guidance_from_ctx(ctx),
                        )
                    },
                )
            }
        }
    }

    pub(crate) fn control_finish(&self, hidden: &Tensor, adaln: &Tensor) -> Result<Tensor> {
        self.final_layer.forward(hidden, adaln)
    }

    /// Forward pass — returns the **raw** DiT velocity `(B, C, F, H, W)` (the pipeline negates it).
    /// Byte-faithful to the stock model's forward (identical phases 1–13).
    pub fn forward(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
    ) -> Result<Tensor> {
        if self.execution == OpMode::Composable {
            return with_op_mode(OpMode::Composable, || {
                let (unified, ctx) = self.forward_pre_main(x, t, cap_feats, cap_mask)?;
                let unified = into_candle_core(self.run_layers(
                    unified,
                    Some(&ctx.unified_attn_mask),
                    &ctx.unified_cos,
                    &ctx.unified_sin,
                    &ctx.adaln_input,
                    default_attention_plan(),
                    self.plain_forward_transformer_window(),
                    None,
                    None,
                    |_, hidden| Ok(hidden),
                ))?;
                self.velocity_out(&unified, &ctx)
            });
        }
        self.forward_with_attention_budget(
            x,
            t,
            cap_feats,
            cap_mask,
            candle_gen::ATTN_SCORES_BUDGET,
        )
    }

    /// [`Self::forward`] with an explicit attention-score budget. Query-row chunking preserves every
    /// query's complete key/value domain while bounding the transient score/probability tensors.
    pub fn forward_with_attention_budget(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
        attention_scores_budget: usize,
    ) -> Result<Tensor> {
        into_candle_core(self.forward_with_attention_plan(
            x,
            t,
            cap_feats,
            cap_mask,
            plan_from_budget(attention_scores_budget),
        ))
    }

    /// Request-scoped bounded forward. Only this path attaches a cancel flag; the raw-budget overload
    /// above remains the compatibility surface for tests and non-request-scoped correctness guards.
    pub fn forward_with_attention_plan(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<Tensor> {
        self.forward_with_memory(
            x,
            t,
            cap_feats,
            cap_mask,
            attention_plan,
            self.plain_forward_transformer_window(),
        )
    }

    /// Compatibility forwards do not carry an admitted transformer window. Resident storage can
    /// traverse its already-live trunk in one pass; streamed storage must retain the provider's
    /// bounded default rather than silently materializing every block at once.
    fn plain_forward_transformer_window(&self) -> usize {
        match &self.layers {
            TransformerLayers::Resident(_) => self.cfg.n_layers.max(1),
            TransformerLayers::Streamed { .. } => {
                crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW
            }
        }
    }

    /// Request-scoped forward with both the bounded-attention plan and the admitted transformer
    /// window. Resident models ignore `transformer_window`; streamed models drive the shared Candle
    /// block-window scheduler and materialize every block in a window before executing any of them.
    pub fn forward_with_memory(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
    ) -> candle_gen::Result<Tensor> {
        let prepared = self.prepare_conditioning(x, cap_feats, cap_mask, attention_plan)?;
        self.forward_prepared_with_memory(x, t, &prepared, attention_plan, transformer_window)
    }

    /// Materialize every geometry/caption-only tensor for one request. This is deliberately an
    /// explicit handle instead of a model cache: changing latent geometry, dtype, or device yields a
    /// new handle and concurrent requests cannot exchange RoPE tables.
    pub(crate) fn prepare_conditioning(
        &self,
        x: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
        attention_plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<PreparedConditioning> {
        #[cfg(test)]
        self.prepare_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (b, c, f, h, w) = x.dims5()?;
        let patch_size = self.cfg.all_patch_size[0];
        let f_patch_size = self.cfg.all_f_patch_size[0];
        let (_, orig_size) = patchify(x, patch_size, f_patch_size)?;
        let geometry = self.positioned_geometry(x, cap_feats, cap_mask)?;
        // One host read of the tiny `[B, L]` caption mask per prepared request (not per step or
        // attention call) decides the exact padding trim (SW-6130).
        let trim = caption_padding_trim(&cap_mask.to_dtype(DType::U8)?.to_vec2::<u8>()?);
        let (geometry, cap_feats) = match trim {
            Some(valid) => (
                self.trim_caption_geometry(geometry, valid)?,
                cap_feats.narrow(1, 0, valid)?,
            ),
            None => (geometry, cap_feats.clone()),
        };
        let cap = self.refine_caption(
            self.embed_caption(&cap_feats)?,
            trim.is_none().then_some(&geometry.caption.mask),
            &geometry.caption.cos,
            &geometry.caption.sin,
            self.execution.attention_plan(attention_plan),
        )?;
        let unified = self.join_geometry(&geometry)?;
        Ok(PreparedConditioning {
            geometry: (b, c, f, h, w),
            owner: self.preparation_owner.clone(),
            dtype: x.dtype(),
            device: x.device().location(),
            orig_size,
            img_seq_len: geometry.image.mask.dim(1)?,
            x_cos: geometry.image.cos,
            x_sin: geometry.image.sin,
            x_attn_mask: None,
            cap,
            nag: None,
            unified_cos: unified.cos,
            unified_sin: unified.sin,
            unified_attn_mask: trim.is_none().then_some(unified.mask),
        })
    }

    /// Prepare the ordinary CFG pair or join two independently refined captions for NAG. In
    /// the latter case the sampler receives exactly one handle and evaluates one denoiser.
    pub(crate) fn prepare_conditioning_pair(
        &self,
        latent: &Tensor,
        features: &Tensor,
        mask: &Tensor,
        negative: Option<&(Tensor, Tensor)>,
        nag: Option<&gen_core::NagConfig>,
        plan: AttentionPlan<'_>,
    ) -> candle_gen::Result<(PreparedConditioning, Option<PreparedConditioning>)> {
        let pos = self.prepare_conditioning(latent, features, mask, plan)?;
        let Some((neg_features, neg_mask)) = negative else {
            if nag.is_some() {
                return Err(candle_gen::CandleError::Msg(
                    "NAG negative conditioning is missing".into(),
                ));
            }
            return Ok((pos, None));
        };
        let neg = self.prepare_conditioning(latent, neg_features, neg_mask, plan)?;
        let Some(config) = nag else {
            return Ok((pos, Some(neg)));
        };
        // Both image streams originally start at padded_caption_len+1. Translate each branch's
        // whole coordinate frame along time to the later origin; all its relative RoPE positions
        // stay the same.
        let shift = NagTextShift::later_origin(features.dim(1)?, neg_features.dim(1)?);
        let pos = pos.bind_negative(neg, shift, config, &self.rope_embedder)?;
        Ok((pos, None))
    }

    #[cfg(test)]
    fn forward_prepared(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedConditioning,
    ) -> Result<Tensor> {
        self.forward_prepared_with_pag(x, t, prepared, None)
    }

    pub(crate) fn forward_prepared_with_pag(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedConditioning,
        pag: Option<crate::common::PagStepContext<'_>>,
    ) -> Result<Tensor> {
        into_candle_core(self.forward_prepared_with_memory_and_pag(
            x,
            t,
            prepared,
            default_attention_plan(),
            self.plain_forward_transformer_window(),
            pag,
        ))
    }

    #[cfg(test)]
    fn prepare_calls(&self) -> usize {
        self.prepare_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn forward_prepared_with_memory(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedConditioning,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
    ) -> candle_gen::Result<Tensor> {
        self.forward_prepared_with_memory_and_pag(
            x,
            t,
            prepared,
            attention_plan,
            transformer_window,
            None,
        )
    }

    pub(crate) fn forward_prepared_with_memory_and_pag(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedConditioning,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        pag: Option<crate::common::PagStepContext<'_>>,
    ) -> candle_gen::Result<Tensor> {
        if x.dims5()? != prepared.geometry
            || x.dtype() != prepared.dtype
            || x.device().location() != prepared.device
        {
            return Err(candle_gen::CandleError::Msg(
                "z-image: prepared conditioning geometry, dtype, or device does not match latent"
                    .into(),
            ));
        }
        if !Arc::ptr_eq(&prepared.owner, &self.preparation_owner) {
            return Err(candle_gen::CandleError::Msg(
                "z-image: prepared conditioning belongs to another DiT or adapter installation"
                    .into(),
            ));
        }
        let attention_plan = self.execution.attention_plan(attention_plan);
        let (x, adaln_input, _) = self.embed_image(x, t)?;
        let x = self.refine_image(
            x,
            prepared.x_attn_mask.as_ref(),
            &prepared.x_cos,
            &prepared.x_sin,
            &adaln_input,
            attention_plan,
            |_, hidden| Ok(hidden),
        )?;
        let unified = self.run_layers(
            Tensor::cat(&[&x, &prepared.cap], 1)?,
            prepared.unified_attn_mask.as_ref(),
            &prepared.unified_cos,
            &prepared.unified_sin,
            &adaln_input,
            attention_plan,
            transformer_window,
            prepared.nag.as_ref(),
            pag.map(|ctx| (ctx, prepared.img_seq_len)),
            |_, hidden| Ok(hidden),
        )?;
        Ok(self.output_velocity(
            &unified,
            &adaln_input,
            prepared.img_seq_len,
            prepared.orig_size,
        )?)
    }

    fn embed_image(
        &self,
        latent: &Tensor,
        t: &Tensor,
    ) -> Result<(Tensor, Tensor, (usize, usize, usize))> {
        let t_scaled = (t * self.cfg.t_scale)?;
        let adaln = __model_proof_output!(self.t_embedder.forward(&t_scaled))?;
        let (patches, orig_size) = patchify(
            latent,
            self.cfg.all_patch_size[0],
            self.cfg.all_f_patch_size[0],
        )?;
        let image = __model_proof_output!(self.x_embedder.forward(&patches))?;
        Ok((image, adaln, orig_size))
    }

    fn output_velocity(
        &self,
        unified: &Tensor,
        adaln: &Tensor,
        image_tokens: usize,
        orig_size: (usize, usize, usize),
    ) -> Result<Tensor> {
        let output = unified.narrow(1, 0, image_tokens)?;
        let output = __model_proof_output!(self.final_layer.forward(&output, adaln))?;
        unpatchify(
            &output,
            orig_size,
            self.cfg.all_patch_size[0],
            self.cfg.all_f_patch_size[0],
            self.cfg.in_channels,
        )
    }

    pub(crate) fn invalidate_prepared_conditioning(&mut self) {
        self.preparation_owner = Arc::new(());
    }

    #[cfg(test)]
    fn streamed_window_trace(&self) -> Vec<(usize, usize)> {
        candle_gen::lock_recover(&self.streamed_window_trace).clone()
    }

    /// The device the DiT weights live on — the forward-time residual factors are read on the CPU and
    /// moved here at install (else the residual matmul is a device mismatch). sc-11105.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Walk every adaptable projection, invoking `f(path, &mut AdaptLinear)` once each with the projection's
    /// canonical DiT dotted path — the same paths [`crate::adapters::classify_lora_key`] resolves a LoRA
    /// key to (the embedders, the per-block attention/feed-forward/adaLN projections across the three
    /// stacks, and the final layer). The additive installer
    /// ([`crate::adapters::install_additive`]) pushes a resolved LoRA/LoKr residual onto each matched
    /// projection so a user adapter applies on a packed q4/q8 tier with the base kept packed (sc-11105).
    pub(crate) fn visit_adaptable_for_install(
        &mut self,
        f: &mut dyn FnMut(&str, &mut AdaptLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        f("cap_embedder.1", &mut self.cap_embedder_linear)?;
        f("all_x_embedder.2-1", &mut self.x_embedder)?;
        self.t_embedder.visit_adaptable_mut("t_embedder", f)?;
        for (i, blk) in self.noise_refiner.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("noise_refiner.{i}"), f)?;
        }
        for (i, blk) in self.context_refiner.iter_mut().enumerate() {
            blk.visit_adaptable_mut(&format!("context_refiner.{i}"), f)?;
        }
        match &mut self.layers {
            TransformerLayers::Resident(layers) => {
                for (i, blk) in layers.iter_mut().enumerate() {
                    blk.visit_adaptable_mut(&format!("layers.{i}"), f)?;
                }
            }
            TransformerLayers::Streamed { weights, .. } => {
                for i in 0..self.cfg.n_layers {
                    let mut block = ZImageTransformerBlock::new_inference(
                        &self.cfg,
                        true,
                        weights.pp("layers").pp(i),
                    )?;
                    let visited = block.visit_adaptable_mut(&format!("layers.{i}"), f);
                    let synchronized = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(weights.device().clone()),
                    );
                    drop(block);
                    visited?;
                    synchronized?;
                }
            }
        }
        self.final_layer
            .visit_adaptable_mut("all_final_layer.2-1", f)?;
        Ok(())
    }

    pub(crate) fn retain_streamed_adapter_plan(&mut self, plan: crate::adapters::AdditivePlan) {
        if let TransformerLayers::Streamed { adapters, .. } = &mut self.layers {
            *adapters = Some(plan);
        }
    }
}

impl ZImageTransformer2DModel {
    /// The **pre-main** forward (DiT phases 1–10): timestep embed, patchify + embed the image, embed
    /// the caption, run the noise + context refiners, and concatenate `[image, text]` into the unified
    /// hidden state fed to the main layers. Returns `(unified, ctx)` where `ctx` ([`MainContext`]) holds
    /// the constant RoPE/mask/AdaLN tensors the main layers + final layer consume.
    ///
    /// The trainer's gradient-checkpointing path runs this **retained** (its graph kept live), so the
    /// refiner + embedder adapter `Var`s train through ordinary autograd; only the main `layers` stack
    /// is checkpointed (see [`crate::training`]).
    pub fn forward_pre_main(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
    ) -> Result<(Tensor, MainContext)> {
        let (b, _c, f, h, w) = x.dims5()?;
        let geometry =
            match self
                .training_geometry
                .get(&(b, f, h, w, cap_feats.id(), cap_mask.id()))
            {
                Some(geometry) => {
                    candle_gen::train::profile::cohort_reuse(
                        "zimage:exact-geometry-mask-storage-hit",
                    );
                    geometry.clone()
                }
                None => self.build_geometry(x, cap_feats, cap_mask)?,
            };
        let (x, adaln_input, orig_size) = self.embed_image(x, t)?;
        let img_seq_len = x.dim(1)?;

        // Only the frozen caption embedder can be reused. Every adaptable refiner
        // below is evaluated on each update and remains in the prelude autograd graph.
        let cap = if self
            .training_captions
            .iter()
            .any(|(id, _, _)| *id == cap_feats.id())
        {
            cap_feats.clone()
        } else {
            self.embed_caption(cap_feats)?
        };

        let plan = default_attention_plan();
        let x = into_candle_core(self.refine_image(
            x,
            Some(&geometry.image.mask),
            &geometry.image.cos,
            &geometry.image.sin,
            &adaln_input,
            plan,
            |_, hidden| Ok(hidden),
        ))?;
        let cap = into_candle_core(self.refine_caption(
            cap,
            Some(&geometry.caption.mask),
            &geometry.caption.cos,
            &geometry.caption.sin,
            plan,
        ))?;

        // 9. Concatenate [image, text]
        let unified = Tensor::cat(&[&x, &cap], 1)?;

        Ok((
            unified,
            MainContext {
                adaln_input,
                unified_cos: geometry.unified.cos,
                unified_sin: geometry.unified.sin,
                unified_attn_mask: geometry.unified.mask,
                img_seq_len,
                orig_size,
            },
        ))
    }

    /// One [`Segment`] per **main** transformer layer (DiT phase 11), each mapping `[unified] →
    /// [unified]` using `ctx`'s constant RoPE/mask/AdaLN tensors. This is the Z-Image analog of the
    /// SDXL UNet's `block_segments`: the bulk of the activation working set, fed to
    /// [`checkpointed_backward`](candle_gen::train::gradient_checkpoint::checkpointed_backward) so each
    /// layer is recomputed in the backward instead of retaining all of their activations at once. The
    /// trainer appends a final `[unified] → [loss]` segment (the [`velocity_out`](Self::velocity_out)
    /// head + the flow-match regression).
    pub fn main_layer_segments<'a>(&'a self, ctx: &'a MainContext) -> Vec<Segment<'a>> {
        self.resident_layers()
            .iter()
            .map(|layer| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    Ok(vec![layer.forward(
                        &st[0],
                        Some(&ctx.unified_attn_mask),
                        &ctx.unified_cos,
                        &ctx.unified_sin,
                        Some(&ctx.adaln_input),
                    )?])
                })
            })
            .collect()
    }

    /// 1-block-window streamed variant of [`Self::main_layer_segments`] (`SW-7433`).
    pub(crate) fn main_layer_segments_windowed<'a>(
        &'a self,
        ctx: &'a MainContext,
        window: &'a candle_gen::train::block_swap::HostBlockWindow<'a, ZImageTransformerBlock>,
    ) -> Vec<Segment<'a>> {
        (0..self.resident_layers().len())
            .map(|i| -> Segment<'a> {
                Box::new(move |st: &[Tensor]| {
                    let layer = window
                        .stage_block(i)
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![layer.forward(
                        &st[0],
                        Some(&ctx.unified_attn_mask),
                        &ctx.unified_cos,
                        &ctx.unified_sin,
                        Some(&ctx.adaln_input),
                    )?])
                })
            })
            .collect()
    }

    /// Resident frozen trunk bytes outside main `layers` (embedders, refiners, final layer,
    /// `SW-7433`).
    pub(crate) fn trunk_weight_bytes(&self) -> u64 {
        use candle_gen::train::block_swap::{rms_norm_bytes, SwappableBlock};
        let nr: u64 = self
            .noise_refiner
            .iter()
            .map(SwappableBlock::base_weight_bytes)
            .sum();
        let cr: u64 = self
            .context_refiner
            .iter()
            .map(SwappableBlock::base_weight_bytes)
            .sum();
        self.t_embedder.linear1.base_weight_bytes()
            + self.t_embedder.linear2.base_weight_bytes()
            + rms_norm_bytes(&self.cap_embedder_norm)
            + self.cap_embedder_linear.base_weight_bytes()
            + self.x_embedder.base_weight_bytes()
            + self.final_layer.linear.base_weight_bytes()
            + self.final_layer.adaln_silu.base_weight_bytes()
            + nr
            + cr
    }

    /// Plan training block residency (`Resident` vs `Streamed1Block`, `SW-7433`).
    pub(crate) fn plan_block_residency(
        &self,
        cfg: &gen_core::TrainingConfig,
        budget_bytes: Option<u64>,
    ) -> candle_gen::Result<gen_core_train::block_residency::TrainerBlockResidencyPlan> {
        candle_gen::train::block_swap::plan_swappable_blocks(
            self.resident_layers(),
            cfg,
            self.trunk_weight_bytes(),
            0,
            budget_bytes,
        )
    }

    /// Offload frozen main-layer base weights to CPU host memory while keeping installed
    /// trainable adapter `Var`s resident on `device` (`SW-7433`).
    pub(crate) fn offload_blocks_for_training(
        &mut self,
        device: &Device,
    ) -> candle_gen::Result<usize> {
        let layers = match &mut self.layers {
            TransformerLayers::Resident(layers) => layers,
            TransformerLayers::Streamed { .. } => {
                return Err(candle_gen::CandleError::Msg(
                    "z-image streamed layers cannot be offloaded for training".into(),
                ));
            }
        };
        let count = layers.len();
        let _moved = candle_gen::train::block_swap::offload_blocks_to_host(layers)?;
        self.block_swap_device = Some(device.clone());
        Ok(count)
    }

    /// Whether main layers are host-offloaded for 1-block-window streaming (`SW-7433`).
    pub(crate) fn is_block_swapped(&self) -> bool {
        self.block_swap_device.is_some()
    }

    /// Number of resident/offloaded main transformer layers (`SW-7433`).
    #[cfg(test)]
    pub(crate) fn main_layer_count(&self) -> usize {
        self.resident_layers().len()
    }

    /// Per-layer frozen base weight bytes (`SW-7433`).
    #[cfg(test)]
    pub(crate) fn main_layer_weight_bytes(&self) -> Vec<u64> {
        use candle_gen::train::block_swap::SwappableBlock;
        self.resident_layers()
            .iter()
            .map(SwappableBlock::base_weight_bytes)
            .collect()
    }

    /// Build a 1-block-window host stager targeting `device` (`SW-7433`).
    pub(crate) fn host_block_window<'a>(
        &'a self,
        device: &Device,
    ) -> candle_gen::train::block_swap::HostBlockWindow<'a, ZImageTransformerBlock> {
        let target = self.block_swap_device.as_ref().unwrap_or(device);
        let residency = if self.block_swap_device.is_some() {
            gen_core_train::block_residency::ResolvedBlockResidency::Streamed1Block
        } else {
            gen_core_train::block_residency::ResolvedBlockResidency::Resident
        };
        candle_gen::train::block_swap::HostBlockWindow::new(
            self.resident_layers(),
            target.clone(),
            residency,
        )
    }

    /// Preview forward pass staging 1 main layer at a time while host-offloaded (`SW-7433`).
    pub(crate) fn forward_windowed(
        &self,
        latents: &Tensor,
        timestep: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
    ) -> candle_gen::Result<Tensor> {
        let (mut unified, ctx) = self.forward_pre_main(latents, timestep, cap_feats, cap_mask)?;
        let window = self.host_block_window(latents.device());
        for i in 0..self.resident_layers().len() {
            let layer = window.stage_block(i)?;
            unified = layer.forward(
                &unified,
                Some(&ctx.unified_attn_mask),
                &ctx.unified_cos,
                &ctx.unified_sin,
                Some(&ctx.adaln_input),
            )?;
        }
        Ok(self.velocity_out(&unified, &ctx)?)
    }

    /// The **post-main** head (DiT phases 12–13): take the image-token portion of the unified hidden
    /// state, apply the final AdaLN layer, and unpatchify back to the raw velocity `(B, C, F, H, W)`.
    /// `unified_final` is the output of the last main layer; `ctx` is the [`MainContext`] from
    /// [`forward_pre_main`](Self::forward_pre_main).
    pub fn velocity_out(&self, unified_final: &Tensor, ctx: &MainContext) -> Result<Tensor> {
        self.output_velocity(
            unified_final,
            &ctx.adaln_input,
            ctx.img_seq_len,
            ctx.orig_size,
        )
    }

    fn resident_layers(&self) -> &[ZImageTransformerBlock] {
        match &self.layers {
            TransformerLayers::Resident(layers) => layers,
            TransformerLayers::Streamed { .. } => unreachable!("training requires resident layers"),
        }
    }
}

impl ZImageTransformer2DModel {
    /// Every block projection a frozen training adapter can reach (sc-25213), across the noise
    /// refiner, context refiner and main stacks — a superset of the trainable [`LoraHost`] walk,
    /// which stays the attention projections only.
    pub(crate) fn visit_block_linears(&self, f: &mut dyn FnMut(&LoraLinear)) {
        for blk in self
            .noise_refiner
            .iter()
            .chain(self.context_refiner.iter())
            .chain(self.resident_layers())
        {
            blk.visit_linears(f);
        }
    }

    /// [`visit_block_linears`](Self::visit_block_linears), mutably.
    pub(crate) fn visit_block_linears_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        let TransformerLayers::Resident(layers) = &mut self.layers else {
            return Err(candle_gen::CandleError::Msg(
                "z-image training requires resident layers".into(),
            ));
        };
        for blk in self
            .noise_refiner
            .iter_mut()
            .chain(self.context_refiner.iter_mut())
            .chain(layers.iter_mut())
        {
            blk.visit_linears_mut(f)?;
        }
        Ok(())
    }
}

impl LoraHost for ZImageTransformer2DModel {
    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        let TransformerLayers::Resident(layers) = &mut self.layers else {
            return Err(candle_gen::CandleError::Msg(
                "z-image training requires resident layers".into(),
            ));
        };
        for blk in self
            .noise_refiner
            .iter_mut()
            .chain(self.context_refiner.iter_mut())
            .chain(layers.iter_mut())
        {
            blk.visit_lora_mut(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod parity_tests {
    //! Pin the vendored DiT to the stock candle-transformers DiT: built from the *same*
    //! `VarMap`-backed weights with no adapter installed, the two must produce bit-identical forward
    //! output. The regression guard that the vendoring (the `LoraLinear` swap + composable softmax)
    //! changed nothing numerically.
    use super::*;
    use candle_core::{Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::z_image::preprocess::prepare_inputs;
    use candle_transformers::models::z_image::transformer::{
        Config, ZImageTransformer2DModel as StockModel,
    };

    /// A tiny Z-Image-shaped config: `head_dim` is locked to 128 by `axes_dims=[32,48,48]` (the RoPE
    /// half-dims `16+24+24=64=head_dim/2`), so a single head at `dim=128` is the smallest valid DiT.
    /// 2 main layers + 1 refiner each exercises every vendored path cheaply on CPU.
    fn tiny_cfg() -> Config {
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 128; // head_dim = 128/1 = 128 (axes_dims sum)
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        cfg.use_accelerated_attn = false; // force the math/basic path on the stock side
        cfg
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_dit_matches_stock_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // The vendored model is built first, populating the VarMap with random weights; the stock
        // model then reads the SAME parameters (identical names/shapes), so any output difference is
        // a forward-logic difference, not a weight difference.
        let vendored = ZImageTransformer2DModel::new(&cfg, vb.clone()).unwrap();
        let stock = StockModel::new(&cfg, vb).unwrap();

        // latent (1, 16, 4, 4) -> patchified 2x2 = 4 image tokens; tiny caption of 3 tokens.
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();

        let y_v = __model_proof_output!(vendored.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();
        let y_s = __model_proof_output!(stock.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();

        assert_eq!(y_v.dims(), y_s.dims());
        let diff = (y_v - y_s)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "vendored DiT diverged from stock by {diff}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::parity_tests::vendored_dit_matches_stock_forward");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_dense_conditioning_is_reused_by_actual_forwards_and_rejects_stale_keys() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let model =
            ZImageTransformer2DModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let inputs = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let mut prepared = model
            .prepare_conditioning(
                &inputs.latents,
                &inputs.cap_feats,
                &inputs.cap_mask,
                default_attention_plan(),
            )
            .unwrap();
        assert_eq!(model.prepare_calls(), 1);
        let first = model
            .forward_prepared(&inputs.latents, &t, &prepared)
            .unwrap();
        let second = model
            .forward_prepared(&inputs.latents, &t, &prepared)
            .unwrap();
        assert_eq!(
            first.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            second.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        assert_eq!(
            model.prepare_calls(),
            1,
            "actual forwards must not reconstruct request conditioning"
        );
        // The image has four real rows. The negative crosses the 32-token padding boundary;
        // the two captions therefore need different temporal coordinate translations.
        let nag = gen_core::NagConfig {
            negative_prompt: "negative".into(),
            ..Default::default()
        };
        let negative = Tensor::randn(0f32, 1f32, (35, cfg.cap_feat_dim), &dev).unwrap();
        let negative = prepare_inputs(&latent, &[negative], &dev).unwrap();
        assert_ne!(
            inputs.cap_feats.dim(1).unwrap(),
            negative.cap_feats.dim(1).unwrap()
        );
        let (guided, cfg_branch) = model
            .prepare_conditioning_pair(
                &inputs.latents,
                &inputs.cap_feats,
                &inputs.cap_mask,
                Some(&(negative.cap_feats, negative.cap_mask)),
                Some(&nag),
                default_attention_plan(),
            )
            .unwrap();
        assert!(cfg_branch.is_none());
        let guided_values = model
            .forward_prepared(&inputs.latents, &t, &guided)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(guided_values.iter().all(|v| v.is_finite()));
        let ordinary_values = first.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(guided_values
            .iter()
            .zip(&ordinary_values)
            .any(|(a, b)| (a - b).abs() > 1e-6));
        // Equal attention branches give zero direction even through the fused main stack.
        let (identical, _) = model
            .prepare_conditioning_pair(
                &inputs.latents,
                &inputs.cap_feats,
                &inputs.cap_mask,
                Some(&(inputs.cap_feats.clone(), inputs.cap_mask.clone())),
                Some(&nag),
                default_attention_plan(),
            )
            .unwrap();
        let values = model
            .forward_prepared(&inputs.latents, &t, &identical)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(values
            .iter()
            .zip(&ordinary_values)
            .all(|(a, b)| (a - b).abs() < 1e-4));
        let stale = Tensor::zeros((1, cfg.in_channels, 1, 6, 4), DType::F32, &dev).unwrap();
        assert!(model.forward_prepared(&stale, &t, &prepared).is_err());
        let wrong_dtype = inputs.latents.to_dtype(DType::F64).unwrap();
        assert!(model.forward_prepared(&wrong_dtype, &t, &prepared).is_err());
        prepared.device = candle_core::DeviceLocation::Metal { gpu_id: 5 };
        assert!(model
            .forward_prepared(&inputs.latents, &t, &prepared)
            .is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::parity_tests::prepared_dense_conditioning_is_reused_by_actual_forwards_and_rejects_stale_keys");
    }

    /// The [`LoraHost`] walk reaches exactly `4 × (n_refiner·2 + n_layers)` projections — the four
    /// attention `LoraLinear`s in every noise-refiner, context-refiner, and main block.
    #[test]
    fn lora_host_visits_every_attention_projection() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let mut model = ZImageTransformer2DModel::new(&cfg, vb).unwrap();
        let mut paths: Vec<String> = Vec::new();
        model
            .visit_lora_mut(&mut |lin| {
                paths.push(lin.path().to_string());
                Ok(())
            })
            .unwrap();
        let expected = 4 * (cfg.n_refiner_layers * 2 + cfg.n_layers);
        assert_eq!(paths.len(), expected);
        // Every default target suffix resolves against at least one visited path.
        for suffix in Z_IMAGE_ATTN_TARGETS {
            assert!(
                paths
                    .iter()
                    .any(|p| p == suffix || p.ends_with(&format!(".{suffix}"))),
                "no visited projection matched suffix {suffix}"
            );
        }
        // Layer-0 main-block attention paths are present and correctly named.
        assert!(paths.contains(&"layers.0.attention.to_q".to_string()));
        assert!(paths.contains(&"layers.0.attention.to_out.0".to_string()));
    }
}

#[cfg(test)]
mod inference_tests {
    //! Pin the vendored DENSE path to the stock candle-transformers DiT: built from the *same*
    //! `VarMap`-backed weights (no `.scales`, so every `QLinear` takes the dense arm), the two must
    //! produce bit-identical forward output — the guard that the packed-seam vendoring changed nothing
    //! numerically on a dense tier. It uses the same checkpoint names as the pinned reference model.
    use super::*;
    use candle_gen::candle_core::safetensors::MmapedSafetensors;
    use candle_gen::candle_core::{Device, Tensor};
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_gen::quant::{pack_mlx_affine, PackedConfig};
    use candle_transformers::models::z_image::preprocess::prepare_inputs;
    use candle_transformers::models::z_image::transformer::{
        Config, ZImageTransformer2DModel as StockModel,
    };
    use std::collections::HashMap;

    /// A tiny Z-Image-shaped config (`head_dim` locked to 128 by `axes_dims=[32,48,48]`): a single head
    /// at `dim=128`, 2 main layers + 1 refiner each — exercises every vendored path cheaply on CPU.
    fn tiny_cfg() -> Config {
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        cfg.set_use_accelerated_attn(false);
        cfg
    }

    /// Owns its component directory outright. The hand-written `Drop` this replaces skipped a
    /// panicking test and drew its name from a recyclable PID; the guard does neither.
    struct SidecarFixture(tempfile::TempDir);

    impl SidecarFixture {
        fn new(bits: usize) -> Self {
            Self(
                tempfile::Builder::new()
                    .prefix(&format!("z-image-sc16510-sidecar-{bits}-"))
                    .tempdir()
                    .unwrap(),
            )
        }

        fn path(&self) -> &std::path::Path {
            self.0.path()
        }
    }

    fn assert_streamed_projection_uses_byte_exact_sidecar(bits: usize) -> Result<()> {
        let fixture = SidecarFixture::new(bits);
        let values: Vec<f32> = (0..4 * 64)
            .map(|i| ((i * 17 + i / 11) % 47) as f32 / 13.0 - 1.0)
            .collect();
        let dense = Tensor::from_vec(values, (4, 64), &Device::Cpu)?;
        let (weight, scales, biases) = pack_mlx_affine(&dense, bits, 64)?;
        let bias = Tensor::from_vec(vec![0.25f32, -0.5, 0.75, -1.0], 4, &Device::Cpu)?;
        let source_path = fixture.path().join("model.safetensors");
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([
                ("layers.0.attention.to_q.weight".to_owned(), weight),
                ("layers.0.attention.to_q.scales".to_owned(), scales),
                ("layers.0.attention.to_q.biases".to_owned(), biases),
                ("layers.0.attention.to_q.bias".to_owned(), bias),
            ]),
            &source_path,
        )?;
        // SAFETY: immutable fixture files live for the duration of the mapping.
        let source = unsafe { MmapedSafetensors::new(&source_path)? };
        let sidecars = PackedWeightSidecars::prepare_prefix_cancelable(
            &source,
            fixture.path(),
            PackedConfig {
                bits: bits as i32,
                group_size: 64,
            },
            &Device::Cpu,
            &candle_gen::gen_core::CancelFlag::default(),
            "layers.",
        )?;
        assert_eq!(sidecars.created_count(), 1);
        let vb = VarBuilder::from_backend(Box::new(source), DType::F32, Device::Cpu)
            .pp("layers")
            .pp(0)
            .pp("attention");
        let old = AdaptLinear::linear_detect(64, 4, &vb, "to_q", true)?;
        let missing =
            streamed_linear_detect(64, 4, &vb, "to_q", true, &sidecars, "layers.1.attention")
                .expect_err("a packed streamed projection must not fall back to source conversion");
        assert!(missing
            .to_string()
            .contains("no prepared device-format sidecar"));
        let prepared =
            streamed_linear_detect(64, 4, &vb, "to_q", true, &sidecars, "layers.0.attention")?;
        let input = Tensor::randn(0f32, 1f32, (3, 64), &Device::Cpu)?;
        let old_output = old.forward(&input)?;
        let prepared_output = prepared.forward(&input)?;
        assert_eq!(
            old_output.to_vec2::<f32>()?,
            prepared_output.to_vec2::<f32>()?,
            "q{bits} sidecar path changed the packed projection output"
        );
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_q4_projection_uses_byte_exact_device_format_sidecar() -> Result<()> {
        __model_proof_inspect!(
            assert_streamed_projection_uses_byte_exact_sidecar(4),
            |_| {
                println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::streamed_q4_projection_uses_byte_exact_device_format_sidecar");
            }
        )
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_q8_projection_uses_byte_exact_device_format_sidecar() -> Result<()> {
        __model_proof_inspect!(
            assert_streamed_projection_uses_byte_exact_sidecar(8),
            |_| {
                println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::streamed_q8_projection_uses_byte_exact_device_format_sidecar");
            }
        )
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_dense_dit_matches_stock_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // The vendored model is built first, populating the VarMap with random weights; the stock model
        // then reads the SAME parameters (identical names/shapes), so any output difference is a
        // forward-logic difference. No `.scales` present, so every QLinear is `Dense`.
        let vendored = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let stock = StockModel::new(&cfg, vb).unwrap();

        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();

        let y_v = __model_proof_output!(vendored.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();
        let y_s = __model_proof_output!(stock.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();

        assert_eq!(y_v.dims(), y_s.dims());
        let diff = (y_v - y_s)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-5,
            "vendored dense DiT diverged from stock by {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::vendored_dense_dit_matches_stock_forward");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_conditioning_reuses_actual_forward_tables_and_rejects_stale_geometry() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let model = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 1, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (1, 3usize, cfg.cap_feat_dim), &dev).unwrap();
        let mask = Tensor::ones((1, 3), DType::U8, &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], 1, &dev).unwrap();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(1 << 20, false));
        let mut prepared = model
            .prepare_conditioning(&latent, &cap, &mask, plan)
            .unwrap();
        assert_eq!(model.prepare_calls(), 1);
        let a = model
            .forward_prepared_with_memory(&latent, &t, &prepared, plan, cfg.n_layers)
            .unwrap();
        let b = model
            .forward_prepared_with_memory(&latent, &t, &prepared, plan, cfg.n_layers)
            .unwrap();
        let diff = (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff <= f32::EPSILON, "prepared forwards diverged by {diff}");
        assert_eq!(
            model.prepare_calls(),
            1,
            "actual packed forwards must not reconstruct request conditioning"
        );
        let stale = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 1, 6, 4), &dev).unwrap();
        assert!(model
            .forward_prepared_with_memory(&stale, &t, &prepared, plan, cfg.n_layers)
            .is_err());
        let wrong_dtype = latent.to_dtype(DType::F64).unwrap();
        assert!(model
            .forward_prepared_with_memory(&wrong_dtype, &t, &prepared, plan, cfg.n_layers)
            .is_err());
        let another_model = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let err = another_model
            .forward_prepared_with_memory(&latent, &t, &prepared, plan, cfg.n_layers)
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("prepared conditioning belongs to another DiT"));
        prepared.device = candle_gen::candle_core::DeviceLocation::Cuda { gpu_id: 9 };
        assert!(model
            .forward_prepared_with_memory(&latent, &t, &prepared, plan, cfg.n_layers)
            .is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::prepared_conditioning_reuses_actual_forward_tables_and_rejects_stale_geometry");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn attention_query_chunking_matches_the_unbounded_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = ZImageTransformer2DModel::new_inference(&cfg, vb).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();

        let full = __model_proof_output!(model.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();
        let chunked = model
            .forward_with_attention_budget(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                2,
            )
            .unwrap();
        let diff = (full - chunked)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-5,
            "query-chunked attention changed the DiT output by {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::attention_query_chunking_matches_the_unbounded_forward");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_windows_match_resident_forward_including_ragged_tail() {
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.n_layers = 3;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // Populate one immutable host-backed source, then build the streamed front/refiner shell from
        // that same source. Two forces a 2+1 ragged tail; the larger published candidates exercise
        // the all-covering window without changing the contract's production range.
        let resident = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let expected = __model_proof_output!(resident.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();

        for window in [1, 2, 4, 8, 15, 30] {
            let streamed = ZImageTransformer2DModel::new_block_streamed(&cfg, vb.clone()).unwrap();
            let actual = streamed
                .forward_with_memory(
                    &prepared.latents,
                    &t,
                    &prepared.cap_feats,
                    &prepared.cap_mask,
                    plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                    window,
                )
                .unwrap();
            let diff = (expected.clone() - actual)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                diff < 1e-5,
                "streamed window {window} changed the DiT output by {diff}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::streamed_windows_match_resident_forward_including_ragged_tail");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streamed_window_rejects_zero_and_preserves_typed_cancellation() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // Populate all layer tensors once; the streamed model retains only the source view.
        let _resident = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let streamed = ZImageTransformer2DModel::new_block_streamed(&cfg, vb).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();

        let zero = streamed
            .forward_with_memory(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                plan_from_budget(candle_gen::ATTN_SCORES_BUDGET),
                0,
            )
            .expect_err("a zero-width transformer window must be rejected");
        assert!(zero.to_string().contains("window"));

        let cancel = candle_gen::gen_core::CancelFlag::default();
        cancel.cancel();
        let plan = plan_from_budget(candle_gen::ATTN_SCORES_BUDGET).with_cancel(&cancel);
        let canceled = streamed
            .forward_with_memory(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                plan,
                1,
            )
            .expect_err("a canceled streamed request must stop before producing output");
        assert!(matches!(canceled, candle_gen::CandleError::Canceled));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::streamed_window_rejects_zero_and_preserves_typed_cancellation");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn plain_forward_drives_streamed_storage_through_bounded_windows() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        assert!(
            cfg.n_layers > crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW,
            "the fixture must distinguish the bounded default from full-trunk residency"
        );
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let resident = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let streamed = ZImageTransformer2DModel::new_block_streamed(&cfg, vb).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let plan = plan_from_budget(candle_gen::ATTN_SCORES_BUDGET);

        let resident_output = resident
            .forward_with_attention_plan(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                plan,
            )
            .unwrap();
        let streamed_output = streamed
            .forward_with_attention_plan(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                plan,
            )
            .unwrap();
        let diff = (&resident_output - &streamed_output)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "storage choice changed the output by {diff}");
        assert!(
            resident.streamed_window_trace().is_empty(),
            "resident storage must preserve its direct traversal"
        );
        assert_eq!(
            streamed.streamed_window_trace(),
            vec![(0, 1), (1, 2)],
            "the actual plain-forward wiring must schedule the streamed trunk one bounded window \
             at a time"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::plain_forward_drives_streamed_storage_through_bounded_windows");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn constrained_request_cancel_stops_inside_the_packed_dit_as_typed_canceled() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = ZImageTransformer2DModel::new_inference(&cfg, vb).unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();

        let request = candle_gen::gen_core::GenerationRequest::default();
        request.cancel.cancel();
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(2, false))
            .with_cancel(&request.cancel);
        let error = model
            .forward_with_attention_plan(
                &prepared.latents,
                &t,
                &prepared.cap_feats,
                &prepared.cap_mask,
                plan,
            )
            .expect_err("a canceled constrained request must not complete the DiT forward");
        assert!(matches!(error, candle_gen::CandleError::Canceled));
        let contract_error: candle_gen::gen_core::Error = error.into();
        assert!(matches!(
            contract_error,
            candle_gen::gen_core::Error::Canceled
        ));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::constrained_request_cancel_stops_inside_the_packed_dit_as_typed_canceled");
    }

    /// **Additive install on the vendored DiT (sc-11105).** A bare-dotted LoRA over two real `layers.0`
    /// attention projections installs as forward-time residuals: the report counts both, the DiT forward
    /// shifts vs the un-adapted model, and no target is left unresolved — proving the visitor's canonical
    /// paths line up with `adapters::classify_lora_key` (a path mismatch would apply nothing and error).
    /// This exercises the packed-tier install wiring end-to-end on a dense-base fixture; the base-agnostic
    /// additive path is byte-equal on a packed base (the stays-packed / exact-residual property is proven
    /// at the `candle_gen::quant::AdaptLinear` unit level).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn install_additive_lora_on_vendored_dit_applies_and_shifts() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use std::collections::HashMap as Map;
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // Two DiTs from the SAME params: one baseline, one adapted.
        let base = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let mut adapted = ZImageTransformer2DModel::new_inference(&cfg, vb).unwrap();

        // A LoRA over layers.0 `to_q` + `to_v` (both [dim, dim] at this tiny cfg), bare-dotted.
        let (out_dim, in_dim, rank) = (cfg.dim, cfg.dim, 2usize);
        let mut map: Map<String, Tensor> = Map::new();
        for proj in ["to_q", "to_v"] {
            let path = format!("layers.0.attention.{proj}");
            map.insert(
                format!("{path}.lora_A.weight"),
                Tensor::randn(0f32, 0.5f32, (rank, in_dim), &dev).unwrap(),
            );
            map.insert(
                format!("{path}.lora_B.weight"),
                Tensor::randn(0f32, 0.5f32, (out_dim, rank), &dev).unwrap(),
            );
        }
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().join("sc11105_install.safetensors");
        candle_gen::candle_core::safetensors::save(&map, &tmp).unwrap();
        let report = crate::adapters::install_additive(
            &mut adapted,
            &[AdapterSpec::new(tmp.clone(), 1.0, AdapterKind::Lora)],
        )
        .unwrap();
        assert_eq!(report.applied, 2, "both to_q + to_v residuals installed");
        assert!(
            report.skipped_targets.is_empty(),
            "no unresolved targets (visitor paths match classify)"
        );

        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3usize, cfg.cap_feat_dim), &dev).unwrap();
        let prepared = prepare_inputs(&latent, std::slice::from_ref(&cap), &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let y_base = __model_proof_output!(base.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();
        let y_adapt = __model_proof_output!(adapted.forward(
            &prepared.latents,
            &t,
            &prepared.cap_feats,
            &prepared.cap_mask,
        ))
        .unwrap();
        let shift = (y_adapt - y_base)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            shift > 1e-4,
            "additive LoRA did not shift the DiT forward ({shift})"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::inference_tests::install_additive_lora_on_vendored_dit_applies_and_shifts");
    }

    /// [`crate::adapters::install_additive`] rejects an off-surface LoRA (no DiT target matched) and a
    /// LoHa adapter (no allocation-free structured form on a packed tier) — the loud guards that keep a
    /// misconfigured adapter from silently rendering unadapted on the packed tier (sc-11105).
    #[test]
    fn install_additive_rejects_off_surface_and_loha() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        use std::collections::HashMap as Map;
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

        // Off-surface: a nonexistent block → no target matched → err.
        let mut dit = ZImageTransformer2DModel::new_inference(&cfg, vb.clone()).unwrap();
        let mut off: Map<String, Tensor> = Map::new();
        off.insert(
            "layers.99.attention.to_q.lora_A.weight".into(),
            Tensor::zeros((2, cfg.dim), DType::F32, &dev).unwrap(),
        );
        off.insert(
            "layers.99.attention.to_q.lora_B.weight".into(),
            Tensor::zeros((cfg.dim, 2), DType::F32, &dev).unwrap(),
        );
        let tmp1_tmp = tempfile::tempdir().unwrap();
        let tmp1 = tmp1_tmp.path().join("sc11105_off.safetensors");
        candle_gen::candle_core::safetensors::save(&off, &tmp1).unwrap();
        let r = crate::adapters::install_additive(
            &mut dit,
            &[AdapterSpec::new(tmp1.clone(), 1.0, AdapterKind::Lora)],
        );
        std::fs::remove_file(&tmp1).ok();
        assert!(
            r.is_err(),
            "an off-surface LoRA must error (no target matched)"
        );

        // LoHa: `hada_*` keys → rejected with a pointer to the dense tier.
        let mut dit2 = ZImageTransformer2DModel::new_inference(&cfg, vb).unwrap();
        let mut loha: Map<String, Tensor> = Map::new();
        let path = "layers.0.attention.to_q";
        for k in ["hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"] {
            loha.insert(
                format!("{path}.{k}"),
                Tensor::zeros((cfg.dim, 1), DType::F32, &dev).unwrap(),
            );
        }
        let tmp2_tmp = tempfile::tempdir().unwrap();
        let tmp2 = tmp2_tmp.path().join("sc11105_loha.safetensors");
        candle_gen::candle_core::safetensors::save(&loha, &tmp2).unwrap();
        let r2 = crate::adapters::install_additive(
            &mut dit2,
            &[AdapterSpec::new(tmp2.clone(), 1.0, AdapterKind::Lora)],
        );
        std::fs::remove_file(&tmp2).ok();
        assert!(
            r2.is_err(),
            "a LoHa adapter must be rejected on the packed additive path"
        );
    }
}

#[cfg(test)]
mod nag_tests {
    use super::*;

    const IMAGES: usize = 4;

    /// One branch as `prepare_conditioning` returns it, without the caption refiner: caption rows
    /// are filled with `fill`, and `padded` places the image.
    fn prepared(
        rope: &RopeEmbedder,
        rows: usize,
        padded: usize,
        fill: f32,
        mask: Option<&[u8]>,
    ) -> PreparedConditioning {
        let dev = Device::Cpu;
        let image = create_coordinate_grid((1, 2, 2), (padded + 1, 0, 0), &dev).unwrap();
        let caption = create_coordinate_grid((rows, 1, 1), (1, 0, 0), &dev).unwrap();
        let (cos, sin) = rope
            .forward(&Tensor::cat(&[image, caption], 0).unwrap())
            .unwrap();
        let unified_attn_mask = mask.map(|mask| {
            let mask = [&[1u8; IMAGES][..], mask].concat();
            Tensor::from_vec(mask, (1, IMAGES + rows), &dev).unwrap()
        });
        PreparedConditioning {
            geometry: (1, 16, 1, 4, 4),
            owner: Arc::new(()),
            dtype: DType::F32,
            device: dev.location(),
            orig_size: (1, 4, 4),
            img_seq_len: IMAGES,
            x_cos: cos.narrow(0, 0, IMAGES).unwrap(),
            x_sin: sin.narrow(0, 0, IMAGES).unwrap(),
            x_attn_mask: None,
            cap: Tensor::full(fill, (1, rows, 3), &dev).unwrap(),
            nag: None,
            unified_cos: cos,
            unified_sin: sin,
            unified_attn_mask,
        }
    }

    fn config() -> gen_core::NagConfig {
        gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn rope() -> RopeEmbedder {
        let cfg = Config::z_image_turbo();
        RopeEmbedder::new(
            cfg.rope_theta,
            cfg.axes_dims.clone(),
            cfg.axes_lens.clone(),
            &Device::Cpu,
            DType::F32,
        )
        .unwrap()
    }

    fn values(x: &Tensor) -> Vec<f32> {
        let x = x.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        x.to_vec1::<f32>().unwrap()
    }

    #[test]
    fn nag_layout_labels_caption_branches() {
        let rope = rope();
        for (pos, neg) in [((3, 32), (35, 64)), ((35, 64), (3, 32)), ((5, 32), (7, 32))] {
            let positive = prepared(&rope, pos.0, pos.1, 1.0, None);
            let negative = prepared(&rope, neg.0, neg.1, 9.0, None);
            let shift = NagTextShift::later_origin(pos.1, neg.1);
            let joint = positive
                .bind_negative(negative, shift, &config(), &rope)
                .unwrap();
            let expected = NagLayout::joint([
                NagSpan::target(IMAGES),
                NagSpan::positive(pos.0),
                NagSpan::negative(neg.0),
            ])
            .unwrap();
            assert_eq!(joint.nag.as_ref().unwrap().layout, expected);
            assert!(joint.unified_attn_mask.is_none());
            let captions = values(&joint.cap.narrow(2, 0, 1).unwrap());
            assert_eq!(captions, [vec![1.0; pos.0], vec![9.0; neg.0]].concat());

            // Every caption keeps the distance to the image that it has on its own.
            let dev = Device::Cpu;
            let origin = pos.1.max(neg.1) + 1;
            let grid = |size, start| create_coordinate_grid(size, (start, 0, 0), &dev).unwrap();
            let positions = [
                grid((1, 2, 2), origin),
                grid((pos.0, 1, 1), origin - pos.1),
                grid((neg.0, 1, 1), origin - neg.1),
            ];
            let (cos, sin) = rope.forward(&Tensor::cat(&positions, 0).unwrap()).unwrap();
            assert_eq!(values(&joint.unified_cos), values(&cos));
            assert_eq!(values(&joint.unified_sin), values(&sin));
        }
    }

    /// The packed mask keeps each caption's padding. A branch without a mask is all valid.
    #[test]
    fn nag_mask_packs_both_captions() {
        let rope = rope();
        let (holes, tail) = ([0u8, 1, 1], [1u8, 0]);
        for (pos, neg) in [
            (Some(&holes[..]), Some(&tail[..])),
            (Some(&holes[..]), None),
            (None, Some(&tail[..])),
        ] {
            let joint = prepared(&rope, 3, 32, 1.0, pos)
                .bind_negative(
                    prepared(&rope, 2, 32, 9.0, neg),
                    NagTextShift::later_origin(32, 32),
                    &config(),
                    &rope,
                )
                .unwrap();
            let mask = joint.unified_attn_mask.unwrap();
            let expected = [
                &[1u8; IMAGES][..],
                pos.unwrap_or(&[1; 3]),
                neg.unwrap_or(&[1; 2]),
            ]
            .concat();
            assert_eq!(mask.to_vec2::<u8>().unwrap(), [expected]);
        }
    }
}

/// SW-6130: the exact caption key-padding trim that lets the Z-Image DiT attention go unmasked.
#[cfg(test)]
mod key_padding_tests {
    use super::*;

    fn rows(rows: &[&[u8]]) -> Vec<Vec<u8>> {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    /// The pure decision: a uniform valid prefix trims, anything else keeps the mask.
    #[test]
    fn only_a_uniform_valid_prefix_is_trimmed() {
        // `prepare_inputs` pads one caption to the next multiple of 32: 19 valid + 13 padding.
        let mut padded = vec![1u8; 19];
        padded.extend([0u8; 13]);
        assert_eq!(caption_padding_trim(&[padded.clone()]), Some(19));
        // An unpadded caption trims to its own length (a no-op narrow, and no mask).
        assert_eq!(caption_padding_trim(&rows(&[&[1, 1, 1]])), Some(3));
        // Two rows with the same prefix trim together.
        assert_eq!(caption_padding_trim(&[padded.clone(), padded]), Some(19));
        // Different lengths, a hole, a mask that is not a prefix, or no valid token: keep the mask.
        assert_eq!(caption_padding_trim(&rows(&[&[1, 1, 0], &[1, 0, 0]])), None);
        assert_eq!(caption_padding_trim(&rows(&[&[1, 0, 1]])), None);
        assert_eq!(caption_padding_trim(&rows(&[&[0, 1, 1]])), None);
        assert_eq!(caption_padding_trim(&rows(&[&[0, 0, 0]])), None);
    }

    /// The caption grid is token-major, so the trimmed rows are exactly the valid tokens' positions;
    /// the image grid keeps its padded-length offset. A layout probe on host-built grids, no compute.
    #[test]
    fn the_trim_keeps_every_valid_position() -> Result<()> {
        let dev = Device::Cpu;
        let (padded, valid) = (32usize, 19usize);
        let caption = create_coordinate_grid((padded, 1, 1), (1, 0, 0), &dev)?;
        let kept = caption.narrow(0, 0, valid)?.to_vec2::<u32>()?;
        for (token, row) in kept.iter().enumerate() {
            assert_eq!(row, &[1 + token as u32, 0, 0]);
        }
        let image = create_coordinate_grid((1, 2, 2), (padded + 1, 0, 0), &dev)?;
        assert!(image
            .to_vec2::<u32>()?
            .iter()
            .all(|row| row[0] == padded as u32 + 1));
        Ok(())
    }

    /// **Inference compute, `#[ignore]`d.** One Z-Image DiT block on CUDA bf16 (6 heads x 128): the
    /// pre-SW-6130 masked call (pinned to the materialized path) against the trimmed, unmasked call
    /// the prepared conditioning now makes, which the shared router sends to FlashAttention-2. Both
    /// are compared on the valid tokens against the f32 masked block.
    ///
    /// Declared tolerance: the trimmed fused block's rel-L2 against the f32 reference is at most
    /// `2e-2` and at most twice the bf16 masked block's own rel-L2 plus `1e-3`. The block's bf16
    /// projections alone cost ~9e-3 rel-L2 (the masked bf16 block measures that), so the bound is
    /// "no worse than the masked bf16 route", not a statement about attention alone.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_trimmed_caption_block_matches_the_masked_block() -> candle_gen::Result<()> {
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen::fused_attention::{attention_path_counts, with_materialized_attention};
        let dev = Device::new_cuda(0)?;
        let mut cfg = Config::z_image_turbo();
        cfg.dim = 768; // 6 heads x 128 (head_dim is fixed by axes_dims = [32, 48, 48])
        cfg.n_heads = 6;
        cfg.n_kv_heads = 6;
        cfg.n_layers = 1;
        cfg.n_refiner_layers = 1;
        cfg.cap_feat_dim = 64;
        cfg.set_use_accelerated_attn(false);
        let vm = VarMap::new();
        let f32_model = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )?;
        // The same parameters at bf16, detached: a `VarMap` hands back its stored f32 vars, and a
        // converted `Var` would stay on the tape (which the router rightly refuses as `GradTracked`).
        let weights: std::collections::HashMap<String, Tensor> =
            candle_gen::lock_recover(vm.data())
                .iter()
                .map(|(name, var)| {
                    Ok((
                        name.clone(),
                        var.as_tensor().to_dtype(DType::BF16)?.detach(),
                    ))
                })
                .collect::<Result<_>>()?;
        let bf16_model = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_tensors(weights, DType::BF16, &dev),
        )?;
        fn block(model: &ZImageTransformer2DModel) -> &ZImageTransformerBlock {
            match &model.layers {
                TransformerLayers::Resident(layers) => &layers[0],
                TransformerLayers::Streamed { .. } => unreachable!("resident test model"),
            }
        }

        // A 32x32 image grid and one caption padded from 19 to 32 tokens (image first).
        let (grid, padded, valid_cap) = (32usize, 32usize, 19usize);
        let image_tokens = grid * grid;
        let total = image_tokens + padded;
        let valid = image_tokens + valid_cap;
        let positions = Tensor::cat(
            &[
                &create_coordinate_grid((1, grid, grid), (padded + 1, 0, 0), &dev)?,
                &create_coordinate_grid((padded, 1, 1), (1, 0, 0), &dev)?,
            ],
            0,
        )?;
        let (cos, sin) = f32_model.rope_embedder.forward(&positions)?;
        let (cos_b, sin_b) = bf16_model.rope_embedder.forward(&positions)?;
        let mut keep = vec![1u8; image_tokens + valid_cap];
        keep.extend(vec![0u8; padded - valid_cap]);
        let mask = Tensor::from_vec(keep, (1, total), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (1, total, cfg.dim), &dev)?;
        let t = (Tensor::from_vec(vec![0.6f32], 1, &dev)? * cfg.t_scale)?;
        let adaln = f32_model.t_embedder.forward(&t)?.detach();
        let plan = default_attention_plan();

        let reference = with_materialized_attention(|| {
            block(&f32_model).forward_with_attention_plan(
                &x,
                Some(&mask),
                &cos,
                &sin,
                Some(&adaln),
                plan,
            )
        })?
        .narrow(1, 0, valid)?;
        let (xb, ab) = (x.to_dtype(DType::BF16)?, adaln.to_dtype(DType::BF16)?);
        let masked = with_materialized_attention(|| {
            block(&bf16_model).forward_with_attention_plan(
                &xb,
                Some(&mask),
                &cos_b,
                &sin_b,
                Some(&ab),
                plan,
            )
        })?
        .narrow(1, 0, valid)?;
        let before = attention_path_counts();
        // The learned-device witness of the model-proof protocol: the fused route's block output.
        let trimmed = __model_proof_output!(block(&bf16_model).forward_with_attention_plan(
            &xb.narrow(1, 0, valid)?,
            None,
            &cos_b.narrow(0, 0, valid)?,
            &sin_b.narrow(0, 0, valid)?,
            Some(&ab),
            plan,
        ))?;
        let routed = attention_path_counts().since(&before);
        let fused_calls = routed.flash;
        assert!(
            fused_calls >= 1,
            "the trimmed block must take the fused kernel (needs candle-gen/flash-attn): {routed:?}"
        );

        let errors = |a: &Tensor, b: &Tensor| -> candle_gen::Result<(f32, f32)> {
            let d = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?;
            let max = d.abs()?.max_all()?.to_scalar::<f32>()?;
            let num = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
            let den = b
                .to_dtype(DType::F32)?
                .sqr()?
                .sum_all()?
                .sqrt()?
                .to_scalar::<f32>()?;
            Ok((max, num / den.max(f32::MIN_POSITIVE)))
        };
        let (fm, fr) = errors(&trimmed, &reference)?;
        let (mm, mr) = errors(&masked, &reference)?;
        let (dm, dr) = errors(&trimmed, &masked)?;
        println!(
            "z-image block key-padding parity (S={total}, valid {valid}, 6x128, bf16): trimmed fused \
             vs f32 masked max|d| {fm:.3e} rel-L2 {fr:.3e}; bf16 masked materialized vs f32 max|d| \
             {mm:.3e} rel-L2 {mr:.3e}; trimmed vs bf16 masked max|d| {dm:.3e} rel-L2 {dr:.3e}; \
             fused calls {fused_calls}"
        );
        assert!(fr <= 2e-2, "trimmed fused block rel-L2 {fr}");
        assert!(fr <= 2.0 * mr + 1e-3, "trimmed fused {fr} vs masked {mr}");

        #[cfg(feature = "model-inference-proof")]
        println!("
MODEL_INFERENCE_BODY_COMPLETED dit::key_padding_tests::cuda_trimmed_caption_block_matches_the_masked_block");
        Ok(())
    }
}

#[cfg(test)]
mod z_image_rope_route_tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_transformers::models::z_image::transformer::apply_rotary_emb as former;

    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        v.to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The real `RopeEmbedder` tables (Z-Image's axes 32/48/48, theta 256) in `dtype` for `s` tokens.
    fn tables(s: usize, dtype: DType, dev: &Device) -> (Tensor, Tensor) {
        let rope =
            RopeEmbedder::new(256.0, vec![32, 48, 48], vec![1536, 512, 512], dev, dtype).unwrap();
        let ids: Vec<u32> = (0..s as u32)
            .flat_map(|i| [i % 7, i / 16, i % 16])
            .collect();
        let ids = Tensor::from_vec(ids, (s, 3), dev).unwrap();
        rope.forward(&ids).unwrap()
    }

    /// SW-6129: the shared route is bit-identical to candle-transformers' `apply_rotary_emb` (the
    /// former call) on CPU, f32 / bf16 / f16.
    #[test]
    fn shared_rope_matches_the_former_candle_transformers_apply() {
        let dev = Device::Cpu;
        let (s, h, d) = (40, 3, 128);
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let (cos, sin) = tables(s, dt, &dev);
            let x = Tensor::randn(0f32, 1.0, (2, s, h, d), &dev).unwrap();
            let x = x.to_dtype(dt).unwrap();
            let got = apply_rotary_emb(&x, &cos, &sin).unwrap();
            assert_eq!(bits(&got), bits(&former(&x, &cos, &sin).unwrap()), "{dt:?}");
        }
    }

    /// CUDA bf16 smoke: Z-Image's RoPE route takes the fused kernel, bit-identical to the shared
    /// reference (switch off) and to candle-transformers' `apply_rotary_emb`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _rope = ROPE_PATH.guard(Some(true));
        // Z-Image 1024^2: 4096 image + 512 caption tokens, 30 heads x 128.
        let (s, h, d) = (4096 + 512, 30, 128);
        let (cos, sin) = tables(s, DType::BF16, &dev);
        let x = Tensor::randn(0f32, 1.0, (1, s, h, d), &dev).unwrap();
        let x = x.to_dtype(DType::BF16).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = apply_rotary_emb(&x, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (1, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = apply_rotary_emb(&x, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(bits(&on), bits(&off));
        assert_eq!(bits(&on), bits(&former(&x, &cos, &sin).unwrap()));
    }
}

/// SW-6129: the modulated block's scale-only sites and the final layer are the shared fused AdaLN.
#[cfg(test)]
mod adaln_route_tests {
    use super::*;
    use candle_transformers::models::z_image::transformer::LayerNormNoParams;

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

    /// Z-Image width (3840): `x [2, 40, D]`, a `[2, 1, 4·D]` modulation (chunk views), a RmsNorm.
    fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor, RmsNorm) {
        let d = 3840;
        let x = values(&[2, 40, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let m = values(&[2, 1, 4 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        let w = values(&[d], 3, 0.4, 1.0, dev).to_dtype(dtype).unwrap();
        (x, m, RmsNorm::new(w, 1e-5))
    }

    /// Both sites equal their former chains: `norm.forward(x) · (chunk + 1)` and
    /// `LayerNormNoParams(1e-6).forward(x) · (scale + 1)`.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn fused_scale_only_sites_match_the_former_chains() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, m, norm) = operands(dtype, &Device::Cpu);
            let chunks = m.chunk(4, D::Minus1).unwrap();
            let got =
                __model_proof_output!(OpMode::Fused.rms_scale(&norm, &x, &chunks[0])).unwrap();
            let want = norm
                .forward(&x)
                .unwrap()
                .broadcast_mul(&(&chunks[0] + 1.0).unwrap())
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "block {dtype:?}");
            let got = final_norm_scale(&x, &chunks[1]).unwrap();
            let want = LayerNormNoParams::new(1e-6)
                .forward(&x)
                .unwrap()
                .broadcast_mul(&(&chunks[1] + 1.0).unwrap())
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "final {dtype:?}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::adaln_route_tests::fused_scale_only_sites_match_the_former_chains");
    }

    /// CUDA bf16: both sites take the fused AdaLN and are bit-identical to the same calls with the
    /// kernel switch off.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 2;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x, m, norm) = operands(DType::BF16, &dev);
        let chunks = m.chunk(4, D::Minus1).unwrap();
        let run = || {
            let a = __model_proof_output!(OpMode::Fused.rms_scale(&norm, &x, &chunks[0])).unwrap();
            let b = final_norm_scale(&x, &chunks[1]).unwrap();
            Tensor::cat(&[a, b], 0).unwrap()
        };
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let on = run();
        let c_on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((c_on.fused, c_on.reference_total()), (CALLS, 0), "{c_on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let off = run();
        let c_off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(c_off.reference_for("disabled"), CALLS, "{c_off}");
        ADALN_PATH.set_enabled(Some(true));
        let (a, b) = (bits(&on), bits(&off));
        let mismatches = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!(
            "z-image adaln (bf16, D=3840): {mismatches} of {} differ; on {c_on}, off {c_off}",
            a.len()
        );
        assert_eq!(mismatches, 0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::adaln_route_tests::cuda_bf16_adaln_route_is_fused_and_bit_identical");
    }

    #[test]
    fn block_stack_layout_declares_z_image_refiner_and_main_groups() {
        let layout = super::ZImageTransformer2DModel::block_stack_layout_for(
            &super::Config::z_image_turbo(),
            true,
        );
        layout.validate().expect("valid Z-Image layout");
        assert_eq!(layout.architecture_id, "z_image");
        assert_eq!(layout.groups.len(), 3);
        assert_eq!(layout.groups[0].group_id, "noise_refiner");
        assert_eq!(layout.groups[1].group_id, "context_refiner");
        assert_eq!(layout.groups[2].group_id, "layers");
        assert!(layout.groups[2].streamable);
        assert!(layout.groups[2].supports_perturbation);
    }

    #[test]
    fn block_stack_z_image_routes_refiners_pag_and_all_hooks() {
        use candle_gen::block_stack::{
            AttnPerturbationSerde, BlockCheckpointPolicy, BlockHookContext, BlockObservationPolicy,
            BlockObservationTap, BlockPerturbationAction, BlockStackConfig, BlockStackHooks,
            CandleBlockStack, ExtraKvPayload,
        };
        use candle_gen::gen_core::{CancelFlag, PagResolved};

        struct ZImageContractHooks {
            events: Vec<String>,
            recomputes: usize,
        }

        impl BlockStackHooks<usize> for ZImageContractHooks {
            type ExtraKv = usize;

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn on_window_open(
                &mut self,
                _group_index: usize,
                range: std::ops::Range<usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events
                    .push(format!("open:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: std::ops::Range<usize>) {
                self.events
                    .push(format!("evict:{}..{}", range.start, range.end));
            }

            fn extra_kv(
                &mut self,
                _state: &usize,
                ctx: &BlockHookContext<'_>,
            ) -> candle_gen::gen_core::Result<Option<ExtraKvPayload<usize>>> {
                Ok((ctx.local_index == 2).then(|| ExtraKvPayload::new(ctx.global_index, 5)))
            }

            fn checkpoint<F>(
                &mut self,
                state: usize,
                _ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> candle_gen::gen_core::Result<usize>
            where
                F: FnMut(usize) -> candle_gen::gen_core::Result<usize>,
            {
                let _ = run_block(state)?;
                self.recomputes += 1;
                run_block(state)
            }

            fn observe(
                &mut self,
                tap: BlockObservationTap<'_, usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events.push(format!(
                    "observe:{}:{}:{}",
                    tap.ctx.group_id, tap.ctx.local_index, tap.state
                ));
                Ok(())
            }
        }

        let mut cfg = super::Config::z_image_turbo();
        cfg.n_refiner_layers = 2;
        cfg.n_layers = 4;
        let layout = super::ZImageTransformer2DModel::block_stack_layout_for(&cfg, true);
        let stack = CandleBlockStack::new(layout).unwrap();
        let main_group = stack.layout().group_index("layers").unwrap();
        let main_offset = stack.layout().group_offset(main_group).unwrap();
        assert_eq!(main_offset, 4); // 2 noise_refiner + 2 context_refiner

        let resolved = PagResolved {
            scale: 1.5,
            adaptive_scale: 0.0,
            layers: vec![1, 3],
            start: 0.0,
            stop: 1.0,
        };
        let pag_ctx = crate::common::PagStepContext {
            resolved: &resolved,
            step_idx: 0,
            total_steps: 4,
        };
        let (branch, policy) = pag_ctx
            .to_block_stack_policy(cfg.n_layers, main_offset, 16)
            .expect("PAG policy active");
        let stack_cfg = BlockStackConfig::windowed(2)
            .with_branch(branch)
            .with_perturbation(policy)
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![main_offset + 2]))
            .with_observation(BlockObservationPolicy::Layers(vec![
                0,
                main_offset + 1,
                main_offset + 3,
            ]));
        let mut hooks = ZImageContractHooks {
            events: Vec::new(),
            recomputes: 0,
        };
        let cancel = CancelFlag::default();

        // Group 0 (noise_refiner) + Group 1 (context_refiner) resident
        let (r0, _) = stack
            .run_resident(
                0,
                &[1usize, 1],
                &BlockStackConfig::resident_default()
                    .with_observation(BlockObservationPolicy::Layers(vec![0])),
                &cancel,
                0usize,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        let (r1, _) = stack
            .run_resident(
                1,
                &[1usize, 1],
                &BlockStackConfig::resident_default(),
                &cancel,
                r0,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();

        // Group 2 (layers) streamed with PAG + checkpoint + extra_kv + observe
        let mut pag_layers_seen = Vec::new();
        let (out, diag) = candle_gen::block_stack::run_streamed(
            &stack,
            &candle_core::Device::Cpu,
            main_group,
            &stack_cfg,
            &cancel,
            r1,
            &mut hooks,
            || Ok(()),
            |_v, idx| Ok(idx + 1),
            |b, s, kv, ctx| {
                if let BlockPerturbationAction::Attention(AttnPerturbationSerde::PagPrefix {
                    prefix_len,
                }) = ctx.perturbation
                {
                    pag_layers_seen.push((ctx.local_index, prefix_len));
                }
                Ok(s + *b + kv.map_or(0, |p| p.payload))
            },
        )
        .unwrap();

        assert_eq!(out, 19); // 4 refiner + (1+2+3+4) main + 5 extra_kv
        assert_eq!(pag_layers_seen, vec![(1, 16), (3, 16)]);
        assert_eq!(hooks.recomputes, 1);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 2);
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert!(hooks
            .events
            .iter()
            .any(|e| e.starts_with("observe:noise_refiner:0:")));
        assert!(hooks
            .events
            .iter()
            .any(|e| e.starts_with("observe:layers:1:")));
        assert!(hooks.events.contains(&"open:0..2".to_string()));
        assert!(hooks.events.contains(&"evict:2..4".to_string()));
    }
}
