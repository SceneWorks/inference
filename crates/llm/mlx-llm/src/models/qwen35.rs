//! Qwen3.6 (`model_type` `qwen3_5`, the Qwen3-Next architecture) — the hybrid decoder (story sc-7628).
//!
//! Unlike the generic [`CausalLm`](super::llama::CausalLm) (all softmax attention over a growing KV
//! cache), this decoder interleaves two mixer types on a fixed schedule (`full_attention_interval`,
//! default 4 → **3 Gated DeltaNet linear-attention layers : 1 gated full-attention layer**):
//!
//! - `GatedDeltaNet` — linear attention carrying a fixed-size recurrent state (the verified
//!   primitives in [`crate::primitives::gated_delta`]): in-proj → short conv → q/k RMS-norm →
//!   gated delta recurrence → gated RMS-norm → out-proj.
//! - `Qwen35Attention` — grouped-query attention with **partial RoPE** (`partial_rotary_factor`,
//!   reusing the [`Rope::partial`] path), per-head q/k RMS-norm, and an **output gate** (the queries
//!   projection is doubled into `[queries ‖ gate]`, and the attended output is multiplied by
//!   `sigmoid(gate)` before the output projection).
//!
//! Each decoder layer is `input_layernorm → mixer → residual → post_attention_layernorm → MLP →
//! residual`. The MLP is a dense SwiGLU for the 27B; the 35B MoE bank is wired in sc-7630. The KV
//! cache (full-attn layers) and the recurrent [`DeltaNetCache`] (linear layers) live side by side in
//! a per-layer [`Qwen35Cache`]. RMSNorm weights follow the Qwen3-Next `(1 + weight)` convention.
//!
//! Qwen4 (`qwen4_moe`) is the same decoder with several residual streams, sparse attention and a
//! lookup table; the `qwen4` submodule holds those.

pub(crate) mod qwen4;
mod sensenova;
use core_llm::qwen4::{OutputGate, Qwen4Moe};
use core_llm::sensenova_loop::SenseNovaLoop;
use sensenova::RoutedBlock;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::{
    add, concatenate_axis, mean_axis, multiply, rsqrt, sigmoid, split, split_sections,
};
use mlx_rs::{Array, Dtype};

use crate::decode::step_profile;
use crate::error::{Error, Result};
use crate::models::deepstack;
#[cfg(test)]
use crate::models::deepstack::deepstack_fused_decoder_layers;
use crate::primitives::attention::{sdpa_capped, AttnMask};
use crate::primitives::decode_kernels;
#[cfg(test)]
use crate::primitives::gated_delta::compute_g;
use crate::primitives::gated_delta::{
    causal_depthwise_conv_traced, causal_depthwise_conv_traced_f32_accum,
    causal_depthwise_conv_traced_fused, gated_delta_recurrence,
    gated_delta_recurrence_checkpointed, prepare_gdn_recurrence_inputs, rms_norm_gated,
    tree_conv_windows, tree_depthwise_conv_for_plan, ConvTrace, DeltaNetCache, TreePlan,
};
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
use crate::primitives::moe::{MoeRouting, SparseMoe, SwiGlu, SwitchLinear};
use crate::primitives::nn::{embed, rms_norm, sigmoid_fp32, silu};
use crate::primitives::prism::PrismEmbedding;
use crate::primitives::projection::{Projection, QuantSpec};
use crate::primitives::quant::{QuantizedEmbedding, QuantizedLinear};
use crate::primitives::rope::{apply_rope, Rope};
use crate::primitives::Weights;
use crate::prism::PrismMlxPack;

fn checkpoint_norm_weight(weight: Array, prism: bool) -> Result<Array> {
    if prism {
        Ok(weight)
    } else {
        Ok(add(
            &weight,
            &Array::from_f32(1.0).as_dtype(weight.dtype())?,
        )?)
    }
}

/// The shared decoder keeps its established MLX-LM arithmetic. MOSS explicitly selects
/// the frozen Transformers intermediate precision without changing BF16 projections/outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PrecisionProfile {
    #[default]
    Native,
    MossFrozenHf,
    SenseNovaFrozenHf,
    /// The same intermediate precision as SenseNova, with the Gated DeltaNet output gate its config
    /// names.
    Qwen4 {
        gate: OutputGate,
    },
}

impl PrecisionProfile {
    /// Whether this is Qwen4 (whose attention output gate rounds sigmoid once in f32).
    fn is_qwen4(self) -> bool {
        matches!(self, Self::Qwen4 { .. })
    }

    /// Whether the fused Metal kernels of [`decode_kernels`] may run (SW-7395, SW-7431).
    /// `MossFrozenHf` keeps its unfused op-by-op reference path.
    fn uses_decode_kernels(self) -> bool {
        matches!(
            self,
            Self::Native | Self::SenseNovaFrozenHf | Self::Qwen4 { .. }
        )
    }

    fn norm_weight(self, weight: Array, prism: bool) -> Result<Array> {
        if self != Self::Native {
            debug_assert!(!prism);
            Ok(add(
                &weight.as_dtype(Dtype::Float32)?,
                Array::from_f32(1.0),
            )?)
        } else {
            checkpoint_norm_weight(weight, prism)
        }
    }

    fn norm(self, x: &Array, weight: &Array, eps: f32) -> Result<Array> {
        if self != Self::Native {
            if self.uses_decode_kernels() {
                if let Some(out) = decode_kernels::rms_norm_f32(x, weight, eps)? {
                    return Ok(out);
                }
            }
            // Both fused-kernel inputs are F32, so normalization AND multiplication precede
            // the single output narrowing, without relying on mixed-input promotion.
            Ok(rms_norm(&x.as_dtype(Dtype::Float32)?, weight, eps)?.as_dtype(x.dtype())?)
        } else {
            rms_norm(x, weight, eps)
        }
    }

    /// `x`, rounded to the dtype of `gate`, normalized and gated in it.
    fn gated_norm(self, x: &Array, weight: &Array, gate: &Array, eps: f32) -> Result<Array> {
        let sigmoid_gate = matches!(
            self,
            Self::Qwen4 {
                gate: OutputGate::Sigmoid
            }
        );
        if self.uses_decode_kernels() {
            let fused = if self == Self::Native {
                decode_kernels::rms_norm_gated_native(x, weight, gate, eps)?
            } else {
                decode_kernels::rms_norm_gated_f32(x, weight, gate, eps, !sigmoid_gate)?
            };
            if let Some(out) = fused {
                return Ok(out);
            }
        }
        let x = &x.as_dtype(gate.dtype())?;
        if self != Self::Native {
            // Frozen Qwen3_5RMSNormGated differs from its zero-centered RMSNorm:
            // narrow the normalized values BEFORE the direct weight multiplication,
            // then apply the F32 SiLU gate before the final narrowing.
            let x32 = x.as_dtype(Dtype::Float32)?;
            let variance = mean_axis(&multiply(&x32, &x32)?, -1, true)?;
            let normalized = multiply(&x32, &rsqrt(&add(&variance, Array::from_f32(eps))?)?)?
                .as_dtype(x.dtype())?;
            let weighted = multiply(weight, &normalized)?;
            let gate = gate.as_dtype(Dtype::Float32)?;
            let gate = if sigmoid_gate {
                sigmoid(&gate)?
            } else {
                silu(&gate)?
            };
            Ok(multiply(&weighted.as_dtype(Dtype::Float32)?, &gate)?.as_dtype(x.dtype())?)
        } else {
            rms_norm_gated(x, weight, gate, eps)
        }
    }

    /// `x` through `projection`.
    fn project(self, projection: &Projection, x: &Array) -> Result<Array> {
        if self.uses_decode_kernels() {
            projection.forward_with_dense(x, decode_kernels::linear)
        } else {
            projection.forward(x)
        }
    }

    fn convolve(self, x: &Array, weight: &Array, state: &Array) -> Result<(Array, ConvTrace)> {
        let accumulate_f32 = self != Self::Native;
        if self.uses_decode_kernels() {
            causal_depthwise_conv_traced_fused(x, weight, state, accumulate_f32)
        } else if accumulate_f32 {
            causal_depthwise_conv_traced_f32_accum(x, weight, state)
        } else {
            causal_depthwise_conv_traced(x, weight, state)
        }
    }

    fn convolve_tree(
        self,
        x: &Array,
        weight: &Array,
        state: &Array,
        plan: &TreePlan,
        windows: &[Vec<i32>],
    ) -> Result<(Array, Array)> {
        tree_depthwise_conv_for_plan(x, weight, state, plan, windows, self == Self::MossFrozenHf)
    }

    fn silu(self, x: &Array) -> Result<Array> {
        if self != Self::Native {
            Ok(silu(&x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
        } else {
            silu(x)
        }
    }

    #[cfg(test)]
    fn scaled_query(self, normalized: &Array, inverse_head_dim: f32) -> Result<Array> {
        if self != Self::Native {
            scale(&normalized.as_dtype(Dtype::Float32)?, inverse_head_dim)
        } else {
            scale(normalized, inverse_head_dim)
        }
    }

    #[cfg(test)]
    fn decay(self, a: &Array, a_log: &Array, dt_bias: &Array) -> Result<Array> {
        if self != Self::Native {
            compute_g(&a.as_dtype(Dtype::Float32)?, a_log, dt_bias)
        } else {
            compute_g(a, a_log, dt_bias)
        }
    }
}

#[cfg(test)]
fn scale(x: &Array, c: f32) -> Result<Array> {
    Ok(multiply(x, &Array::from_f32(c).as_dtype(x.dtype())?)?)
}

fn swiglu_native_compiled_impl(
    (gate, up): (&Array, &Array),
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let g =
        mlx_layers::mlp::silu(gate).map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
    multiply(&g, up)
}

fn swiglu_frozen_hf_compiled_impl(
    (gate, up): (&Array, &Array),
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let g32 = gate.as_dtype(Dtype::Float32)?;
    let s32 =
        mlx_layers::mlp::silu(&g32).map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
    multiply(&s32.as_dtype(gate.dtype())?, up)
}

fn sigmoid_mul_compiled_impl(
    (merged, gate): (&Array, &Array),
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    multiply(merged, &sigmoid(gate)?)
}

fn sigmoid_mul_fp32_compiled_impl(
    (merged, gate): (&Array, &Array),
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let gate32 = gate.as_dtype(Dtype::Float32)?;
    multiply(merged, &sigmoid(&gate32)?.as_dtype(gate.dtype())?)
}

struct Qwen35CompiledEpilogues {
    swiglu_native: Box<dyn mlx_rs::transforms::compile::RetainedBinary>,
    swiglu_frozen_hf: Box<dyn mlx_rs::transforms::compile::RetainedBinary>,
    sigmoid_mul: Box<dyn mlx_rs::transforms::compile::RetainedBinary>,
    sigmoid_mul_fp32: Box<dyn mlx_rs::transforms::compile::RetainedBinary>,
}

impl Qwen35CompiledEpilogues {
    fn new() -> Self {
        use mlx_rs::transforms::compile::compile_retained;
        Self {
            swiglu_native: compile_retained(swiglu_native_compiled_impl, true),
            swiglu_frozen_hf: compile_retained(swiglu_frozen_hf_compiled_impl, true),
            sigmoid_mul: compile_retained(sigmoid_mul_compiled_impl, true),
            sigmoid_mul_fp32: compile_retained(sigmoid_mul_fp32_compiled_impl, true),
        }
    }
}

thread_local! {
    static QWEN35_COMPILED: std::cell::RefCell<Option<Qwen35CompiledEpilogues>> =
        const { std::cell::RefCell::new(None) };
    #[cfg(test)]
    static FORCE_UNFUSED_PROJECTIONS: Cell<bool> = const { Cell::new(false) };
}

fn force_unfused_projections() -> bool {
    #[cfg(test)]
    {
        FORCE_UNFUSED_PROJECTIONS.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Run `f` with horizontal load-time projection fusion disabled on this thread (test parity seam).
#[cfg(test)]
pub(crate) fn with_unfused_projections<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_UNFUSED_PROJECTIONS.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCE_UNFUSED_PROJECTIONS.with(|c| c.replace(true)));
    f()
}

fn with_qwen35_compiled<T>(
    f: impl FnOnce(&mut Qwen35CompiledEpilogues) -> std::result::Result<T, mlx_rs::error::Exception>,
) -> Result<T> {
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    QWEN35_COMPILED.with(|cell| {
        let mut slot = cell.borrow_mut();
        let handles = slot.get_or_insert_with(Qwen35CompiledEpilogues::new);
        Ok(f(handles)?)
    })
}

fn use_compiled_epilogues() -> bool {
    !mlx_layers::is_composable_mode()
        && mlx_layers::exec_policy::retained_compilation_requested()
        && !force_unfused_projections()
}

/// Cached decode runs in bf16 (matching the rest of the engine); the delta recurrence accumulates in
/// f32 (matching the reference GPU kernel) for stability.
const BF16_COMPUTE: Dtype = Dtype::Bfloat16;

thread_local! {
    /// A test's compute-dtype override ([`with_compute_dtype`]).
    static COMPUTE_OVERRIDE: std::cell::Cell<Option<Dtype>> = const { std::cell::Cell::new(None) };
}

/// The decoder's compute dtype: bf16 ([`BF16_COMPUTE`]) — or, in a test, the dtype
/// [`with_compute_dtype`] runs it in.
#[inline]
pub(crate) fn compute() -> Dtype {
    if let Some(dtype) = COMPUTE_OVERRIDE.with(std::cell::Cell::get) {
        return dtype;
    }
    BF16_COMPUTE
}

/// Run `f` — a load and its forwards — with the hybrid decoder computing in `dtype` on this
/// thread (test seam: the f32 twin of a bf16 parity fixture, sc-24446 merge review).
#[doc(hidden)]
pub fn with_compute_dtype<R>(dtype: Dtype, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Dtype>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMPUTE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(COMPUTE_OVERRIDE.with(|c| c.replace(Some(dtype))));
    f()
}

/// Interleaved M-RoPE output of [`Qwen35Model::mrope_positions`]: the temporal / height / width
/// position rows (each length `S`) plus the `mrope_delta` (`max_position + 1 − len`) for continuing
/// positions after the prompt.
pub type MropePositions = (Vec<i32>, Vec<i32>, Vec<i32>, i32);

/// Mixture-of-Experts FFN parameters (`qwen3_5_moe`, the 35B-A3B). Every layer's dense MLP is
/// replaced by a sparse MoE block: a softmax router over `num_experts` experts (top-`experts_per_tok`
/// per token, weights renormalized to sum to 1) plus a sigmoid-gated always-on shared expert.
#[derive(Clone, Copy, Debug)]
pub struct MoeParams {
    pub num_experts: i32,
    pub experts_per_tok: usize,
    pub moe_intermediate_size: i32,
    pub shared_expert_intermediate_size: i32,
}

/// Parsed Qwen3.6 (`qwen3_5` / `qwen3_5_moe`) text-decoder configuration. Read from the nested
/// `text_config` of the VLM wrapper (or the top-level config if not wrapped).
#[derive(Clone, Debug)]
pub struct Qwen35Config {
    pub sensenova_loop: Option<SenseNovaLoop>,
    /// Qwen4's residual streams, sparse attention and lookup table (`qwen4_moe`).
    pub qwen4: Option<Qwen4Moe>,
    pub hidden_size: i32,
    pub num_layers: usize,
    pub intermediate_size: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub max_position_embeddings: i32,
    pub tie_word_embeddings: bool,
    /// Number of in-checkpoint multi-token predictor layers. Zero means no MTP capability.
    pub mtp_num_hidden_layers: usize,
    /// Whether MTP carries a separate embedding table. Qwen3.8 shares the target embeddings.
    pub mtp_use_dedicated_embeddings: bool,
    /// Every `full_attention_interval`-th layer (1-indexed) is full attention; the rest are linear.
    pub full_attention_interval: usize,
    // Linear (Gated DeltaNet) dims.
    pub linear_num_value_heads: i32,
    pub linear_num_key_heads: i32,
    pub linear_key_head_dim: i32,
    pub linear_value_head_dim: i32,
    pub linear_conv_kernel_dim: i32,
    /// MoE FFN parameters when this is the MoE variant (`qwen3_5_moe`, 35B-A3B); `None` ⇒ dense MLP
    /// (`qwen3_5`, 27B).
    pub moe: Option<MoeParams>,
    /// Interleaved M-RoPE section `[t, h, w]` (`rope_parameters.mrope_section`, sums to
    /// `rotary_dim/2`); `None` ⇒ the even split from [`Qwen35Config::mrope_section_resolved`]. Drives
    /// the per-channel axis assignment for image (3-D) positions; irrelevant to the text path.
    pub mrope_section: Option<[i32; 3]>,
    /// Stored Q4/Q8 projection format, read from either the decoder's nested `text_config` or the
    /// top-level snapshot config. `None` means dense weights (which may still be quantized on load).
    pub quantization: Option<QuantSpec>,
    /// Stored tensors whose format differs from [`Self::quantization`] (a mixed tier, SW-7201: a
    /// 4-bit body with an 8-bit `lm_head` / `embed_tokens`), keyed by checkpoint tensor stem
    /// (`lm_head`, `model.language_model.embed_tokens`). Read from the `quantization` block's
    /// per-module entries, which name modules as mlx-lm does ([`mlx_lm_module_path`]).
    pub quantization_overrides: BTreeMap<String, QuantSpec>,
}

impl Qwen35Config {
    /// Peak additional activation bytes per prompt row from the installed Qwen4 factors.
    /// Charge each projection of the busiest layer for the cast input, rank projection,
    /// scaled residual and cast/add. Expert rows run for each selected slot.
    pub(crate) fn adapter_workspace_per_token(
        &self,
        adapter: &core_llm::adapter::ValidatedLlmAdapter,
    ) -> Option<u64> {
        use core_llm::adapter::QwenLoraProjection::{MlpExpertsDownProj, MlpExpertsGateUpProj};
        let Some(moe) = self.moe.filter(|_| self.qwen4.is_some()) else {
            return Some(0);
        };
        let mut layers = vec![0u64; self.num_layers];
        for target in &adapter.projections {
            let slots = if matches!(target.projection, MlpExpertsGateUpProj | MlpExpertsDownProj) {
                moe.experts_per_tok
            } else {
                1
            };
            let row = target
                .in_features
                .checked_add(target.rank as usize)?
                .checked_add(target.out_features.checked_mul(3)?)?;
            let bytes = u64::try_from(row.checked_mul(4)?.checked_mul(slots)?).ok()?;
            let total = layers.get_mut(target.layer)?;
            *total = total.checked_add(bytes)?;
        }
        layers.into_iter().max()
    }

    /// Parse from a `config.json` value, descending into `text_config` for the VLM wrapper.
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let qwen4 = Qwen4Moe::from_config(v).map_err(Error::Unsupported)?;
        let sensenova_loop = SenseNovaLoop::from_config(v).map_err(Error::Config)?;
        let c = v.get("text_config").unwrap_or(v);
        let int = |k: &str| -> Option<i32> { c.get(k).and_then(|x| x.as_i64()).map(|x| x as i32) };
        let req = |k: &str| -> Result<i32> {
            int(k).ok_or_else(|| Error::Config(format!("qwen3_5 config.json missing `{k}`")))
        };
        let f32o = |k: &str| -> Option<f32> { c.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) };
        // RoPE params moved into a `rope_parameters` sub-object in newer configs (Qwen3.6); read
        // there first, then a legacy top-level field, then the architecture default.
        let rope_f32 = |k: &str| -> Option<f32> {
            c.get("rope_parameters")
                .and_then(|rp| rp.get(k))
                .and_then(|x| x.as_f64())
                .or_else(|| c.get(k).and_then(|x| x.as_f64()))
                .map(|x| x as f32)
        };

        // Transformers renames the Qwen4 field when it saves a checkpoint.
        let mtp_num_hidden_layers = match &qwen4 {
            Some(qwen4) => qwen4.mtp.map_or(0, |mtp| mtp.layers),
            None => int("mtp_num_hidden_layers").unwrap_or(0).max(0) as usize,
        };
        let hidden_size = req("hidden_size")?;
        let num_heads = req("num_attention_heads")?;
        // The MoE variant (`qwen3_5_moe`) has no dense `intermediate_size` — every layer is MoE —
        // so fall back to the per-expert width (unused on the MoE path, but keeps the field valid).
        let intermediate_size = int("intermediate_size")
            .or_else(|| int("moe_intermediate_size"))
            .unwrap_or(0);
        let nested_quant = parse_quantization(c.get("quantization"), "text_config.quantization")?;
        let is_prism =
            v.get("model_type").and_then(|x| x.as_str()) == Some("prism_hadamard_qwen35");
        let top_quant = if std::ptr::eq(c, v) || is_prism {
            None
        } else {
            parse_quantization(v.get("quantization"), "quantization")?
        };
        if nested_quant.is_some() && top_quant.is_some() && nested_quant != top_quant {
            return Err(Error::Config(format!(
                "qwen3_5 config.json has conflicting nested/top-level quantization blocks: \
                 {nested_quant:?} != {top_quant:?}"
            )));
        }
        let quantization = nested_quant.or(top_quant);
        let vlm = !std::ptr::eq(c, v);
        let nested_overrides =
            parse_quantization_overrides(c.get("quantization"), "text_config.quantization", vlm)?;
        let top_overrides = if vlm && !is_prism {
            parse_quantization_overrides(v.get("quantization"), "quantization", vlm)?
        } else {
            BTreeMap::new()
        };
        if nested_quant.is_some()
            && top_quant.is_some()
            && !nested_overrides.is_empty()
            && !top_overrides.is_empty()
            && nested_overrides != top_overrides
        {
            return Err(Error::Config(
                "qwen3_5 config.json has conflicting nested/top-level per-module quantization \
                 entries"
                    .into(),
            ));
        }
        let quantization_overrides = if nested_overrides.is_empty() {
            top_overrides
        } else {
            nested_overrides
        };
        if quantization.is_none() && !quantization_overrides.is_empty() {
            return Err(Error::Config(
                "qwen3_5 config.json has per-module quantization entries but no default \
                 `bits` / `group_size`"
                    .into(),
            ));
        }
        Ok(Self {
            sensenova_loop,
            qwen4,
            hidden_size,
            num_layers: req("num_hidden_layers")? as usize,
            intermediate_size,
            num_heads,
            num_kv_heads: int("num_key_value_heads").unwrap_or(num_heads),
            head_dim: int("head_dim").unwrap_or(hidden_size / num_heads),
            vocab_size: req("vocab_size")?,
            rms_norm_eps: f32o("rms_norm_eps").unwrap_or(1e-6),
            rope_theta: rope_f32("rope_theta").unwrap_or(10_000_000.0),
            partial_rotary_factor: rope_f32("partial_rotary_factor").unwrap_or(0.25),
            max_position_embeddings: int("max_position_embeddings").unwrap_or(0),
            tie_word_embeddings: c
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings: c
                .get("mtp_use_dedicated_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            full_attention_interval: int("full_attention_interval").unwrap_or(4).max(1) as usize,
            linear_num_value_heads: req("linear_num_value_heads")?,
            linear_num_key_heads: req("linear_num_key_heads")?,
            linear_key_head_dim: req("linear_key_head_dim")?,
            linear_value_head_dim: req("linear_value_head_dim")?,
            linear_conv_kernel_dim: int("linear_conv_kernel_dim").unwrap_or(4),
            // MoE variant (`qwen3_5_moe`, 35B-A3B) iff `num_experts` is present.
            moe: int("num_experts").map(|num_experts| MoeParams {
                num_experts,
                experts_per_tok: int("num_experts_per_tok").unwrap_or(8).max(1) as usize,
                moe_intermediate_size: int("moe_intermediate_size").unwrap_or(intermediate_size),
                shared_expert_intermediate_size: int("shared_expert_intermediate_size")
                    .unwrap_or(intermediate_size),
            }),
            mrope_section: c
                .get("rope_parameters")
                .and_then(|rp| rp.get("mrope_section"))
                .and_then(|x| x.as_array())
                .filter(|a| a.len() == 3)
                .map(|a| {
                    let g = |i: usize| a[i].as_i64().unwrap_or(0) as i32;
                    [g(0), g(1), g(2)]
                }),
            quantization,
            quantization_overrides,
        })
    }

    /// The stored format of the tensor whose key stem (the key without `.weight`) is `stem`: its
    /// per-module entry, else the snapshot-wide [`Self::quantization`].
    pub fn stored_spec(&self, stem: &str) -> Option<QuantSpec> {
        self.quantization_overrides
            .get(stem)
            .copied()
            .or(self.quantization)
    }

    /// The interleaved M-RoPE section `[t, h, w]`, defaulting to an even split of `rotary_dim/2` when
    /// the config omits it (e.g. text-only checkpoints — where the section is moot). The order biases
    /// the remainder toward `t` then `h` (matching the released `[11, 11, 10]` for `rotary_dim/2 = 32`).
    pub fn mrope_section_resolved(&self) -> [usize; 3] {
        if let Some(s) = self.mrope_section {
            return [
                s[0].max(0) as usize,
                s[1].max(0) as usize,
                s[2].max(0) as usize,
            ];
        }
        let half = (self.rotary_dim() / 2) as usize;
        let base = half / 3;
        let rem = half % 3;
        [base + (rem > 0) as usize, base + (rem > 1) as usize, base]
    }

    /// An upper bound on the bytes a prefix-cache snapshot of the whole cache at `positions`
    /// holds (story sc-24437): every full-attention layer's KV for `positions` rounded up to the KV
    /// block, every linear layer's conv tail and recurrent state, and — with `mtp` — the
    /// predictor's KV plus one hidden row; Qwen4's index and lookup state beside them. What grows
    /// with `positions` is charged in the compute dtype it is cached in, the rest at 4 bytes an
    /// element. `None` on overflow.
    pub fn prefix_snapshot_bytes(&self, positions: usize, mtp: bool) -> Option<u64> {
        let block = crate::primitives::kv_cache::KV_BLOCK_TOKENS as u64;
        let tokens = positions;
        let positions = (positions as u64).div_ceil(block).checked_mul(block)?;
        let linear = (0..self.visit_count())
            .filter(|&i| self.is_linear(self.physical(i)))
            .count() as u64;
        let attention = self.visit_count() as u64 - linear;
        let element = crate::primitives::nn::dtype_bytes(compute());
        let kv_position = (self.num_kv_heads as u64)
            .checked_mul(self.head_dim as u64)?
            .checked_mul(2 * element)?;
        let conv_dim = (2 * self.linear_num_key_heads as u64)
            .checked_mul(self.linear_key_head_dim as u64)?
            .checked_add(
                (self.linear_num_value_heads as u64)
                    .checked_mul(self.linear_value_head_dim as u64)?,
            )?;
        let recurrent = (self.linear_conv_kernel_dim as u64)
            .saturating_sub(1)
            .checked_mul(conv_dim)?
            .checked_add(
                (self.linear_num_value_heads as u64)
                    .checked_mul(self.linear_value_head_dim as u64)?
                    .checked_mul(self.linear_key_head_dim as u64)?,
            )?
            .checked_mul(4)?;
        let head = if mtp {
            (self.mtp_num_hidden_layers as u64)
                .checked_mul(kv_position)?
                .checked_mul(positions)?
                .checked_add((self.stream_width() as u64).checked_mul(4)?)?
        } else {
            0
        };
        attention
            .checked_mul(kv_position)?
            .checked_mul(positions)?
            .checked_add(linear.checked_mul(recurrent)?)?
            .checked_add(self.qwen4_state_bytes(element, tokens, 0, mtp)?)?
            .checked_add(head)
    }

    /// Elements of the hidden row one token passes between layers: every residual stream's.
    pub(crate) fn stream_width(&self) -> usize {
        let streams = self.qwen4.as_ref().map_or(1, |q| q.residual_streams.count);
        streams * self.hidden_size as usize
    }

    /// An upper bound of what a Qwen4 cache holds beside its KV and recurrent states
    /// ([`qwen4::state_bytes`]); `0` for every other decoder.
    pub(crate) fn qwen4_state_bytes(
        &self,
        element: u64,
        tokens: usize,
        keep: usize,
        head: bool,
    ) -> Option<u64> {
        match &self.qwen4 {
            Some(qwen4) => qwen4::state_bytes(self, qwen4, element, tokens, keep, head),
            None => Some(0),
        }
    }

    pub(crate) fn visit_count(&self) -> usize {
        if self.sensenova_loop.is_some() {
            SenseNovaLoop::VISITS
        } else {
            self.num_layers
        }
    }

    pub(crate) fn physical(&self, visit: usize) -> usize {
        self.sensenova_loop
            .map_or(visit, |plan| plan.visits().nth(visit).expect("valid visit"))
    }

    /// Whether layer `i` (0-indexed) is a linear (Gated DeltaNet) layer; otherwise full attention.
    pub fn is_linear(&self, i: usize) -> bool {
        !(i + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Number of head dimensions partial RoPE rotates (even).
    pub fn rotary_dim(&self) -> i32 {
        let rd = (self.head_dim as f32 * self.partial_rotary_factor).round() as i32;
        rd & !1
    }
}

fn parse_quantization(value: Option<&serde_json::Value>, label: &str) -> Result<Option<QuantSpec>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let obj = value
        .as_object()
        .ok_or_else(|| Error::Config(format!("{label} must be an object")))?;
    let integer = |field: &str| -> Result<i32> {
        let raw = obj
            .get(field)
            .and_then(|v| v.as_i64())
            .ok_or_else(|| Error::Config(format!("{label}.{field} must be an integer")))?;
        i32::try_from(raw)
            .map_err(|_| Error::Config(format!("{label}.{field} is outside the i32 range")))
    };
    let spec = QuantSpec {
        group_size: integer("group_size")?,
        bits: integer("bits")?,
        grid: Default::default(),
    };
    if !matches!(spec.bits, 4 | 8) {
        return Err(Error::Config(format!(
            "{label}.bits must be 4 or 8, got {}",
            spec.bits
        )));
    }
    if spec.group_size != 64 {
        return Err(Error::Config(format!(
            "{label}.group_size must be 64, got {}",
            spec.group_size
        )));
    }
    Ok(Some(spec))
}

/// The module path mlx-lm gives the checkpoint tensor stem `stem` (its per-module quantization
/// key): a VLM-wrapped `qwen3_5` (`vlm`, a config with `text_config`) maps
/// `model.language_model.*` to `language_model.model.*` and roots everything else under
/// `language_model.` (`lm_head` → `language_model.lm_head`), as its `sanitize` does; a text-only
/// config keeps the stem.
pub fn mlx_lm_module_path(stem: &str, vlm: bool) -> String {
    if !vlm || stem.starts_with("language_model.") {
        stem.to_string()
    } else if let Some(rest) = stem.strip_prefix("model.language_model.") {
        format!("language_model.model.{rest}")
    } else {
        format!("language_model.{stem}")
    }
}

/// The inverse of [`mlx_lm_module_path`]: the checkpoint tensor stem of an mlx-lm module path.
fn checkpoint_stem(path: &str, vlm: bool) -> String {
    if !vlm {
        path.to_string()
    } else if let Some(rest) = path.strip_prefix("language_model.model.") {
        format!("model.language_model.{rest}")
    } else if let Some(rest) = path.strip_prefix("language_model.") {
        rest.to_string()
    } else {
        path.to_string()
    }
}

/// The per-module entries of a `quantization` block (`"language_model.lm_head": {"group_size":
/// 64, "bits": 8}`), keyed by checkpoint tensor stem. mlx-lm's `false` (leave the module dense)
/// needs no entry: the loader reads a tensor as quantized only when its `.scales` part is stored.
fn parse_quantization_overrides(
    value: Option<&serde_json::Value>,
    label: &str,
    vlm: bool,
) -> Result<BTreeMap<String, QuantSpec>> {
    let mut out = BTreeMap::new();
    let Some(obj) = value.and_then(|v| v.as_object()) else {
        return Ok(out);
    };
    for (key, entry) in obj {
        match entry {
            serde_json::Value::Object(_) => {
                let spec = parse_quantization(Some(entry), &format!("{label}.{key}"))?
                    .expect("an object entry parses to a spec");
                out.insert(checkpoint_stem(key, vlm), spec);
            }
            serde_json::Value::Bool(false) => {}
            _ if matches!(
                key.as_str(),
                "group_size" | "bits" | "mode" | "quant_method"
            ) => {}
            _ => {
                return Err(Error::Config(format!(
                    "{label}.{key} must be a per-module quantization object"
                )))
            }
        }
    }
    Ok(out)
}

/// Zeros `[b, len, c]` in `dtype`.
fn zeros3(b: i32, len: i32, c: i32, dtype: Dtype) -> Result<Array> {
    let n = (b * len * c) as usize;
    Ok(Array::from_slice(&vec![0.0f32; n], &[b, len, c]).as_dtype(dtype)?)
}

#[derive(Debug)]
enum HorizGroup<const N: usize> {
    Separate([Projection; N]),
    Fused { proj: Projection, widths: [i32; N] },
}

fn dense_parts(p: &Projection) -> Option<(&Array, Option<&Array>)> {
    match p {
        Projection::Dense { weight, bias } => Some((weight, bias.as_ref())),
        _ => None,
    }
}

fn quantized_parts(p: &Projection) -> Option<&QuantizedLinear> {
    match p {
        Projection::Quantized(q) => Some(q),
        _ => None,
    }
}

fn proj_out_shape(p: &Projection) -> Result<[i32; 2]> {
    match p {
        Projection::Dense { weight, .. } => {
            let s = weight.shape();
            if s.len() != 2 {
                return Err(Error::Config(format!(
                    "expected rank-2 projection, got {s:?}"
                )));
            }
            Ok([s[0], s[1]])
        }
        Projection::Adapted(a) => {
            let s = a.base_shape();
            if s.len() != 2 {
                return Err(Error::Config(format!(
                    "expected rank-2 adapted projection, got {s:?}"
                )));
            }
            Ok([s[0], s[1]])
        }
        Projection::Quantized(q) => {
            let s = q.scales.shape();
            if s.len() != 2 {
                return Err(Error::Config(format!(
                    "expected rank-2 quantized projection scales, got {s:?}"
                )));
            }
            Ok([s[0], s[1] * q.group_size])
        }
        Projection::Native(n) => Ok(n.shape()),
        Projection::Prism(_) => Err(Error::Unsupported(
            "Prism projection has no standalone dense constituent shape".into(),
        )),
    }
}

/// Take a view of output rows, retaining packed codes and their original affine grid.
fn projection_rows(proj: &Projection, start: i32, end: i32) -> Result<Projection> {
    use mlx_rs::ops::indexing::TryIndexOp;
    let rows = |array: &Array| array.try_index(start..end);
    Ok(match proj {
        Projection::Dense { weight, bias } => Projection::Dense {
            weight: rows(weight)?,
            bias: bias.as_ref().map(rows).transpose()?,
        },
        Projection::Quantized(q) => Projection::Quantized(QuantizedLinear {
            weight: rows(&q.weight)?,
            scales: rows(&q.scales)?,
            biases: rows(&q.biases)?,
            bias: q.bias.as_ref().map(rows).transpose()?,
            group_size: q.group_size,
            bits: q.bits,
        }),
        _ => return Err(Error::Config("unsupported fused projection base".into())),
    })
}

fn can_fuse_projections(parts: &[&Projection]) -> bool {
    let Some(first) = parts.first().copied() else {
        return false;
    };
    if let Some((w0, b0)) = dense_parts(first) {
        if w0.ndim() != 2 || w0.shape()[0] <= 0 || w0.shape()[1] <= 0 {
            return false;
        }
        if let Some(b) = b0 {
            if b.ndim() != 1 || b.shape()[0] != w0.shape()[0] {
                return false;
            }
        }
        return parts[1..].iter().all(|p| {
            let Some((w, b)) = dense_parts(p) else {
                return false;
            };
            if w.ndim() != 2
                || w.shape()[0] <= 0
                || w.shape()[1] != w0.shape()[1]
                || w.dtype() != w0.dtype()
            {
                return false;
            }
            match (b0, b) {
                (None, None) => true,
                (Some(b0), Some(b)) => {
                    b.ndim() == 1 && b.shape()[0] == w.shape()[0] && b.dtype() == b0.dtype()
                }
                _ => false,
            }
        });
    }
    if let Some(q0) = quantized_parts(first) {
        let ws0 = q0.weight.shape();
        let ss0 = q0.scales.shape();
        if ws0.len() != 2
            || ss0.len() != 2
            || ws0[0] <= 0
            || ws0[0] != ss0[0]
            || q0.biases.shape() != ss0
        {
            return false;
        }
        if let Some(b) = &q0.bias {
            if b.ndim() != 1 || b.shape()[0] != ws0[0] {
                return false;
            }
        }
        return parts[1..].iter().all(|p| {
            let Some(q) = quantized_parts(p) else {
                return false;
            };
            let ws = q.weight.shape();
            let ss = q.scales.shape();
            if q.group_size != q0.group_size
                || q.bits != q0.bits
                || ws.len() != 2
                || ss.len() != 2
                || ws[0] <= 0
                || ws[0] != ss[0]
                || ws[1] != ws0[1]
                || ss[1] != ss0[1]
                || q.biases.shape() != ss
                || q.weight.dtype() != q0.weight.dtype()
                || q.scales.dtype() != q0.scales.dtype()
                || q.biases.dtype() != q0.biases.dtype()
            {
                return false;
            }
            match (&q0.bias, &q.bias) {
                (None, None) => true,
                (Some(b0), Some(b)) => {
                    b.ndim() == 1 && b.shape()[0] == ws[0] && b.dtype() == b0.dtype()
                }
                _ => false,
            }
        });
    }
    false
}

fn clear_projection_adapter(proj: &mut Projection) -> Result<bool> {
    match proj {
        Projection::Adapted(adapted) => {
            let had = !adapted.adapters().is_empty();
            adapted.clear_adapters();
            *proj = Projection::from_adaptable_linear(adapted)?;
            Ok(had)
        }
        _ => Ok(false),
    }
}

impl<const N: usize> HorizGroup<N> {
    fn from_parts(parts: [Projection; N]) -> Result<Self> {
        let refs: [&Projection; N] = std::array::from_fn(|i| &parts[i]);
        if force_unfused_projections() || !can_fuse_projections(&refs) {
            return Ok(Self::Separate(parts));
        }
        let widths: [i32; N] = std::array::from_fn(|i| match &parts[i] {
            Projection::Dense { weight, .. } => weight.shape()[0],
            Projection::Quantized(q) => q.weight.shape()[0],
            _ => unreachable!("guarded by can_fuse_projections"),
        });
        if dense_parts(&parts[0]).is_some() {
            let weights: Vec<Array> = parts
                .iter()
                .map(|p| match p {
                    Projection::Dense { weight, .. } => weight.clone(),
                    _ => unreachable!(),
                })
                .collect();
            let w_refs: Vec<&Array> = weights.iter().collect();
            let weight = concatenate_axis(&w_refs, 0)?;
            let bias = if matches!(&parts[0], Projection::Dense { bias: Some(_), .. }) {
                let biases: Vec<Array> = parts
                    .into_iter()
                    .map(|p| match p {
                        Projection::Dense { bias: Some(b), .. } => b,
                        _ => unreachable!(),
                    })
                    .collect();
                let b_refs: Vec<&Array> = biases.iter().collect();
                Some(concatenate_axis(&b_refs, 0)?)
            } else {
                drop(parts);
                None
            };
            return Ok(Self::Fused {
                proj: Projection::Dense { weight, bias },
                widths,
            });
        }
        let qs: Vec<QuantizedLinear> = parts
            .into_iter()
            .map(|p| match p {
                Projection::Quantized(q) => q,
                _ => unreachable!(),
            })
            .collect();
        let group_size = qs[0].group_size;
        let bits = qs[0].bits;
        let w_refs: Vec<&Array> = qs.iter().map(|q| &q.weight).collect();
        let s_refs: Vec<&Array> = qs.iter().map(|q| &q.scales).collect();
        let b_refs: Vec<&Array> = qs.iter().map(|q| &q.biases).collect();
        let weight = concatenate_axis(&w_refs, 0)?;
        let scales = concatenate_axis(&s_refs, 0)?;
        let biases = concatenate_axis(&b_refs, 0)?;
        let bias = if qs[0].bias.is_some() {
            let lb_refs: Vec<&Array> = qs.iter().map(|q| q.bias.as_ref().unwrap()).collect();
            Some(concatenate_axis(&lb_refs, 0)?)
        } else {
            None
        };
        Ok(Self::Fused {
            proj: Projection::Quantized(QuantizedLinear {
                weight,
                scales,
                biases,
                group_size,
                bits,
                bias,
            }),
            widths,
        })
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::Separate(parts) => {
                for p in parts {
                    p.push_arrays(out);
                }
            }
            Self::Fused { proj, .. } => proj.push_arrays(out),
        }
    }

    fn push_adapter_arrays(&self, out: &mut Vec<Array>) {
        if let Self::Separate(parts) = self {
            for p in parts {
                p.push_adapter_arrays(out);
            }
        }
    }

    fn forward_split(&self, x: &Array, precision: PrecisionProfile) -> Result<[Array; N]> {
        match self {
            Self::Separate(parts) => {
                let mut outs = Vec::with_capacity(N);
                for p in parts {
                    outs.push(precision.project(p, x)?);
                }
                Ok(outs.try_into().unwrap_or_else(|_| unreachable!()))
            }
            Self::Fused { proj, widths } => {
                let total = precision.project(proj, x)?;
                if N == 1 {
                    return Ok(vec![total].try_into().unwrap_or_else(|_| unreachable!()));
                }
                let mut ends = Vec::with_capacity(N - 1);
                let mut acc = 0i32;
                for &w in &widths[..N - 1] {
                    acc += w;
                    ends.push(acc);
                }
                let axis = total.ndim() as i32 - 1;
                let parts = split_sections(&total, &ends, axis)?;
                Ok(parts.try_into().unwrap_or_else(|_| unreachable!()))
            }
        }
    }

    fn member_shape(&self, idx: usize) -> Result<[i32; 2]> {
        match self {
            Self::Separate(parts) => proj_out_shape(&parts[idx]),
            Self::Fused { proj, widths } => {
                let [_, in_features] = proj_out_shape(proj)?;
                Ok([widths[idx], in_features])
            }
        }
    }

    fn get(&self, idx: usize, name: &str) -> Result<&Projection> {
        match self {
            Self::Separate(parts) => Ok(&parts[idx]),
            Self::Fused { .. } => Err(Error::Config(format!(
                "projection `{name}` is horizontally fused without an individual adapter"
            ))),
        }
    }

    fn ensure_separate(&mut self) -> Result<&mut [Projection; N]> {
        if let Self::Fused { proj, widths } = self {
            let mut parts = Vec::with_capacity(N);
            let mut start = 0;
            for width in widths {
                parts.push(projection_rows(proj, start, start + *width)?);
                start += *width;
            }
            *self = Self::Separate(parts.try_into().unwrap_or_else(|_| unreachable!()));
        }
        match self {
            Self::Separate(parts) => Ok(parts),
            Self::Fused { .. } => unreachable!(),
        }
    }

    fn clear_adapters_and_refuse(&mut self, eval_out: &mut Vec<Array>) -> Result<()> {
        let mut had_any = false;
        if let Self::Separate(parts) = self {
            for p in parts.iter_mut() {
                had_any |= clear_projection_adapter(p)?;
            }
            if !force_unfused_projections() {
                let refs: [&Projection; N] = std::array::from_fn(|i| &parts[i]);
                if can_fuse_projections(&refs) {
                    let placeholder: [Projection; N] = std::array::from_fn(|_| Projection::Dense {
                        weight: Array::zeros::<f32>(&[0, 0]).expect("placeholder"),
                        bias: None,
                    });
                    let Self::Separate(parts) =
                        std::mem::replace(self, Self::Separate(placeholder))
                    else {
                        unreachable!();
                    };
                    *self = Self::from_parts(parts)?;
                    if had_any || matches!(self, Self::Fused { .. }) {
                        self.push_arrays(eval_out);
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum DeltaInMember {
    Qkv = 0,
    Z = 1,
    A = 2,
    B = 3,
}

#[derive(Debug)]
enum DeltaInProj {
    FusedAll(HorizGroup<4>),
    Paired {
        qkvz: HorizGroup<2>,
        ab: HorizGroup<2>,
    },
}

impl DeltaInProj {
    fn from_parts([qkv, z, a, b]: [Projection; 4]) -> Result<Self> {
        if !force_unfused_projections() && can_fuse_projections(&[&qkv, &z, &a, &b]) {
            Ok(Self::FusedAll(HorizGroup::from_parts([qkv, z, a, b])?))
        } else {
            Ok(Self::Paired {
                qkvz: HorizGroup::from_parts([qkv, z])?,
                ab: HorizGroup::from_parts([a, b])?,
            })
        }
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::FusedAll(g) => g.push_arrays(out),
            Self::Paired { qkvz, ab } => {
                qkvz.push_arrays(out);
                ab.push_arrays(out);
            }
        }
    }

    fn push_adapter_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::FusedAll(g) => g.push_adapter_arrays(out),
            Self::Paired { qkvz, ab } => {
                qkvz.push_adapter_arrays(out);
                ab.push_adapter_arrays(out);
            }
        }
    }

    fn forward_split(&self, x: &Array, precision: PrecisionProfile) -> Result<[Array; 4]> {
        match self {
            Self::FusedAll(g) => g.forward_split(x, precision),
            Self::Paired { qkvz, ab } => {
                let [qkv, z] = qkvz.forward_split(x, precision)?;
                let [a, b] = ab.forward_split(x, precision)?;
                Ok([qkv, z, a, b])
            }
        }
    }

    fn member_shape(&self, member: DeltaInMember) -> Result<[i32; 2]> {
        match self {
            Self::FusedAll(g) => g.member_shape(member as usize),
            Self::Paired { qkvz, ab } => match member {
                DeltaInMember::Qkv => qkvz.member_shape(0),
                DeltaInMember::Z => qkvz.member_shape(1),
                DeltaInMember::A => ab.member_shape(0),
                DeltaInMember::B => ab.member_shape(1),
            },
        }
    }

    fn get(&self, member: DeltaInMember, name: &str) -> Result<&Projection> {
        match self {
            Self::FusedAll(g) => g.get(member as usize, name),
            Self::Paired { qkvz, ab } => match member {
                DeltaInMember::Qkv => qkvz.get(0, name),
                DeltaInMember::Z => qkvz.get(1, name),
                DeltaInMember::A => ab.get(0, name),
                DeltaInMember::B => ab.get(1, name),
            },
        }
    }

    fn unfuse_target(&mut self, member: DeltaInMember) -> Result<&mut Projection> {
        if let Self::FusedAll(group) = self {
            match group {
                HorizGroup::Fused { proj, widths } => {
                    let cut = widths[0] + widths[1];
                    let qkvz = projection_rows(proj, 0, cut)?;
                    let ab = projection_rows(proj, cut, cut + widths[2] + widths[3])?;
                    *self = Self::Paired {
                        qkvz: HorizGroup::Fused {
                            proj: qkvz,
                            widths: [widths[0], widths[1]],
                        },
                        ab: HorizGroup::Fused {
                            proj: ab,
                            widths: [widths[2], widths[3]],
                        },
                    };
                }
                HorizGroup::Separate(_) => {
                    let placeholder =
                        HorizGroup::Separate(std::array::from_fn(|_| Projection::Dense {
                            weight: Array::zeros::<f32>(&[0, 0]).expect("placeholder"),
                            bias: None,
                        }));
                    let Self::FusedAll(HorizGroup::Separate([qkv, z, a, b])) =
                        std::mem::replace(self, Self::FusedAll(placeholder))
                    else {
                        unreachable!();
                    };
                    *self = Self::Paired {
                        qkvz: HorizGroup::Separate([qkv, z]),
                        ab: HorizGroup::Separate([a, b]),
                    };
                }
            }
        }
        let Self::Paired { qkvz, ab } = self else {
            unreachable!();
        };
        match member {
            DeltaInMember::Qkv => Ok(&mut qkvz.ensure_separate()?[0]),
            DeltaInMember::Z => Ok(&mut qkvz.ensure_separate()?[1]),
            DeltaInMember::A => Ok(&mut ab.ensure_separate()?[0]),
            DeltaInMember::B => Ok(&mut ab.ensure_separate()?[1]),
        }
    }

    fn clear_adapters_and_refuse(&mut self, eval_out: &mut Vec<Array>) -> Result<()> {
        match self {
            Self::FusedAll(g) => g.clear_adapters_and_refuse(eval_out),
            Self::Paired { qkvz, ab } => {
                // Clear adapters directly on the inner projections first so we can check 4-way
                // fusion in one `concatenate_axis` without materializing throwaway 2-way pairs.
                let mut had_any = false;
                if let HorizGroup::Separate(parts) = qkvz {
                    for p in parts.iter_mut() {
                        had_any |= clear_projection_adapter(p)?;
                    }
                }
                if let HorizGroup::Separate(parts) = ab {
                    for p in parts.iter_mut() {
                        had_any |= clear_projection_adapter(p)?;
                    }
                }
                let can_fuse_all = !force_unfused_projections()
                    && match (&*qkvz, &*ab) {
                        (HorizGroup::Separate([p0, p1]), HorizGroup::Separate([p2, p3])) => {
                            can_fuse_projections(&[p0, p1, p2, p3])
                        }
                        (HorizGroup::Fused { proj: p0, .. }, HorizGroup::Separate([p2, p3])) => {
                            can_fuse_projections(&[p0, p2, p3])
                        }
                        (HorizGroup::Separate([p0, p1]), HorizGroup::Fused { proj: p2, .. }) => {
                            can_fuse_projections(&[p0, p1, p2])
                        }
                        (
                            HorizGroup::Fused { proj: p0, .. },
                            HorizGroup::Fused { proj: p1, .. },
                        ) => can_fuse_projections(&[p0, p1]),
                    };
                if can_fuse_all {
                    let placeholder = || {
                        HorizGroup::Separate([
                            Projection::Dense {
                                weight: Array::zeros::<f32>(&[0, 0]).expect("placeholder"),
                                bias: None,
                            },
                            Projection::Dense {
                                weight: Array::zeros::<f32>(&[0, 0]).expect("placeholder"),
                                bias: None,
                            },
                        ])
                    };
                    let Self::Paired { qkvz, ab } = std::mem::replace(
                        self,
                        Self::Paired {
                            qkvz: placeholder(),
                            ab: placeholder(),
                        },
                    ) else {
                        unreachable!();
                    };
                    let fused = match (qkvz, ab) {
                        (HorizGroup::Separate([p0, p1]), HorizGroup::Separate([p2, p3])) => {
                            HorizGroup::from_parts([p0, p1, p2, p3])?
                        }
                        (
                            HorizGroup::Fused {
                                proj: p0,
                                widths: w0,
                            },
                            HorizGroup::Separate([p2, p3]),
                        ) => {
                            let HorizGroup::Fused {
                                proj,
                                widths: [_, w2, w3],
                            } = HorizGroup::from_parts([p0, p2, p3])?
                            else {
                                unreachable!("guarded by can_fuse_projections");
                            };
                            HorizGroup::Fused {
                                proj,
                                widths: [w0[0], w0[1], w2, w3],
                            }
                        }
                        (
                            HorizGroup::Separate([p0, p1]),
                            HorizGroup::Fused {
                                proj: p2,
                                widths: w1,
                            },
                        ) => {
                            let HorizGroup::Fused {
                                proj,
                                widths: [w0, w2, _],
                            } = HorizGroup::from_parts([p0, p1, p2])?
                            else {
                                unreachable!("guarded by can_fuse_projections");
                            };
                            HorizGroup::Fused {
                                proj,
                                widths: [w0, w2, w1[0], w1[1]],
                            }
                        }
                        (
                            HorizGroup::Fused {
                                proj: p0,
                                widths: w0,
                            },
                            HorizGroup::Fused {
                                proj: p1,
                                widths: w1,
                            },
                        ) => {
                            let HorizGroup::Fused { proj, .. } = HorizGroup::from_parts([p0, p1])?
                            else {
                                unreachable!("guarded by can_fuse_projections");
                            };
                            HorizGroup::Fused {
                                proj,
                                widths: [w0[0], w0[1], w1[0], w1[1]],
                            }
                        }
                    };
                    fused.push_arrays(eval_out);
                    *self = Self::FusedAll(fused);
                    return Ok(());
                }
                let _ = had_any;
                qkvz.clear_adapters_and_refuse(eval_out)?;
                ab.clear_adapters_and_refuse(eval_out)?;
                Ok(())
            }
        }
    }
}

/// The Gated DeltaNet linear-attention layer (`Qwen3_5GatedDeltaNet`).
///
/// The Qwen3.6 checkpoint splits the input projection **four ways** — `in_proj_qkv` (fused q‖k‖v,
/// the only part the short conv mixes), `in_proj_z` (the output gate), and the per-value-head
/// `in_proj_a` / `in_proj_b` (decay / delta-strength) — fused horizontally at load time when
/// compatible. After the conv, q/k/v are a **contiguous** split of the `[key_dim, key_dim,
/// value_dim]` channels (no head interleaving).
#[derive(Debug)]
struct GatedDeltaNet {
    precision: PrecisionProfile,
    in_proj: DeltaInProj,
    conv_weight: Array, // [conv_dim, K]
    a_log: Array,       // [Hv]
    dt_bias: Array,     // [Hv]
    norm_weight: Array, // [Dv] (RMSNormGated; loaded directly, ones-centered)
    out_proj: Projection,
    num_k_heads: i32,
    num_v_heads: i32,
    head_k_dim: i32,
    head_v_dim: i32,
    value_dim: i32,
    conv_dim: i32,
    conv_kernel: i32,
    eps: f32,
}

impl GatedDeltaNet {
    fn normalize_output(&self, x: &Array, gate: &Array) -> Result<Array> {
        self.precision
            .gated_norm(x, &self.norm_weight, gate, self.eps)
    }

    fn project_conv_inputs(&self, x: &Array) -> Result<(Array, Dtype, Array, Array, Array)> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let [mixed, z_flat, a_in, b_in] = self.in_proj.forward_split(x, self.precision)?;
        let dt = mixed.dtype();
        let z = z_flat.reshape(&[b, s, self.num_v_heads, self.head_v_dim])?;
        Ok((mixed, dt, z, a_in, b_in))
    }

    fn prepare_recurrence_inputs(
        &self,
        conv_out: &Array,
        a_in: &Array,
        b_in: &Array,
        b: i32,
        s: i32,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        prepare_gdn_recurrence_inputs(
            conv_out,
            a_in,
            b_in,
            &self.a_log,
            &self.dt_bias,
            b,
            s,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            matches!(
                self.precision,
                PrecisionProfile::SenseNovaFrozenHf | PrecisionProfile::Qwen4 { .. }
            ),
            self.precision != PrecisionProfile::Native,
            self.precision == PrecisionProfile::Native,
        )
    }

    fn finish_output(&self, y: &Array, z: &Array, b: i32, s: i32) -> Result<Array> {
        let out = self.normalize_output(y, z)?;
        self.precision
            .project(&self.out_proj, &out.reshape(&[b, s, self.value_dim])?)
    }

    fn forward(&self, x: &Array, cache: &mut DeltaNetCache) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let part = step_profile::part("DeltaNet: projections");
        let (mixed, dt, z, a_in, b_in) = self.project_conv_inputs(x)?;
        step_profile::end(part, &[&mixed, &z, &a_in, &b_in])?;

        // Short conv over the q‖k‖v channels (only these are convolved), seeded by the cache tail,
        // then a *contiguous* split into q [key_dim] ‖ k [key_dim] ‖ v [value_dim] and reshape to heads.
        let conv_state = match &cache.conv_state {
            Some(cs) => cs.clone(),
            None => zeros3(b, self.conv_kernel - 1, self.conv_dim, dt)?,
        };
        // A tree verify forward (feature SW-F328) convolves each row over its own branch.
        let tree = cache.armed_tree();
        let part = step_profile::part("DeltaNet: convolution");
        let (conv_out, conv) = match &tree {
            Some(plan) => {
                let windows = tree_conv_windows(plan, self.conv_kernel);
                let (out, cat) = self.precision.convolve_tree(
                    &mixed,
                    &self.conv_weight,
                    &conv_state,
                    plan,
                    &windows,
                )?;
                (out, Err((cat, windows)))
            }
            None => {
                let (out, trace) =
                    self.precision
                        .convolve(&mixed, &self.conv_weight, &conv_state)?;
                (out, Ok(trace))
            }
        };
        step_profile::end(part, &[&conv_out])?;
        let part = step_profile::part("DeltaNet: preparation");
        let (q32, k32, v32, g32, beta32) =
            self.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s)?;
        step_profile::end(part, &[&q32, &k32, &v32, &g32, &beta32])?;
        let part = step_profile::part("DeltaNet: recurrence");
        let y = match conv {
            Ok(trace) => cache.advance(trace, &q32, &k32, &v32, &g32, &beta32)?,
            Err((cat, windows)) => {
                cache.advance_tree(cat, windows, &q32, &k32, &v32, &g32, &beta32)?
            }
        };
        step_profile::end(part, &[&y])?;

        // Gated RMS-norm with z (back in the layer dtype), then the output projection.
        let part = step_profile::part("DeltaNet: output");
        let out = self.finish_output(&y, &z, b, s)?;
        step_profile::end(part, &[&out])?;
        Ok(out)
    }

    /// Batched forward for continuous batching (`caches.len() == B`): linear projections and the
    /// conv/delta recurrence run batched across all slots, updating each slot's independent
    /// [`DeltaNetCache`] with its `[1, ...]` tail and state.
    fn forward_per_seq(&self, x: &Array, caches: &mut [&mut DeltaNetCache]) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        if caches.len() != b as usize {
            return Err(Error::Msg(format!(
                "GatedDeltaNet::forward_per_seq: {} caches for batch {b}",
                caches.len()
            )));
        }
        let (mixed, dt, z, a_in, b_in) = self.project_conv_inputs(x)?;

        let mut zero_conv: Option<Array> = None;
        let mut zero_ssm: Option<Array> = None;
        let mut conv_parts = Vec::with_capacity(caches.len());
        let mut ssm_parts = Vec::with_capacity(caches.len());
        for c in caches.iter() {
            let cs = match &c.conv_state {
                Some(cs) => cs.clone(),
                None => match &zero_conv {
                    Some(z) => z.clone(),
                    None => {
                        let z = zeros3(1, self.conv_kernel - 1, self.conv_dim, dt)?;
                        zero_conv = Some(z.clone());
                        z
                    }
                },
            };
            let ss = match &c.ssm_state {
                Some(ss) => ss.clone(),
                None => match &zero_ssm {
                    Some(z) => z.clone(),
                    None => {
                        let z = Array::zeros::<f32>(&[
                            1,
                            self.num_v_heads,
                            self.head_v_dim,
                            self.head_k_dim,
                        ])?;
                        zero_ssm = Some(z.clone());
                        z
                    }
                },
            };
            conv_parts.push(cs);
            ssm_parts.push(ss);
        }
        let conv_state = if conv_parts.len() == 1 {
            conv_parts.pop().expect("len 1")
        } else {
            let refs: Vec<&Array> = conv_parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };
        let ssm_state = if ssm_parts.len() == 1 {
            ssm_parts.pop().expect("len 1")
        } else {
            let refs: Vec<&Array> = ssm_parts.iter().collect();
            concatenate_axis(&refs, 0)?
        };

        let any_recording = caches.iter().any(|c| c.is_recording());
        if any_recording {
            for c in caches.iter() {
                c.check_recording_capacity(s)?;
            }
        }
        let (conv_out, trace) = self
            .precision
            .convolve(&mixed, &self.conv_weight, &conv_state)?;
        let (q32, k32, v32, g32, beta32) =
            self.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s)?;
        let (y, next_ssm, states_opt) = if any_recording && s > 1 {
            let (y, next_ssm, states) = gated_delta_recurrence_checkpointed(
                &q32,
                &k32,
                &v32,
                &g32,
                &beta32,
                Some(&ssm_state),
            )?;
            (y, next_ssm, Some(states))
        } else {
            let (y, next_ssm) =
                gated_delta_recurrence(&q32, &k32, &v32, &g32, &beta32, Some(&ssm_state))?;
            let states = if any_recording {
                Some(next_ssm.expand_dims(1)?)
            } else {
                None
            };
            (y, next_ssm, states)
        };
        let next_conv = trace.tail_after(s - 1)?;

        let (next_convs, next_ssms) = if b == 1 {
            (vec![next_conv], vec![next_ssm])
        } else {
            (split(&next_conv, b, 0)?, split(&next_ssm, b, 0)?)
        };
        if let Some(states) = states_opt {
            let per_seq_states = if b == 1 {
                vec![states]
            } else {
                split(&states, b, 0)?
            };
            for (bi, (c, ((tail, state), step_states))) in caches
                .iter_mut()
                .zip(next_convs.into_iter().zip(next_ssms).zip(per_seq_states))
                .enumerate()
            {
                if c.is_recording() {
                    c.record_batched_step(
                        trace.slice_batch(bi as i32)?,
                        step_states,
                        tail,
                        state,
                        s,
                    )?;
                } else {
                    c.update(tail, state, s);
                }
            }
        } else {
            for (c, (tail, state)) in caches.iter_mut().zip(next_convs.into_iter().zip(next_ssms)) {
                c.update(tail, state, s);
            }
        }
        self.finish_output(&y, &z, b, s)
    }
}

/// The gated full-attention layer (`Qwen3NextAttention`).
#[derive(Debug)]
struct Qwen35Attention {
    precision: PrecisionProfile,
    qkv: HorizGroup<3>, // [q_proj, k_proj, v_proj] (q_proj = queries ‖ gate)
    o_proj: Projection,
    q_norm: Array,
    k_norm: Array,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
    /// Picks the tokens each query attends to (Qwen4); `None` attends to all of them.
    index: Option<qwen4::SparseIndex>,
}

impl Qwen35Attention {
    fn project_qkv_gate(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
    ) -> Result<(Array, Array, Array, Array, i32, i32)> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);

        let [qg_flat, k_flat, v_flat] = self.qkv.forward_split(x, self.precision)?;
        let qg = qg_flat.reshape(&[b, s, self.num_heads, 2 * self.head_dim])?;
        let qp = split_sections(&qg, &[self.head_dim], 3)?;
        let q = self.precision.norm(&qp[0], &self.q_norm, self.eps)?; // [B,S,H,hd]
        let gate = qp[1].reshape(&[b, s, self.num_heads * self.head_dim])?;

        let k = self.precision.norm(
            &k_flat.reshape(&[b, s, self.num_kv_heads, self.head_dim])?,
            &self.k_norm,
            self.eps,
        )?;
        let v = v_flat.reshape(&[b, s, self.num_kv_heads, self.head_dim])?;

        // Partial RoPE (NeoX), then transpose into head-major [B,H,S,hd].
        let q = apply_rope(&q, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = apply_rope(&k, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        Ok((q, k, v, gate, b, s))
    }

    fn finish_output(&self, out: &Array, gate: &Array, b: i32, s: i32) -> Result<Array> {
        let part = step_profile::part("attention: output");
        let merged =
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, s, self.num_heads * self.head_dim])?;
        // Output gate: multiply by sigmoid(gate) before the output projection.
        // Qwen4's is computed in f32 and rounded once, as Transformers does.
        let fp32 = self.precision.is_qwen4();
        let gated = match (use_compiled_epilogues(), fp32) {
            (true, true) => {
                with_qwen35_compiled(|ops| ops.sigmoid_mul_fp32.call_mut((&merged, gate)))?
            }
            (true, false) => with_qwen35_compiled(|ops| ops.sigmoid_mul.call_mut((&merged, gate)))?,
            (false, true) => multiply(&merged, &sigmoid_fp32(gate)?)?,
            (false, false) => multiply(&merged, &sigmoid(gate)?)?,
        };
        let out = self.precision.project(&self.o_proj, &gated)?;
        step_profile::end(part, &[&out])?;
        Ok(out)
    }

    fn forward(&self, x: &Array, cos: &Array, sin: &Array, cache: &mut AttnKv) -> Result<Array> {
        let part = step_profile::part("attention: projections and cache");
        let (q, k, v, gate, b, s) = self.project_qkv_gate(x, cos, sin)?;
        let (k_all, v_all) = cache.update(&k, &v)?;
        step_profile::end(part, &[&q, &k_all, &v_all, &gate])?;
        if let Some(index) = &self.index {
            let state = cache.index.as_mut().ok_or_else(no_index)?;
            let part = step_profile::part("attention: index and selected tokens");
            let projected = index.project(x)?;
            let out = index.attend(
                &projected,
                &q,
                &k_all,
                &v_all,
                (cos, sin),
                self.scale,
                state,
            )?;
            step_profile::end(part, &[&out])?;
            return self.finish_output(&out, &gate, b, s);
        }
        // A tree verify forward (feature SW-F328) attends through its ancestor-only mask.
        let mask = cache
            .tree_mask
            .as_ref()
            .map_or(AttnMask::Causal, AttnMask::Additive);
        let part = step_profile::part("attention: all tokens");
        let out = sdpa_capped(&q, &k_all, &v_all, self.scale, None, mask)?; // [B,H,S,hd]
        step_profile::end(part, &[&out])?;
        self.finish_output(&out, &gate, b, s)
    }

    /// Batched projections and output gate, with per-sequence KV cache updates and attention over
    /// each slot's independent [`AttnKv`].
    fn forward_per_seq(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        caches: &mut [&mut AttnKv],
    ) -> Result<Array> {
        let (q, k, v, gate, b, s) = self.project_qkv_gate(x, cos, sin)?;
        if caches.len() != b as usize {
            return Err(Error::Msg(format!(
                "Qwen35Attention::forward_per_seq: {} caches for batch {b}",
                caches.len()
            )));
        }
        let (qs, ks, vs) = if b == 1 {
            (vec![q], vec![k], vec![v])
        } else {
            (split(&q, b, 0)?, split(&k, b, 0)?, split(&v, b, 0)?)
        };
        if let Some(index) = &self.index {
            let projected = qwen4::per_sequence(&index.project(x)?)?;
            let (cos, sin) = (qwen4::per_sequence(cos)?, qwen4::per_sequence(sin)?);
            let mut outs = Vec::with_capacity(caches.len());
            for (i, cache) in caches.iter_mut().enumerate() {
                let (k, v) = cache.update(&ks[i], &vs[i])?;
                let state = cache.index.as_mut().ok_or_else(no_index)?;
                let rotary = (&cos[i], &sin[i]);
                outs.push(index.attend(
                    &projected[i],
                    &qs[i],
                    &k,
                    &v,
                    rotary,
                    self.scale,
                    state,
                )?);
            }
            return self.finish_output(&qwen4::join(outs, 0)?, &gate, b, s);
        }
        let mut outs = Vec::with_capacity(caches.len());
        for (cache, ((qi, ki), vi)) in caches.iter_mut().zip(qs.into_iter().zip(ks).zip(vs)) {
            let (k_all, v_all) = cache.update(&ki, &vi)?;
            outs.push(sdpa_capped(
                &qi,
                &k_all,
                &v_all,
                self.scale,
                None,
                AttnMask::Causal,
            )?);
        }
        let out = if outs.len() == 1 {
            outs.into_iter().next().expect("len 1")
        } else {
            let refs: Vec<&Array> = outs.iter().collect();
            concatenate_axis(&refs, 0)?
        };
        self.finish_output(&out, &gate, b, s)
    }
}

fn no_index() -> Error {
    Error::Msg("qwen4: the cache belongs to a model without sparse attention".into())
}

/// Dense SwiGLU MLP (`Qwen3_5MLP`) — the 27B FFN and each 35B expert / shared expert.
#[derive(Debug)]
struct Mlp {
    gate_up: HorizGroup<2>,
    down: Projection,
}

impl Mlp {
    fn forward(&self, x: &Array, precision: PrecisionProfile) -> Result<Array> {
        let act = if precision.uses_decode_kernels() {
            match &self.gate_up {
                HorizGroup::Fused { proj, widths } if widths[0] == widths[1] => {
                    let total = precision.project(proj, x)?;
                    let fused = if precision == PrecisionProfile::Native {
                        decode_kernels::silu_times_native(&total, None)?
                    } else {
                        decode_kernels::silu_times(&total, None)?
                    };
                    match fused {
                        Some(out) => out,
                        None => {
                            let axis = total.ndim() as i32 - 1;
                            let parts = split_sections(&total, &[widths[0]], axis)?;
                            Self::swiglu_fallback(&parts[0], &parts[1], precision)?
                        }
                    }
                }
                _ => {
                    let [gate, up] = self.gate_up.forward_split(x, precision)?;
                    let fused = if precision == PrecisionProfile::Native {
                        decode_kernels::silu_times_native(&gate, Some(&up))?
                    } else {
                        decode_kernels::silu_times(&gate, Some(&up))?
                    };
                    match fused {
                        Some(out) => out,
                        None => Self::swiglu_fallback(&gate, &up, precision)?,
                    }
                }
            }
        } else {
            let [gate, up] = self.gate_up.forward_split(x, precision)?;
            Self::swiglu_fallback(&gate, &up, precision)?
        };
        precision.project(&self.down, &act)
    }

    fn swiglu_fallback(gate: &Array, up: &Array, precision: PrecisionProfile) -> Result<Array> {
        if use_compiled_epilogues() {
            with_qwen35_compiled(|ops| {
                if precision == PrecisionProfile::Native {
                    ops.swiglu_native.call_mut((gate, up))
                } else {
                    ops.swiglu_frozen_hf.call_mut((gate, up))
                }
            })
        } else {
            let g = precision.silu(gate)?;
            Ok(multiply(&g, up)?)
        }
    }
}

/// The per-layer FFN: a dense SwiGLU (27B) or a sparse MoE block (35B-A3B).
///
/// The MoE block is the crate's shared [`SparseMoe`] (sc-24440): a softmax router over the stacked
/// experts (top-`experts_per_tok` per token, weights renormalized to sum to 1) plus an always-on
/// **sigmoid-gated** shared expert, routed and dispatched on the device.
#[derive(Debug)]
enum Ffn {
    Dense(Mlp),
    Moe(SparseMoe),
}

impl Ffn {
    fn forward(&self, x: &Array, precision: PrecisionProfile) -> Result<Array> {
        match self {
            Ffn::Dense(m) => m.forward(x, precision),
            Ffn::Moe(m) => m.forward(x),
        }
    }
}

#[derive(Debug)]
enum Mixer {
    Delta(GatedDeltaNet),
    Attn(Qwen35Attention),
}

/// How a layer's mixer and FFN read from and write to the residual stream.
#[derive(Debug)]
enum Residual {
    Normed {
        input_ln: Array,
        post_ln: Array,
        routed: Option<RoutedBlock>,
    },
    /// Qwen4: several streams, mixed into each block's input.
    Streams {
        attention: Box<qwen4::StreamMixer>,
        ffn: Box<qwen4::StreamMixer>,
    },
}

#[derive(Debug)]
struct DecoderLayer {
    precision: PrecisionProfile,
    residual: Residual,
    mixer: Mixer,
    ffn: Ffn,
    eps: f32,
}

impl DecoderLayer {
    fn validate_adapter_target(
        &self,
        proj: core_llm::adapter::QwenLoraProjection,
    ) -> Result<[i32; 2]> {
        use core_llm::adapter::QwenLoraProjection as P;
        match proj {
            P::SelfAttnQProj | P::SelfAttnKProj | P::SelfAttnVProj | P::SelfAttnOProj => {
                let Mixer::Attn(attn) = &self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a full-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::SelfAttnQProj => attn.qkv.member_shape(0),
                    P::SelfAttnKProj => attn.qkv.member_shape(1),
                    P::SelfAttnVProj => attn.qkv.member_shape(2),
                    P::SelfAttnOProj => proj_out_shape(&attn.o_proj),
                    _ => unreachable!(),
                }
            }
            P::LinearAttnInProjQkv
            | P::LinearAttnInProjZ
            | P::LinearAttnInProjA
            | P::LinearAttnInProjB
            | P::LinearAttnOutProj => {
                let Mixer::Delta(delta) = &self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a linear-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::LinearAttnInProjQkv => delta.in_proj.member_shape(DeltaInMember::Qkv),
                    P::LinearAttnInProjZ => delta.in_proj.member_shape(DeltaInMember::Z),
                    P::LinearAttnInProjA => delta.in_proj.member_shape(DeltaInMember::A),
                    P::LinearAttnInProjB => delta.in_proj.member_shape(DeltaInMember::B),
                    P::LinearAttnOutProj => proj_out_shape(&delta.out_proj),
                    _ => unreachable!(),
                }
            }
            P::MlpSharedExpertGateProj | P::MlpSharedExpertUpProj | P::MlpSharedExpertDownProj => {
                proj_out_shape(self.projection(proj)?)
            }
            P::MlpExpertsGateUpProj | P::MlpExpertsDownProj => {
                let Ffn::Moe(m) = &self.ffn else {
                    return Err(Error::Config(format!(
                        "{} requires MoE experts",
                        proj.peft_suffix()
                    )));
                };
                m.expert_projection_shape(proj == P::MlpExpertsGateUpProj)
            }
            P::MlpGateProj | P::MlpUpProj | P::MlpDownProj => {
                let Ffn::Dense(mlp) = &self.ffn else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a dense MLP layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::MlpGateProj => mlp.gate_up.member_shape(0),
                    P::MlpUpProj => mlp.gate_up.member_shape(1),
                    P::MlpDownProj => proj_out_shape(&mlp.down),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn projection(&self, proj: core_llm::adapter::QwenLoraProjection) -> Result<&Projection> {
        use core_llm::adapter::QwenLoraProjection as P;
        match proj {
            P::SelfAttnQProj | P::SelfAttnKProj | P::SelfAttnVProj | P::SelfAttnOProj => {
                let Mixer::Attn(attn) = &self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a full-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::SelfAttnQProj => attn.qkv.get(0, proj.peft_suffix()),
                    P::SelfAttnKProj => attn.qkv.get(1, proj.peft_suffix()),
                    P::SelfAttnVProj => attn.qkv.get(2, proj.peft_suffix()),
                    P::SelfAttnOProj => Ok(&attn.o_proj),
                    _ => unreachable!(),
                }
            }
            P::LinearAttnInProjQkv
            | P::LinearAttnInProjZ
            | P::LinearAttnInProjA
            | P::LinearAttnInProjB
            | P::LinearAttnOutProj => {
                let Mixer::Delta(delta) = &self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a linear-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::LinearAttnInProjQkv => {
                        delta.in_proj.get(DeltaInMember::Qkv, proj.peft_suffix())
                    }
                    P::LinearAttnInProjZ => delta.in_proj.get(DeltaInMember::Z, proj.peft_suffix()),
                    P::LinearAttnInProjA => delta.in_proj.get(DeltaInMember::A, proj.peft_suffix()),
                    P::LinearAttnInProjB => delta.in_proj.get(DeltaInMember::B, proj.peft_suffix()),
                    P::LinearAttnOutProj => Ok(&delta.out_proj),
                    _ => unreachable!(),
                }
            }
            P::MlpSharedExpertGateProj | P::MlpSharedExpertUpProj | P::MlpSharedExpertDownProj => {
                let Ffn::Moe(m) = &self.ffn else {
                    return Err(Error::Config(format!(
                        "{} requires MoE experts",
                        proj.peft_suffix()
                    )));
                };
                Ok(match proj {
                    P::MlpSharedExpertGateProj => &m.shared.gate,
                    P::MlpSharedExpertUpProj => &m.shared.up,
                    P::MlpSharedExpertDownProj => &m.shared.down,
                    _ => unreachable!(),
                })
            }
            P::MlpExpertsGateUpProj | P::MlpExpertsDownProj => {
                Err(Error::Config("routed LoRA targets an expert bank".into()))
            }
            P::MlpGateProj | P::MlpUpProj | P::MlpDownProj => {
                let Ffn::Dense(mlp) = &self.ffn else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a dense MLP layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::MlpGateProj => mlp.gate_up.get(0, proj.peft_suffix()),
                    P::MlpUpProj => mlp.gate_up.get(1, proj.peft_suffix()),
                    P::MlpDownProj => Ok(&mlp.down),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn projection_mut(
        &mut self,
        proj: core_llm::adapter::QwenLoraProjection,
    ) -> Result<&mut Projection> {
        use core_llm::adapter::QwenLoraProjection as P;
        match proj {
            P::SelfAttnQProj | P::SelfAttnKProj | P::SelfAttnVProj | P::SelfAttnOProj => {
                let Mixer::Attn(attn) = &mut self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a full-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::SelfAttnQProj => Ok(&mut attn.qkv.ensure_separate()?[0]),
                    P::SelfAttnKProj => Ok(&mut attn.qkv.ensure_separate()?[1]),
                    P::SelfAttnVProj => Ok(&mut attn.qkv.ensure_separate()?[2]),
                    P::SelfAttnOProj => Ok(&mut attn.o_proj),
                    _ => unreachable!(),
                }
            }
            P::LinearAttnInProjQkv
            | P::LinearAttnInProjZ
            | P::LinearAttnInProjA
            | P::LinearAttnInProjB
            | P::LinearAttnOutProj => {
                let Mixer::Delta(delta) = &mut self.mixer else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a linear-attention layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::LinearAttnInProjQkv => delta.in_proj.unfuse_target(DeltaInMember::Qkv),
                    P::LinearAttnInProjZ => delta.in_proj.unfuse_target(DeltaInMember::Z),
                    P::LinearAttnInProjA => delta.in_proj.unfuse_target(DeltaInMember::A),
                    P::LinearAttnInProjB => delta.in_proj.unfuse_target(DeltaInMember::B),
                    P::LinearAttnOutProj => Ok(&mut delta.out_proj),
                    _ => unreachable!(),
                }
            }
            P::MlpSharedExpertGateProj | P::MlpSharedExpertUpProj | P::MlpSharedExpertDownProj => {
                let Ffn::Moe(m) = &mut self.ffn else {
                    return Err(Error::Config(format!(
                        "{} requires MoE experts",
                        proj.peft_suffix()
                    )));
                };
                Ok(match proj {
                    P::MlpSharedExpertGateProj => &mut m.shared.gate,
                    P::MlpSharedExpertUpProj => &mut m.shared.up,
                    P::MlpSharedExpertDownProj => &mut m.shared.down,
                    _ => unreachable!(),
                })
            }
            P::MlpExpertsGateUpProj | P::MlpExpertsDownProj => {
                Err(Error::Config("routed LoRA targets an expert bank".into()))
            }
            P::MlpGateProj | P::MlpUpProj | P::MlpDownProj => {
                let Ffn::Dense(mlp) = &mut self.ffn else {
                    return Err(Error::Config(format!(
                        "adapter projection `{}` requires a dense MLP layer",
                        proj.peft_suffix()
                    )));
                };
                match proj {
                    P::MlpGateProj => Ok(&mut mlp.gate_up.ensure_separate()?[0]),
                    P::MlpUpProj => Ok(&mut mlp.gate_up.ensure_separate()?[1]),
                    P::MlpDownProj => Ok(&mut mlp.down),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn clear_adapters_and_refuse(&mut self, eval_out: &mut Vec<Array>) -> Result<()> {
        match &mut self.mixer {
            Mixer::Delta(d) => {
                d.in_proj.clear_adapters_and_refuse(eval_out)?;
                clear_projection_adapter(&mut d.out_proj)?;
            }
            Mixer::Attn(a) => {
                a.qkv.clear_adapters_and_refuse(eval_out)?;
                clear_projection_adapter(&mut a.o_proj)?;
            }
        }
        if let Ffn::Dense(m) = &mut self.ffn {
            m.gate_up.clear_adapters_and_refuse(eval_out)?;
            clear_projection_adapter(&mut m.down)?;
        } else if let Ffn::Moe(m) = &mut self.ffn {
            clear_projection_adapter(&mut m.shared.gate)?;
            clear_projection_adapter(&mut m.shared.up)?;
            clear_projection_adapter(&mut m.shared.down)?;
            m.gate_up_lora = None;
            m.down_lora = None;
        }
        Ok(())
    }

    fn push_adapter_arrays(&self, out: &mut Vec<Array>) {
        match &self.mixer {
            Mixer::Delta(d) => {
                d.in_proj.push_adapter_arrays(out);
                d.out_proj.push_adapter_arrays(out);
            }
            Mixer::Attn(a) => {
                a.qkv.push_adapter_arrays(out);
                a.o_proj.push_adapter_arrays(out);
            }
        }
        if let Ffn::Dense(m) = &self.ffn {
            m.gate_up.push_adapter_arrays(out);
            m.down.push_adapter_arrays(out);
        } else if let Ffn::Moe(m) = &self.ffn {
            m.push_adapter_arrays(out);
        }
    }

    /// Fine-grained per-layer groups for [`Weights::materialize_groups`] so horizontally fused
    /// sources drop immediately after their sub-group finishes (SW-7358 AC2).
    fn push_param_groups(&self, out: &mut Vec<Vec<Array>>) {
        let (mut g_in, mut g_ffn) = (Vec::new(), Vec::new());
        match &self.residual {
            Residual::Normed {
                input_ln,
                post_ln,
                routed,
            } => {
                g_in.push(input_ln.clone());
                if let Some(block) = routed {
                    block.arrays(&mut g_in);
                }
                g_ffn.push(post_ln.clone());
            }
            Residual::Streams { attention, ffn } => {
                attention.push_arrays(&mut g_in);
                ffn.push_arrays(&mut g_ffn);
            }
        }
        let mut g_out = Vec::new();
        match &self.mixer {
            Mixer::Delta(d) => {
                d.in_proj.push_arrays(&mut g_in);
                g_in.extend([
                    d.conv_weight.clone(),
                    d.a_log.clone(),
                    d.dt_bias.clone(),
                    d.norm_weight.clone(),
                ]);
                d.out_proj.push_arrays(&mut g_out);
            }
            Mixer::Attn(a) => {
                a.qkv.push_arrays(&mut g_in);
                g_in.extend([a.q_norm.clone(), a.k_norm.clone()]);
                if let Some(index) = &a.index {
                    index.push_arrays(&mut g_in);
                }
                a.o_proj.push_arrays(&mut g_out);
            }
        }
        out.push(g_in);
        if !g_out.is_empty() {
            out.push(g_out);
        }
        match &self.ffn {
            Ffn::Dense(m) => {
                m.gate_up.push_arrays(&mut g_ffn);
                out.push(g_ffn);
                let mut g_down = Vec::new();
                m.down.push_arrays(&mut g_down);
                if !g_down.is_empty() {
                    out.push(g_down);
                }
            }
            Ffn::Moe(m) => {
                m.push_arrays(&mut g_ffn);
                out.push(g_ffn);
            }
        }
    }

    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35LayerCache,
    ) -> Result<Array> {
        self.forward_tapped(x, cos, sin, cache, &mut None)
    }

    /// [`Self::forward`] that keeps what its attention or DeltaNet read in `read`.
    fn forward_tapped(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35LayerCache,
        read: &mut Option<Array>,
    ) -> Result<Array> {
        self.around(x, |x| {
            *read = Some(x.clone());
            match (&self.mixer, cache) {
                (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => d.forward(x, c),
                (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => a.forward(x, cos, sin, c),
                _ => Err(Error::Msg("qwen3_5: cache/mixer type mismatch".into())),
            }
        })
    }

    /// `x` after this layer, whose mixer is `mix`.
    fn around(&self, x: &Array, mix: impl FnOnce(&Array) -> Result<Array>) -> Result<Array> {
        match &self.residual {
            Residual::Normed {
                input_ln,
                post_ln,
                routed,
            } => {
                let normed = |x: &Array, weight: &Array| {
                    let part = step_profile::part("layer norm");
                    let out = self.precision.norm(x, weight, self.eps)?;
                    step_profile::end(part, &[&out])?;
                    Ok::<_, Error>(out)
                };
                let attention = |x: &Array| mix(&normed(x, input_ln)?);
                let ffn = |x: &Array| self.ffn.forward(&normed(x, post_ln)?, self.precision);
                if let Some(block) = routed {
                    return block.forward(x, attention, ffn);
                }
                let h = add(x, attention(x)?)?;
                Ok(add(&h, ffn(&h)?)?)
            }
            Residual::Streams { attention, ffn } => {
                let (input, normed) = attention.read(x, self.eps)?;
                let h = attention.write(x, &normed, &mix(&input)?)?;
                let (input, normed) = ffn.read(&h, self.eps)?;
                ffn.write(&h, &normed, &self.ffn.forward(&input, self.precision)?)
            }
        }
    }

    fn forward_per_seq(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        caches: &mut [&mut Qwen35Cache],
        layer_idx: usize,
    ) -> Result<Array> {
        self.forward_per_seq_tapped(x, cos, sin, caches, layer_idx, &mut None)
    }

    fn forward_per_seq_tapped(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        caches: &mut [&mut Qwen35Cache],
        layer_idx: usize,
        read: &mut Option<Array>,
    ) -> Result<Array> {
        if matches!(
            self.residual,
            Residual::Normed {
                routed: Some(_),
                ..
            }
        ) {
            return Err(Error::Unsupported(
                "continuous batching does not support routed residual layers".into(),
            ));
        }
        self.around(x, |x| {
            *read = Some(x.clone());
            match &self.mixer {
                Mixer::Delta(d) => {
                    let mut slots: Vec<&mut DeltaNetCache> = Vec::with_capacity(caches.len());
                    for c in caches.iter_mut() {
                        match &mut c.layers[layer_idx] {
                            Qwen35LayerCache::Delta(slot) => slots.push(slot),
                            Qwen35LayerCache::Attn(_) => {
                                return Err(Error::Msg(
                                    "qwen3_5: cache/mixer type mismatch".into(),
                                ));
                            }
                        }
                    }
                    d.forward_per_seq(x, &mut slots)
                }
                Mixer::Attn(a) => {
                    let mut slots: Vec<&mut AttnKv> = Vec::with_capacity(caches.len());
                    for c in caches.iter_mut() {
                        match &mut c.layers[layer_idx] {
                            Qwen35LayerCache::Attn(slot) => slots.push(slot),
                            Qwen35LayerCache::Delta(_) => {
                                return Err(Error::Msg(
                                    "qwen3_5: cache/mixer type mismatch".into(),
                                ));
                            }
                        }
                    }
                    a.forward_per_seq(x, cos, sin, &mut slots)
                }
            }
        })
    }
}

/// A single full-attention layer's KV (the linear layers use [`DeltaNetCache`] instead): a
/// one-layer block-allocated [`ContiguousKvCache`], written in place between block growths, so a
/// long generation does not retire a strictly-larger buffer per token per layer (Qwen3.6-27B has
/// 16 of these layers; the per-token concat cost ~370 MB of unreusable buffers per token at 5.6k
/// context).
///
/// `Clone` is a buffer-sharing snapshot — a snapshot rollback (the MTP predictor's `MtpCache`, the
/// engine's generic `SnapshotRollback`) stays correct because the in-place write copies rather
/// than donates while a snapshot holds the buffer. The hybrid target itself rolls back through
/// [`Qwen35Cache::truncate`] and never takes one.
#[derive(Clone, Debug)]
pub struct AttnKv {
    kv: ContiguousKvCache,
    /// The additive ancestor-only mask of an armed tree verify forward (feature SW-F328).
    tree_mask: Option<Array>,
    /// What Qwen4's sparse attention keeps to pick earlier tokens by.
    index: Option<qwen4::IndexState>,
}

impl Default for AttnKv {
    fn default() -> Self {
        Self {
            kv: ContiguousKvCache::new(1),
            tree_mask: None,
            index: None,
        }
    }
}

impl AttnKv {
    /// A slot growing by `block` positions at a time; tests use a small block to cross growth
    /// boundaries with tiny tensors.
    #[cfg(test)]
    fn with_block_tokens(block: i32) -> Self {
        Self {
            kv: ContiguousKvCache::with_block_tokens(1, block),
            tree_mask: None,
            index: None,
        }
    }

    fn update(&mut self, k: &Array, v: &Array) -> Result<(Array, Array)> {
        self.kv.update(0, k, v)
    }

    /// Live positions — the slot's write offset, not the padded buffer length.
    fn offset(&self) -> i32 {
        self.kv.offset()
    }

    fn batch_size(&self) -> i32 {
        self.kv.batch_size()
    }

    fn reset(&mut self) -> Result<()> {
        self.tree_mask = None;
        if let Some(index) = &mut self.index {
            index.reset();
        }
        self.kv.reset()
    }

    /// Keep positions `0..len` — bookkeeping only: the rolled-back positions stay in the block
    /// buffer as padding and the next update overwrites them in place.
    fn truncate(&mut self, len: i32) -> Result<()> {
        if let Some(index) = &mut self.index {
            index.truncate(len)?;
        }
        self.kv.truncate(len)
    }

    fn can_truncate(&self, len: i32) -> bool {
        self.index.as_ref().is_none_or(|i| i.can_truncate(len))
    }

    fn bytes(&self) -> u64 {
        self.kv.bytes() + self.index.as_ref().map_or(0, |i| i.bytes() as u64)
    }

    /// A copy of positions `0..len` in its own buffers ([`ContiguousKvCache::prefix`]).
    fn prefix(&self, len: i32) -> Result<Self> {
        Ok(Self {
            kv: self.kv.prefix(len)?,
            tree_mask: None,
            index: self.index.as_ref().map(|i| i.at(len)).transpose()?,
        })
    }

    fn push_raw_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.kv.push_raw_arrays(out);
        if let Some(index) = &self.index {
            index.push_arrays(out);
        }
    }
}

/// The per-layer cache slot — a recurrent [`DeltaNetCache`] for linear layers, growing KV for
/// full-attention layers.
#[derive(Clone, Debug)]
pub enum Qwen35LayerCache {
    Delta(DeltaNetCache),
    Attn(AttnKv),
}

/// The hybrid decoder's cache: one slot per decoder layer.
///
/// It rolls back without a forward: [`arm_checkpoints`](Self::arm_checkpoints) opens a checkpoint
/// window in every DeltaNet layer (the ring, sc-24435) — the state there and after every token of
/// each forward until the window closes stays restorable — after which
/// [`truncate`](Self::truncate) to any position of the window selects the kept states and
/// truncates the attention KV by offset: the speculative engine's direct rollback. `Clone` is a
/// buffer-sharing snapshot (a clone held across a forward makes the attention KV's in-place write
/// copy its block); the engine never takes one.
#[derive(Debug)]
pub struct Qwen35Cache {
    loop_plan: Option<SenseNovaLoop>,
    layers: Vec<Qwen35LayerCache>,
    /// Qwen4's token history and lookup state.
    streams: Option<qwen4::StreamState>,
}

impl Clone for Qwen35Cache {
    fn clone(&self) -> Self {
        #[cfg(test)]
        CACHE_CLONES.with(|c| c.set(c.get() + 1));
        Self {
            loop_plan: self.loop_plan,
            layers: self.layers.clone(),
            streams: self.streams.clone(),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only count of [`Qwen35Cache`] clones on this thread.
    static CACHE_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Run `f`, returning how many times a [`Qwen35Cache`] was cloned on this thread meanwhile.
#[cfg(test)]
pub(crate) fn counting_cache_clones<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let before = CACHE_CLONES.with(|c| c.get());
    let out = f();
    (out, CACHE_CLONES.with(|c| c.get()) - before)
}

impl Qwen35Cache {
    /// Synthetic single-attention-layer `Qwen35Cache` holding `seq` positions for
    /// non-inference prefix-checkpoint tests.
    #[cfg(test)]
    pub(crate) fn dummy_attn_only_for_test(seq: i32) -> Self {
        let mut kv = ContiguousKvCache::new(1);
        if seq > 0 {
            let ones = Array::ones::<f32>(&[1, 1, seq, 2]).unwrap();
            kv.update(0, &ones, &ones).unwrap();
        }
        Self {
            loop_plan: None,
            layers: vec![Qwen35LayerCache::Attn(AttnKv {
                kv,
                tree_mask: None,
                index: None,
            })],
            streams: None,
        }
    }

    fn check_plan(&self, cfg: &Qwen35Config) -> Result<()> {
        if self.loop_plan != cfg.sensenova_loop
            || self.layers.len() != cfg.visit_count()
            || self.streams.is_some() != cfg.qwen4.is_some()
        {
            return Err(Error::Config(
                "incompatible Qwen3.5/SenseNova Loop cache execution plan".into(),
            ));
        }
        Ok(())
    }

    /// Positions already cached — the RoPE offset for the next step (read from the first full-attn
    /// layer; all layers advance in lockstep).
    pub fn offset(&self) -> i32 {
        self.layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Attn(a) => Some(a.offset()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .unwrap_or(0)
    }

    /// Drop every attention layer's campaign ownership events
    /// ([`ContiguousKvCache::clear_events`]) — a cache kept as a prefix-cache entry carries none.
    pub(crate) fn clear_kv_events(&mut self) {
        for layer in &mut self.layers {
            if let Qwen35LayerCache::Attn(slot) = layer {
                slot.kv.clear_events();
            }
        }
    }

    /// The dtypes of each full-attention layer's cached keys and values, in layer order, skipping
    /// a layer that has cached nothing yet. Inspection only: since sc-20671 they are the compute
    /// dtype whatever dtype the snapshot stores its quantized scales in.
    pub fn attention_kv_dtypes(&self) -> Result<Vec<(Dtype, Dtype)>> {
        let mut dtypes = Vec::new();
        for layer in &self.layers {
            if let Qwen35LayerCache::Attn(slot) = layer {
                if let Some((keys, values)) = slot.kv.peek(0)? {
                    dtypes.push((keys.dtype(), values.dtype()));
                }
            }
        }
        Ok(dtypes)
    }

    /// Drop all cached state.
    pub fn reset(&mut self) -> Result<()> {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.reset(),
                Qwen35LayerCache::Attn(a) => a.reset()?,
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.reset();
        }
        Ok(())
    }

    /// Bytes the cache's arrays hold: every attention layer's KV block buffers plus every linear
    /// layer's resident recurrent bytes ([`DeltaNetCache::resident_bytes`]: the live conv tail
    /// and recurrent state, plus any checkpoint window still open) — what the prefix cache charges
    /// an entry holding this cache (story sc-24437). A stored entry's window is closed, so it is
    /// charged exactly its live state.
    pub fn bytes(&self) -> u64 {
        let layers: u64 = self
            .layers
            .iter()
            .map(|l| match l {
                Qwen35LayerCache::Attn(a) => a.bytes(),
                Qwen35LayerCache::Delta(c) => c.resident_bytes() as u64,
            })
            .sum();
        layers + self.streams.as_ref().map_or(0, |s| s.bytes() as u64)
    }

    /// Open a checkpoint window at the current position in every DeltaNet layer: the state here
    /// and after every token of each forward until the window closes stays restorable, so
    /// [`truncate`](Self::truncate) can return to any of those positions without a forward. The
    /// speculative engine opens one per verify step (a draft model's proposal spans several
    /// forwards in one window); prefill and plain decode never do, so they keep the
    /// final-state-only recurrence. The window records at most `max_tokens` tokens — the
    /// `width + 1` of a speculative width, what [`Qwen35Model::checkpoint_ring_bytes`] prices: a
    /// forward past that is [`Error::CheckpointWindowFull`], refused by the first DeltaNet layer
    /// (layer 0 of every hybrid schedule) before any layer's cache is written.
    pub fn arm_checkpoints(&mut self, max_tokens: i32) {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.arm_checkpoints(max_tokens),
                Qwen35LayerCache::Attn(a) => {
                    if let Some(index) = &mut a.index {
                        index.hold();
                    }
                }
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.hold();
        }
    }

    /// Tokens the DeltaNet layers' checkpoint windows hold, summed over the layers (`0` when no
    /// layer records).
    #[cfg(test)]
    pub(crate) fn checkpointed_tokens(&self) -> i32 {
        self.layers
            .iter()
            .map(|l| match l {
                Qwen35LayerCache::Delta(c) => c.checkpointed_tokens(),
                Qwen35LayerCache::Attn(_) => 0,
            })
            .sum()
    }

    /// Every DeltaNet layer's live `(conv_state, ssm_state)` on the host, in layer order.
    #[cfg(test)]
    pub(crate) fn delta_states(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        let host = |a: &Array| {
            a.as_dtype(Dtype::Float32)
                .unwrap()
                .as_slice::<f32>()
                .to_vec()
        };
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::Delta(c) => {
                    c.live_state().map(|(conv, ssm)| (host(conv), host(ssm)))
                }
                Qwen35LayerCache::Attn(_) => None,
            })
            .collect()
    }

    /// Ask the next forward — a prefill, outside any checkpoint window — to capture every
    /// DeltaNet layer's state after `position`, a boundary strictly inside it, so
    /// [`at_boundary`](Self::at_boundary) can copy the cache as it was there without splitting
    /// the prefill into two forwards (sc-24446).
    pub fn capture_boundary(&mut self, position: i32) {
        self.capture_boundaries(&[position]);
    }

    /// Ask the next forward outside any checkpoint window to capture every DeltaNet layer's state,
    /// and the rows Qwen4's index and lookups keep, at every boundary in `positions` strictly
    /// inside that forward (SW-F356).
    pub fn capture_boundaries(&mut self, positions: &[i32]) {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.capture_at_many(positions),
                Qwen35LayerCache::Attn(a) => {
                    if let Some(index) = &mut a.index {
                        index.capture(positions);
                    }
                }
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.capture(positions);
        }
    }

    /// The prefill the next forwards run ends at position `end`: what
    /// [`capture_boundaries`](Self::capture_boundaries) asked for may come from any of them, and
    /// stays until a forward past `end`.
    fn capture_across(&mut self, end: i32) {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.capture_across(end),
                Qwen35LayerCache::Attn(a) => {
                    if let Some(index) = &mut a.index {
                        index.capture_across(end);
                    }
                }
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.capture_across(end);
        }
    }

    /// Drop every layer's pending [`capture_boundary`](Self::capture_boundary) — after a
    /// forward that failed part-way, whose later layers never consumed it.
    pub fn clear_boundary_capture(&mut self) {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.clear_capture(),
                Qwen35LayerCache::Attn(a) => {
                    if let Some(index) = &mut a.index {
                        index.clear_capture();
                    }
                }
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.clear_capture();
        }
    }

    /// The cache as it was after its first `len` positions, `len` below its length: the attention
    /// KV's first `len` positions in their own buffers (causal: no later position wrote them), as
    /// are Qwen4's group keys, and the DeltaNet states and Qwen4 rows the last prefill captured at
    /// `len` ([`capture_boundary`](Self::capture_boundary)) — the cache a prefill that stopped at
    /// `len` would have left, with no checkpoint window. A layer holding no state at `len` is an
    /// error.
    pub fn at_boundary(&self, len: i32) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(match l {
                    Qwen35LayerCache::Delta(c) => {
                        Qwen35LayerCache::Delta(c.at_captured(len).ok_or_else(|| {
                            Error::Msg(format!(
                                "Qwen35Cache: no recurrent state captured at {len} (the cache \
                                 is at {})",
                                c.offset()
                            ))
                        })?)
                    }
                    Qwen35LayerCache::Attn(a) => Qwen35LayerCache::Attn(a.prefix(len)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let copy = Self {
            layers,
            loop_plan: self.loop_plan,
            streams: self.streams.as_ref().map(|s| s.at(len)).transpose()?,
        };
        // The captured conv tails are slices of this forward's conv input: evaluate them with the
        // KV copies (`prefix` starts those) so the entry holds no pending work for a later request.
        let mut pending = copy.stream_arrays();
        pending.extend(copy.layers.iter().filter_map(|l| match l {
            Qwen35LayerCache::Delta(c) => c.live_state().map(|(conv, _)| conv),
            Qwen35LayerCache::Attn(_) => None,
        }));
        MlxExecPolicy::new().async_eval(pending)?;
        Ok(copy)
    }

    /// Every attention layer's live `(keys, values)` on the host, in layer order.
    #[cfg(test)]
    pub(crate) fn attn_states(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        let host = |a: &Array| {
            a.as_dtype(Dtype::Float32)
                .unwrap()
                .as_slice::<f32>()
                .to_vec()
        };
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::Attn(a) => {
                    a.kv.peek(0).unwrap().map(|(k, v)| (host(&k), host(&v)))
                }
                Qwen35LayerCache::Delta(_) => None,
            })
            .collect()
    }

    /// Drop every DeltaNet layer's checkpoint window, open or closed
    /// ([`DeltaNetCache::discard_checkpoints`]): the cache holds only its live state at
    /// [`offset`](Self::offset) — what a cross-turn prefix-cache entry keeps (sc-24437).
    pub fn discard_checkpoints(&mut self) {
        for l in &mut self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                c.discard_checkpoints();
            }
        }
        self.release_rows();
    }

    /// Close the checkpoint window: later forwards stop recording (and drop it).
    pub fn close_checkpoints(&mut self) {
        for l in &mut self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                c.close_checkpoints();
            }
        }
        self.release_rows();
    }

    /// Let the next forward drop the Qwen4 rows a checkpoint window kept.
    fn release_rows(&mut self) {
        for l in &mut self.layers {
            if let Qwen35LayerCache::Attn(AttnKv {
                index: Some(index), ..
            }) = l
            {
                index.release();
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.release();
        }
    }

    /// Record the ids of the tokens the next forwards run. Qwen4's lookup reads them; every other
    /// model ignores them.
    fn push_tokens(&mut self, tokens: &[i32]) -> Result<()> {
        let offset = self.offset();
        match &mut self.streams {
            Some(streams) => streams.push_tokens(offset, tokens),
            None => Ok(()),
        }
    }

    /// The arrays of Qwen4's own state.
    fn stream_arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        for l in &self.layers {
            if let Qwen35LayerCache::Attn(AttnKv {
                index: Some(index), ..
            }) = l
            {
                index.push_arrays(&mut out);
            }
        }
        if let Some(streams) = &self.streams {
            streams.push_arrays(&mut out);
        }
        out
    }

    /// Compute everything the cache holds and `rows`, so a long prompt's next piece starts from
    /// finished arrays.
    fn materialize<'a>(&'a self, rows: impl IntoIterator<Item = &'a Array>) -> Result<()> {
        let mut out = self.stream_arrays();
        out.extend(rows);
        self.push_live_delta_arrays(&mut out);
        for l in &self.layers {
            match l {
                Qwen35LayerCache::Attn(a) => a.kv.push_raw_arrays(&mut out),
                Qwen35LayerCache::Delta(c) => out.extend(c.captured_arrays()),
            }
        }
        Ok(MlxExecPolicy::new().materialize_all(out)?)
    }

    /// The positions [`truncate`](Self::truncate) can return to besides `0` and the current one:
    /// the checkpoint window's (the ring's depth).
    pub fn restorable(&self) -> std::ops::Range<i32> {
        let offset = self.offset();
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::Delta(c) => Some(c.restorable()),
                Qwen35LayerCache::Attn(_) => None,
            })
            .reduce(|a, b| a.start.max(b.start)..a.end.min(b.end))
            .unwrap_or(0..offset)
    }

    /// Keep positions `0..len` and close the checkpoint window: `len == offset()` only closes it
    /// and `0` is a reset; otherwise every DeltaNet layer restores the state it kept at `len` and
    /// the attention KV drops the positions past it by offset (its buffer is kept and written in
    /// place by the next forward). A `len` outside the checkpoint window
    /// ([`restorable`](Self::restorable)) is [`Error::Unsupported`] and leaves the cache
    /// untouched. The restored states are scheduled for evaluation (asynchronously) so the
    /// checkpoints they were read from free as soon as the next forward drops the window.
    pub fn truncate(&mut self, len: i32) -> Result<()> {
        let offset = self.offset();
        if len < 0 || len > offset {
            return Err(Error::Msg(format!(
                "Qwen35Cache: cannot truncate to {len} with {offset} positions cached"
            )));
        }
        if len == offset {
            self.close_checkpoints();
            return Ok(());
        }
        if len == 0 {
            return self.reset();
        }
        if let Some(Qwen35LayerCache::Delta(c)) = self
            .layers
            .iter()
            .find(|l| matches!(l, Qwen35LayerCache::Delta(c) if !c.can_rollback_to(len)))
        {
            let held = c.restorable();
            return Err(Error::Unsupported(format!(
                "Qwen35Cache: cannot truncate {offset} positions to {len}: the DeltaNet \
                 checkpoint window holds positions {}..{}",
                held.start, held.end
            )));
        }
        let rows_held = self.streams.as_ref().is_none_or(|s| s.can_truncate(len))
            && self.layers.iter().all(|l| match l {
                Qwen35LayerCache::Attn(a) => a.can_truncate(len),
                Qwen35LayerCache::Delta(_) => true,
            });
        if !rows_held {
            return Err(Error::Unsupported(format!(
                "Qwen35Cache: cannot truncate {offset} positions to {len}: the sparse-attention \
                 and lookup state of that position was not kept"
            )));
        }
        let mut restored = Vec::new();
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => {
                    c.rollback_to(len)?;
                    if let Some((conv, ssm)) = c.live_state() {
                        restored.extend([conv.clone(), ssm.clone()]);
                    }
                }
                Qwen35LayerCache::Attn(a) => a.truncate(len)?,
            }
        }
        if let Some(streams) = &mut self.streams {
            streams.truncate(len)?;
        }
        self.release_rows();
        restored.extend(self.stream_arrays().into_iter().cloned());
        MlxExecPolicy::new().async_eval(&restored)?;
        Ok(())
    }

    /// Verify the next forward's rows as a tree (feature SW-F328): every DeltaNet layer recurs
    /// along each row's branch ([`DeltaNetCache::arm_tree`]) and every attention layer attends
    /// through `mask`, the additive ancestor-only mask `[1, 1, rows, offset + rows]`. The forward
    /// appends all rows to the attention KV and keeps the per-row recurrent states aside;
    /// [`commit_tree`](Self::commit_tree) then keeps one branch, or
    /// [`abort_tree`](Self::abort_tree) returns the cache to where it was.
    pub fn arm_tree(&mut self, plan: std::sync::Arc<TreePlan>, mask: &Array) {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.arm_tree(plan.clone()),
                Qwen35LayerCache::Attn(a) => a.tree_mask = Some(mask.clone()),
            }
        }
    }

    /// Keep the tree branch `path` (its rows from the anchor, `path[0] == 0`) of the tree forward
    /// that started at position `base`: the attention KV moves the branch's rows into place and
    /// drops the rest, and every DeltaNet layer makes the branch's last row's state live — the
    /// cache a linear decode of the branch would have left (feature SW-F328).
    pub fn commit_tree(&mut self, base: i32, path: &[usize]) -> Result<()> {
        let rows: Vec<i32> = path.iter().map(|&r| r as i32).collect();
        if path.is_empty() {
            return Err(Error::Msg("commit_tree: empty path".into()));
        }
        let mut kept = Vec::new();
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => {
                    c.commit_tree(path)?;
                    if let Some((conv, ssm)) = c.live_state() {
                        kept.extend([conv.clone(), ssm.clone()]);
                    }
                }
                Qwen35LayerCache::Attn(a) => {
                    a.tree_mask = None;
                    a.kv.compact_tail(base, &rows)?;
                }
            }
        }
        // Evaluate the kept states so the per-row states they were read from free now.
        MlxExecPolicy::new().async_eval(&kept)?;
        Ok(())
    }

    /// Undo a tree forward that started at position `base`, keeping nothing of it (a failed
    /// forward or decision, feature SW-F328): the attention KV truncates back to `base` and the
    /// DeltaNet layers drop the per-row states, their live state untouched.
    pub fn abort_tree(&mut self, base: i32) -> Result<()> {
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.abort_tree(),
                Qwen35LayerCache::Attn(a) => {
                    a.tree_mask = None;
                    a.truncate(base.min(a.offset()))?;
                }
            }
        }
        Ok(())
    }

    /// Bytes a pending tree forward's per-row recurrent states and conv inputs hold.
    pub fn tree_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| match l {
                Qwen35LayerCache::Delta(c) => c.tree_bytes() as u64,
                Qwen35LayerCache::Attn(_) => 0,
            })
            .sum()
    }

    /// Bytes of recurrent state the DeltaNet layers hold: every live state plus the checkpoint
    /// ring (the attention KV is excluded) — what admission prices as the request's recurrent
    /// footprint.
    pub fn recurrent_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                Qwen35LayerCache::Delta(c) => c.resident_bytes(),
                Qwen35LayerCache::Attn(_) => 0,
            })
            .sum()
    }

    /// Collect every live DeltaNet array (`conv_state`, `ssm_state`) so callers evaluating a batched
    /// step can materialize lazy slice tails alongside the output logits.
    pub(crate) fn push_live_delta_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for layer in &self.layers {
            if let Qwen35LayerCache::Delta(c) = layer {
                if let Some((conv, ssm)) = c.live_state() {
                    out.push(conv);
                    out.push(ssm);
                }
            }
        }
    }

    /// The attention layers' K and V block-buffer addresses, in layer order — equal across steps
    /// exactly when the forwards wrote them in place.
    #[cfg(test)]
    pub(crate) fn attn_buffer_addresses(&self) -> Vec<usize> {
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::Attn(a) => Some(a.kv.buffer_addresses()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .flatten()
            .collect()
    }
    /// Push `visit`'s live cache arrays so a sequential layer window materializes them
    /// alongside the hidden carry before dropping the layer's weights.
    fn push_layer_boundary_arrays(&self, visit: usize, out: &mut Vec<Array>) {
        if let Some(slot) = self.layers.get(visit) {
            match slot {
                Qwen35LayerCache::Delta(c) => {
                    if let Some((conv, ssm)) = c.live_state() {
                        out.push(conv.clone());
                        out.push(ssm.clone());
                    }
                    c.push_checkpoint_arrays(out);
                }
                Qwen35LayerCache::Attn(a) => {
                    let mut refs = Vec::new();
                    a.push_raw_arrays(&mut refs);
                    if let Some(index) = &a.index {
                        index.push_arrays(&mut refs);
                    }
                    out.extend(refs.into_iter().cloned());
                }
            }
        }
    }
}

/// Decoder layer stack for [`Qwen35Model`]: either all layers held resident or materialized in
/// bounded windows from a re-openable safetensors source (`SW-7428` / `OPT-1`).
#[derive(Debug)]
enum Qwen35Stack {
    Resident(Vec<DecoderLayer>),
    Sequential(Box<Qwen35SequentialStack>),
}

struct Qwen35SequentialStack {
    shard_plan: crate::residency::ShardPlan,
    prefix: String,
    quant: Option<QuantSpec>,
    prism: Option<PrismMlxPack>,
    precision: PrecisionProfile,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl std::fmt::Debug for Qwen35SequentialStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen35SequentialStack")
            .field("shard_plan", &self.shard_plan)
            .field("prefix", &self.prefix)
            .field("window_size", &self.window_size())
            .field(
                "layers_materialized",
                &self.observation.layers_materialized(),
            )
            .finish()
    }
}

impl Qwen35SequentialStack {
    fn new(
        shard_plan: crate::residency::ShardPlan,
        prefix: String,
        quant: Option<QuantSpec>,
        prism: Option<PrismMlxPack>,
        precision: PrecisionProfile,
        window_size: usize,
    ) -> Self {
        Self {
            shard_plan,
            prefix,
            quant,
            prism,
            precision,
            window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
            observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
        }
    }

    fn window_size(&self) -> usize {
        self.window_size.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_window_size(&self, window: usize) {
        self.window_size
            .store(window.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    fn observation(&self) -> &std::sync::Arc<crate::residency::StreamObservation> {
        &self.observation
    }

    fn build_layer(&self, w: &Weights, cfg: &Qwen35Config, i: usize) -> Result<DecoderLayer> {
        let saw_stored = Cell::new(false);
        build_decoder_layer(
            w,
            &self.prefix,
            cfg,
            self.quant,
            self.prism.as_ref(),
            self.precision,
            i,
            &saw_stored,
        )
    }
}

impl Qwen35Stack {
    fn run_visits(
        &self,
        cfg: &Qwen35Config,
        mut body: impl FnMut(usize, &DecoderLayer) -> Result<Vec<Array>>,
    ) -> Result<()> {
        let visit_count = cfg.visit_count();
        match self {
            Self::Resident(layers) => {
                for visit in 0..visit_count {
                    let physical = cfg.physical(visit);
                    let _ = body(visit, &layers[physical])?;
                }
                Ok(())
            }
            Self::Sequential(stream) => {
                let window = stream.window_size();
                let mut pass =
                    crate::residency::PassView::open(&stream.shard_plan, cfg.num_layers)?;
                for visit in 0..visit_count {
                    let physical = cfg.physical(visit);
                    let flush_window = (visit + 1) % window == 0 || visit + 1 == visit_count;
                    pass.run_layer(
                        physical,
                        stream.observation(),
                        flush_window,
                        |view| stream.build_layer(view, cfg, physical),
                        |layer| {
                            let boundary = body(visit, layer)?;
                            Ok(((), boundary))
                        },
                    )?;
                }
                stream.observation().record_pass(visit_count);
                Ok(())
            }
        }
    }
}

/// A loaded Qwen3.6 (`qwen3_5`) hybrid decoder.
/// Output of [`Qwen35Model::verify_per_seq`]: all-position batched logits `[B, S, vocab]` plus
/// optional MTP hidden rows and/or concatenated block-draft layer taps.
pub(crate) struct PerSeqVerifyOutput {
    pub logits: Array,
    pub mtp_hidden: Option<Array>,
    pub tapped_hidden: Option<Array>,
}

#[derive(Debug)]
pub struct Qwen35Model {
    precision: PrecisionProfile,
    embed_tokens: TokenEmbedding,
    stack: Qwen35Stack,
    norm: OutputNorm,
    lm_head: Option<Projection>,
    rope: Rope,
    mtp: Option<MtpPredictor>,
    /// Why a configured native MTP head was not built (E2): the snapshot stores none of it, or it
    /// is a variant this runtime does not run. Leads with `mtp:`; the provider names it in
    /// `LoadReport::fallbacks`.
    mtp_fallback: Option<String>,
    cfg: Qwen35Config,
    eps: f32,
    quantized: bool,
    pub(crate) native_projections: bool,
    pub(crate) adapter_workspace_per_token: u64,
    /// The affine spec the quantized projections hold: the snapshot's stored spec when its
    /// quantized triples were loaded, else the load-time spec; `None` for dense or Prism.
    resident_quant: Option<QuantSpec>,
    prism: bool,
    /// Qwen4's stream count and lookup tables.
    streams: Option<qwen4::Streams>,
}

/// What turns the last layer's output into the LM head's input.
#[derive(Debug)]
enum OutputNorm {
    Rms(Array),
    /// Qwen4 has no final norm: a last mixer reduces the streams.
    Streams(Box<qwen4::StreamMixer>),
}

/// Why a Qwen4 request verifies its drafts as a chain. Its lookup and its index would need a state
/// per candidate, and its attention another selection per row, for a route `auto` never takes.
pub(crate) const QWEN4_TREE_UNSUPPORTED: &str =
    "tree verification is not supported by Qwen4's sparse attention and lookup table";

#[derive(Debug)]
enum TokenEmbedding {
    Dense(Array),
    Native(mlx_layers::NativeProjection),
    /// A fully quantized tier's stored affine table (SW-7201), gathered then dequantized per row.
    Quantized(QuantizedEmbedding),
    Prism(PrismEmbedding),
}

impl TokenEmbedding {
    fn push_arrays(&self, out: &mut Vec<Array>) {
        match self {
            Self::Dense(weight) => out.push(weight.clone()),
            Self::Native(p) => p.push_arrays(out),
            Self::Quantized(q) => {
                out.extend([q.weight.clone(), q.scales.clone(), q.biases.clone()])
            }
            Self::Prism(embedding) => embedding.push_arrays(out),
        }
    }

    fn forward(&self, input_ids: &Array) -> Result<Array> {
        match self {
            Self::Dense(weight) => embed(weight, input_ids),
            Self::Native(p) => Ok(p.rows(input_ids)?),
            Self::Quantized(embedding) => embedding.forward(input_ids),
            Self::Prism(embedding) => embedding.forward(input_ids),
        }
    }

    /// The LM head of a tied checkpoint: the embedding table itself, dense or stored-quantized
    /// (never materialized twice). Prism refuses a tied head before reaching here.
    fn tied_projection(&self) -> Projection {
        match self {
            Self::Native(p) => Projection::Native(p.clone()),
            Self::Dense(weight) => Projection::Dense {
                weight: weight.clone(),
                bias: None,
            },
            Self::Quantized(q) => Projection::Quantized(q.tied_linear()),
            Self::Prism(_) => unreachable!("Prism refuses tied embeddings"),
        }
    }
}

/// Cache for Qwen3.8's in-checkpoint multi-token predictor. Each predictor layer owns a full-
/// attention KV stream; the frozen 27B has one layer, which is cycled for every draft token.
#[derive(Clone, Debug)]
pub struct MtpCache {
    layers: Vec<AttnKv>,
    steps: usize,
}

impl MtpCache {
    /// Empty MTP cache for non-inference prefix-checkpoint unit tests.
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            layers: Vec::new(),
            steps: 0,
        }
    }

    /// Bytes the predictor's KV block buffers hold (story sc-24437).
    pub fn bytes(&self) -> u64 {
        self.layers.iter().map(AttnKv::bytes).sum()
    }

    /// Borrow every predictor layer's raw `(keys, values)` block buffers directly (no slice views).
    pub(crate) fn push_kv_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        for layer in &self.layers {
            layer.push_raw_arrays(out);
        }
    }
}

/// Qwen3.8's optional speculative predictor. Embeddings and the LM head are shared with the target
/// model; all tensors stored under `mtp.*` are owned here and required when config enables MTP.
#[derive(Debug)]
struct MtpPredictor {
    fusion: MtpFusion,
    layers: Vec<DecoderLayer>,
}

/// How the predictor joins a token's embedding with the hidden state before it, and turns its
/// layer's output into the LM head's input.
#[derive(Debug)]
enum MtpFusion {
    Joined {
        fc: Projection,
        pre_fc_norm_embedding: Array,
        pre_fc_norm_hidden: Array,
        norm: Array,
    },
    /// Qwen4: on the residual streams.
    Streams(Box<qwen4::Head>),
}

impl MtpPredictor {
    /// The predictor's own non-layer arrays, then fine per-layer groups (sc-24446 / SW-7358).
    fn param_groups(&self) -> Vec<Vec<Array>> {
        let mut head = Vec::new();
        match &self.fusion {
            MtpFusion::Joined {
                fc,
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                norm,
            } => {
                fc.push_arrays(&mut head);
                head.extend([
                    pre_fc_norm_embedding.clone(),
                    pre_fc_norm_hidden.clone(),
                    norm.clone(),
                ]);
            }
            MtpFusion::Streams(streams) => streams.push_arrays(&mut head),
        }
        let mut groups = vec![head];
        for layer in &self.layers {
            layer.push_param_groups(&mut groups);
        }
        groups
    }
}

impl Qwen35Model {
    pub(crate) fn apply_qwen_lora_adapter(
        &mut self,
        validated: &core_llm::adapter::ValidatedLlmAdapter,
        weights: &Weights,
    ) -> Result<Vec<Vec<Array>>> {
        let qwen4 = self.cfg.qwen4.is_some();
        if qwen4 && self.adapter_workspace_per_token != 0 {
            return Err(Error::Config(
                "clear the installed Qwen4 adapter before applying another".into(),
            ));
        }
        if qwen4 && !self.supports_qwen4_lora() {
            return Err(Error::Unsupported(
                "Qwen4 adapters require a bf16, q4 or q8 base".into(),
            ));
        }
        if !qwen4 && (self.is_quantized() || self.resident_quant.is_some()) {
            return Err(Error::Unsupported(
                "LoRA adapter requires a dense unquantized Qwen3.5/Qwen3.8 decoder".into(),
            ));
        }
        if self.is_prism() {
            return Err(Error::Unsupported(
                "LoRA adapter cannot be applied to a Prism 2-bit Qwen3.5 decoder".into(),
            ));
        }
        if self.cfg.moe.is_some() && !qwen4 {
            return Err(Error::Unsupported(
                "LoRA adapter targets dense Qwen3.5/Qwen3.8 layers, not sparse MoE layers".into(),
            ));
        }
        if self.cfg.sensenova_loop.is_some() {
            return Err(Error::Unsupported(
                "SenseNova Loop decoders do not support LoRA adapters".into(),
            ));
        }
        let Qwen35Stack::Resident(layers) = &mut self.stack else {
            return Err(Error::Unsupported(
                "LoRA adapters require a resident decoder stack; layer_residency=Sequential is unsupported"
                    .into(),
            ));
        };
        let geom = &validated.geometry;
        if geom.num_hidden_layers != layers.len()
            || geom.hidden_size != self.cfg.hidden_size as usize
            || qwen4 != (geom.model_type == "qwen4_moe_text")
            || match self.cfg.moe {
                Some(moe) => {
                    geom.num_experts != moe.num_experts as usize
                        || geom.moe_intermediate_size != moe.moe_intermediate_size as usize
                        || geom.intermediate_size != moe.shared_expert_intermediate_size as usize
                }
                None => geom.intermediate_size != self.cfg.intermediate_size as usize,
            }
            || geom.num_attention_heads != self.cfg.num_heads as usize
            || geom.num_key_value_heads != self.cfg.num_kv_heads as usize
            || geom.head_dim != self.cfg.head_dim as usize
            || geom.linear_num_key_heads != self.cfg.linear_num_key_heads as usize
            || geom.linear_num_value_heads != self.cfg.linear_num_value_heads as usize
            || geom.linear_key_head_dim != self.cfg.linear_key_head_dim as usize
            || geom.linear_value_head_dim != self.cfg.linear_value_head_dim as usize
        {
            return Err(Error::Config(
                "validated LoRA geometry does not match loaded Qwen3.5/Qwen3.8 decoder".into(),
            ));
        }

        let mut seen = BTreeSet::new();
        let mut prepared = Vec::with_capacity(validated.projections.len());
        for item in &validated.projections {
            if !seen.insert((item.layer, item.projection)) {
                return Err(Error::Config(format!(
                    "duplicate adapter target layer {} `{}`",
                    item.layer,
                    item.projection.peft_suffix()
                )));
            }
            if item.layer >= layers.len() {
                return Err(Error::Config(format!(
                    "adapter layer {} out of range for {}-layer decoder",
                    item.layer,
                    layers.len()
                )));
            }
            let layer_kind = if self.cfg.is_linear(item.layer) {
                core_llm::adapter::QwenLayerKind::LinearAttention
            } else {
                core_llm::adapter::QwenLayerKind::FullAttention
            };
            if !item.projection.applies_to(layer_kind) {
                return Err(Error::Config(format!(
                    "adapter target `{}` mismatches layer {} kind ({layer_kind:?})",
                    item.projection.peft_suffix(),
                    item.layer
                )));
            }

            let rank = i32::try_from(item.rank)
                .map_err(|_| Error::Config("LoRA rank overflows i32".into()))?;
            let in_features = i32::try_from(item.in_features)
                .map_err(|_| Error::Config("LoRA in_features overflows i32".into()))?;
            let out_features = i32::try_from(item.out_features)
                .map_err(|_| Error::Config("LoRA out_features overflows i32".into()))?;
            let expected_dtype = match item.dtype {
                core_llm::adapter::SafetensorsDType::F32 => Dtype::Float32,
                core_llm::adapter::SafetensorsDType::BF16 => Dtype::Bfloat16,
                core_llm::adapter::SafetensorsDType::F16 => Dtype::Float16,
            };
            let lora_a = weights.require(&item.lora_a_key)?;
            let lora_b = weights.require(&item.lora_b_key)?;
            if lora_a.dtype() != expected_dtype || lora_b.dtype() != expected_dtype {
                return Err(Error::Config(format!(
                    "adapter tensor dtype mismatch on layer {} `{}`: expected {:?}, got A={:?} B={:?}",
                    item.layer,
                    item.projection.peft_suffix(),
                    expected_dtype,
                    lora_a.dtype(),
                    lora_b.dtype()
                )));
            }
            use core_llm::adapter::QwenLoraProjection::{MlpExpertsDownProj, MlpExpertsGateUpProj};
            let routed = matches!(item.projection, MlpExpertsGateUpProj | MlpExpertsDownProj);
            let experts = if routed {
                i32::try_from(geom.num_experts)
                    .map_err(|_| Error::Config("expert count overflow".into()))?
            } else {
                1
            };
            let packed_rank = rank
                .checked_mul(experts)
                .ok_or_else(|| Error::Config("packed LoRA rank overflow".into()))?;
            if lora_a.shape() != [packed_rank, in_features]
                || lora_b.shape() != [out_features, packed_rank]
            {
                return Err(Error::Config(format!(
                    "adapter tensor shapes disagree with contract on layer {} `{}`: A={:?} B={:?}",
                    item.layer,
                    item.projection.peft_suffix(),
                    lora_a.shape(),
                    lora_b.shape()
                )));
            }
            let base_shape = layers[item.layer].validate_adapter_target(item.projection)?;
            if base_shape != [out_features, in_features] {
                return Err(Error::Config(format!(
                    "PEFT LoRA shape mismatch: lora_A={:?} lora_B={:?} cannot adapt base projection {base_shape:?}",
                    lora_a.shape(),
                    lora_b.shape()
                )));
            }
            prepared.push((
                item.layer,
                item.projection,
                lora_a.clone(),
                lora_b.clone(),
                item.scale as f32,
                if routed {
                    Some(crate::primitives::moe::ExpertLora::new(
                        lora_a,
                        lora_b,
                        experts,
                        rank,
                        item.scale as f32,
                    )?)
                } else {
                    None
                },
            ));
        }

        if prepared.len() != validated.projections.len() {
            return Err(Error::Config(format!(
                "applied {} LoRA projections, expected {}",
                prepared.len(),
                validated.projections.len()
            )));
        }
        let unused = weights.unused_keys();
        if !unused.is_empty() {
            return Err(Error::Config(format!(
                "adapter weights file contains {} unmapped tensor(s), starting with `{}`",
                unused.len(),
                unused[0]
            )));
        }

        let workspace = self
            .cfg
            .adapter_workspace_per_token(validated)
            .ok_or_else(|| Error::Config("adapter workspace geometry overflow".into()))?;
        for (layer, proj, lora_a, lora_b, scale, routed) in prepared {
            if let Some(factors) = routed {
                let Ffn::Moe(moe) = &mut layers[layer].ffn else {
                    unreachable!("validated MoE layer")
                };
                if proj == core_llm::adapter::QwenLoraProjection::MlpExpertsGateUpProj {
                    moe.gate_up_lora = Some(factors);
                } else {
                    moe.down_lora = Some(factors);
                }
            } else {
                let target = layers[layer].projection_mut(proj)?;
                target.apply_peft_lora_affine(lora_a, lora_b, scale)?;
            }
        }

        self.adapter_workspace_per_token = workspace;
        Ok(self.adapter_param_groups())
    }

    /// Clear every installed LoRA adapter and coalesce eligible horizontal projection groups
    /// back into single fused base weights (`SW-7358`).
    pub fn clear_qwen_lora_adapter(&mut self) -> Result<()> {
        let mut to_eval = Vec::new();
        if let Qwen35Stack::Resident(layers) = &mut self.stack {
            for layer in layers {
                layer.clear_adapters_and_refuse(&mut to_eval)?;
            }
        }
        if !to_eval.is_empty() {
            MlxExecPolicy::new().materialize_all(&to_eval)?;
        }
        self.adapter_workspace_per_token = 0;
        Ok(())
    }

    /// Load, apply, and materialize a validated PEFT LoRA adapter from disk, releasing lazy source
    /// handles immediately.
    pub fn apply_validated_qwen_lora(
        &mut self,
        validated: &core_llm::adapter::ValidatedLlmAdapter,
    ) -> Result<()> {
        let mut adapter_weights = Weights::from_file(&validated.weights_path)?;
        let groups = self.apply_qwen_lora_adapter(validated, &adapter_weights)?;
        let report = adapter_weights.materialize_groups(&groups)?;
        if report.leftover > 0 {
            return Err(Error::Config(format!(
                "adapter materialization left {} unconsumed source tensor(s)",
                report.leftover
            )));
        }
        Ok(())
    }

    /// Read-only access to a targetable Qwen LoRA projection on `layer` for explicit model-proof
    /// verification of resident factor dtypes and live projection parity (`SW-7291`).
    #[doc(hidden)]
    pub fn lora_projection(
        &self,
        layer: usize,
        proj: core_llm::adapter::QwenLoraProjection,
    ) -> Option<&Projection> {
        match &self.stack {
            Qwen35Stack::Resident(layers) => layers.get(layer)?.projection(proj).ok(),
            Qwen35Stack::Sequential(_) => None,
        }
    }

    /// Run an installed projection with and without its residual on identical input.
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn probe_qwen4_lora(
        &self,
        layer: usize,
        proj: core_llm::adapter::QwenLoraProjection,
        x: &Array,
        ids: &Array,
    ) -> Result<(Array, Array)> {
        use core_llm::adapter::QwenLoraProjection::{MlpExpertsDownProj, MlpExpertsGateUpProj};
        let Qwen35Stack::Resident(layers) = &self.stack else {
            return Err(Error::Config(
                "sequential stack does not support LoRA probes".into(),
            ));
        };
        if matches!(proj, MlpExpertsDownProj | MlpExpertsGateUpProj) {
            let Ffn::Moe(moe) = &layers[layer].ffn else {
                unreachable!()
            };
            return moe.probe_routed_lora(proj == MlpExpertsGateUpProj, x, ids);
        }
        let adapted = self
            .lora_projection(layer, proj)
            .ok_or_else(|| Error::Config("missing proof target".into()))?;
        let Projection::Adapted(factors) = adapted else {
            return Err(Error::Config("missing adapter".into()));
        };
        let mut plain = (**factors).clone();
        plain.clear_adapters();
        let base = Projection::from_adaptable_linear(&plain)?;
        let precision = layers[layer].precision;
        Ok((precision.project(&base, x)?, precision.project(adapted, x)?))
    }

    pub(crate) fn adapter_param_groups(&self) -> Vec<Vec<Array>> {
        match &self.stack {
            Qwen35Stack::Resident(layers) => layers
                .iter()
                .filter_map(|layer| {
                    let mut group = Vec::new();
                    layer.push_adapter_arrays(&mut group);
                    (!group.is_empty()).then_some(group)
                })
                .collect(),
            Qwen35Stack::Sequential(_) => Vec::new(),
        }
    }

    /// The streaming loader's observation record, or `None` when layers are held resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.stack {
            Qwen35Stack::Resident(_) => None,
            Qwen35Stack::Sequential(s) => Some(s.observation()),
        }
    }

    /// The streaming window size when loaded under sequential layer residency, or `None` when
    /// resident.
    pub fn stream_window_size(&self) -> Option<usize> {
        match &self.stack {
            Qwen35Stack::Resident(_) => None,
            Qwen35Stack::Sequential(s) => Some(s.window_size()),
        }
    }

    /// Update the layer streaming window size when loaded under sequential residency. No-op on a
    /// resident stack.
    pub fn set_stream_window_size(&self, window: usize) {
        if let Qwen35Stack::Sequential(s) = &self.stack {
            s.set_window_size(window);
        }
    }

    #[cfg(test)]
    fn resident_layers(&self) -> &[DecoderLayer] {
        match &self.stack {
            Qwen35Stack::Resident(layers) => layers,
            Qwen35Stack::Sequential(_) => panic!("expected resident Qwen35 stack in test"),
        }
    }

    #[cfg(test)]
    fn resident_layers_mut(&mut self) -> &mut [DecoderLayer] {
        match &mut self.stack {
            Qwen35Stack::Resident(layers) => layers,
            Qwen35Stack::Sequential(_) => panic!("expected resident Qwen35 stack in test"),
        }
    }

    /// The model's arrays in build order for [`Weights::materialize_groups`]: embeddings (+ final
    /// norm, plus tied `lm_head` if tied), fine per-layer groups, any MTP groups, and untied
    /// `lm_head` LAST so every fused-layer transient completes before the untied head allocates.
    pub fn param_groups(&self) -> Vec<Vec<Array>> {
        let mut top = Vec::new();
        self.embed_tokens.push_arrays(&mut top);
        match &self.norm {
            OutputNorm::Rms(weight) => top.push(weight.clone()),
            OutputNorm::Streams(mixer) => mixer.push_arrays(&mut top),
        }
        if let Some(streams) = &self.streams {
            streams.push_arrays(&mut top);
        }
        if self.cfg.tie_word_embeddings {
            if let Some(head) = &self.lm_head {
                head.push_arrays(&mut top);
            }
        }
        let mut groups = vec![top];
        if let Qwen35Stack::Resident(layers) = &self.stack {
            for layer in layers {
                layer.push_param_groups(&mut groups);
            }
        }
        if let Some(mtp) = &self.mtp {
            groups.extend(mtp.param_groups());
        }
        if !self.cfg.tie_word_embeddings {
            if let Some(head) = &self.lm_head {
                let mut tail = Vec::new();
                head.push_arrays(&mut tail);
                if !tail.is_empty() {
                    groups.push(tail);
                }
            }
        }
        groups
    }

    /// The parsed config.
    pub fn config(&self) -> &Qwen35Config {
        &self.cfg
    }

    /// Whether the decoder holds native, affine or Prism quantized projections.
    pub fn is_quantized(&self) -> bool {
        self.native_projections || self.quantized
    }

    pub(crate) fn supports_qwen4_lora(&self) -> bool {
        self.cfg.qwen4.is_some()
            && !self.native_projections
            && !self.prism
            && self.resident_quant.is_none_or(|q| matches!(q.bits, 4 | 8))
    }

    /// The affine spec the quantized projections hold (stored in the snapshot or applied at
    /// load), or `None` for dense or Prism projections.
    pub fn resident_quant(&self) -> Option<QuantSpec> {
        self.resident_quant
    }

    /// The decoder's compute dtype (bf16): its activations, logits, and full-attention K/V. The
    /// linear-attention recurrence alone accumulates in f32.
    pub fn compute_dtype(&self) -> Dtype {
        compute()
    }

    /// Whether projections use the packed Prism Hadamard path.
    pub fn is_prism(&self) -> bool {
        self.prism
    }

    /// Whether this snapshot loaded a complete native multi-token predictor.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Why the config's native MTP head was not built, when it was not (E2): the named `mtp:`
    /// load fallback — the snapshot stores none of its tensors, or it is a variant this runtime
    /// does not run. `None` when the head was built or none was configured.
    pub fn mtp_fallback(&self) -> Option<&str> {
        self.mtp_fallback.as_deref()
    }

    /// A fresh MTP attention cache. Returns `None` for ordinary Qwen3.5/3.6 snapshots without the
    /// optional predictor.
    pub fn new_mtp_cache(&self) -> Option<MtpCache> {
        self.mtp.as_ref().map(|mtp| MtpCache {
            layers: (0..mtp.layers.len()).map(|_| self.new_attn_kv()).collect(),
            steps: 0,
        })
    }

    /// Bytes of MTP attention KV cache per token per sequence slot (`None` without a loaded MTP
    /// head or on arithmetic overflow).
    pub(crate) fn mtp_kv_per_token_bytes(&self) -> Option<u64> {
        let mtp = self.mtp.as_ref()?;
        let layers = u64::try_from(mtp.layers.len()).ok()?;
        let kv_heads = u64::try_from(self.cfg.num_kv_heads).ok()?;
        let head_dim = u64::try_from(self.cfg.head_dim).ok()?;
        let elem = crate::primitives::nn::dtype_bytes(self.compute_dtype());
        layers
            .checked_mul(2)?
            .checked_mul(kv_heads)?
            .checked_mul(head_dim)?
            .checked_mul(elem)
    }

    /// The bytes a speculative run of `width` drafts per step adds to the recurrent footprint
    /// through the DeltaNet checkpoint ring (sc-24435), over the live state: per linear layer,
    /// `width + 2` slots of one recurrent state (`Hv·Dv·Dk`) plus `K` conv rows (`conv_dim`), all
    /// at 4 bytes per element. That covers the most a checkpoint window holds for a verify step of
    /// `width + 1` tokens — the state at the window start, the `width + 1` per-token states, and
    /// the conv tails (`K - 1` rows) plus the forward's conv input (`width + K` rows) — whatever
    /// the conv dtype. `None` on overflow (the caller fails closed).
    pub fn checkpoint_ring_bytes(&self, width: usize) -> Option<u64> {
        let c = &self.cfg;
        let n = |v: i32| u64::try_from(v).ok();
        let linear = (0..c.visit_count())
            .filter(|&i| c.is_linear(c.physical(i)))
            .count() as u64;
        let state = n(c.linear_num_value_heads)?
            .checked_mul(n(c.linear_value_head_dim)?)?
            .checked_mul(n(c.linear_key_head_dim)?)?;
        let conv_dim = n(c.linear_num_key_heads)?
            .checked_mul(n(c.linear_key_head_dim)?)?
            .checked_mul(2)?
            .checked_add(n(c.linear_num_value_heads)?.checked_mul(n(c.linear_value_head_dim)?)?)?;
        let conv = conv_dim.checked_mul(n(c.linear_conv_kernel_dim)?)?;
        let slots = u64::try_from(width).ok()?.checked_add(2)?;
        linear
            .checked_mul(slots)?
            .checked_mul(state.checked_add(conv)?)?
            .checked_mul(4)
    }

    fn new_attn_kv(&self) -> AttnKv {
        AttnKv {
            index: self
                .cfg
                .qwen4
                .as_ref()
                .map(|q| qwen4::IndexState::new(q.sparse_attention)),
            ..AttnKv::default()
        }
    }

    /// A fresh per-layer cache (linear vs full-attn slot per the schedule).
    pub fn new_cache(&self) -> Qwen35Cache {
        let layers = (0..self.cfg.visit_count())
            .map(|i| {
                if self.cfg.is_linear(self.cfg.physical(i)) {
                    Qwen35LayerCache::Delta(DeltaNetCache::new())
                } else {
                    Qwen35LayerCache::Attn(self.new_attn_kv())
                }
            })
            .collect();
        Qwen35Cache {
            layers,
            loop_plan: self.cfg.sensenova_loop,
            streams: self.streams.as_ref().map(qwen4::Streams::new_state),
        }
    }

    /// Run one already-materialized `layer` at schedule index `visit`, keeping what the layer's
    /// attention or DeltaNet read in `read`.
    #[allow(clippy::too_many_arguments)]
    fn visit_layer_tapped(
        &self,
        layer: &DecoderLayer,
        visit: usize,
        x: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
        read: &mut Option<Array>,
    ) -> Result<Array> {
        let (Some(streams), Some(state)) = (&self.streams, &mut cache.streams) else {
            return layer.forward_tapped(x, cos, sin, &mut cache.layers[visit], read);
        };
        let x = streams.enter_layer(visit, x, &mut [state], self.eps)?;
        let h = layer.forward_tapped(&x, cos, sin, &mut cache.layers[visit], read)?;
        if visit + 1 == self.cfg.visit_count() {
            let _part = step_profile::part("hand the index keys to the GPU");
            // Nothing reads an index key before the context outgrows the budget. Started here, its
            // graph does not pile up over the tokens until then.
            MlxExecPolicy::new().async_eval(cache.stream_arrays())?;
        }
        Ok(h)
    }

    /// Run all decoder visits over `h`, injecting optional `deepstack` features after each visit.
    #[allow(clippy::too_many_arguments)]
    fn run_deepstack_visits(
        &self,
        h0: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        let mut h = h0.clone();
        self.stack.run_visits(&self.cfg, |visit, layer| {
            let mut read = None;
            h = self.visit_layer_tapped(layer, visit, &h, cos, sin, cache, &mut read)?;
            if let Some(feature) = deepstack.get(visit) {
                h = deepstack::add_visual_features(&h, visual_pos_mask, feature)?;
            }
            let mut boundary = vec![h.clone()];
            cache.push_layer_boundary_arrays(visit, &mut boundary);
            Ok(boundary)
        })?;
        Ok(h)
    }

    /// Refuse, for Qwen4, a decoding feature it does not run yet.
    fn refuse_streams(&self, feature: &str) -> Result<()> {
        match self.streams {
            Some(_) => Err(Error::Unsupported(format!(
                "Qwen4 does not support {feature} yet"
            ))),
            None => Ok(()),
        }
    }

    /// The LM head's input for the last layer's output.
    fn output_norm(&self, h: &Array) -> Result<Array> {
        let part = step_profile::part("output norm");
        let out = match &self.norm {
            OutputNorm::Rms(weight) => self.precision.norm(h, weight, self.eps)?,
            OutputNorm::Streams(mixer) => mixer.read(h, self.eps)?.0,
        };
        step_profile::end(part, &[&out])?;
        Ok(out)
    }

    /// Record `input_ids` for Qwen4's lookup. This waits for an id that is still being sampled,
    /// because the table is read on the CPU.
    fn push_tokens(&self, input_ids: &Array, cache: &mut Qwen35Cache) -> Result<()> {
        step_profile::step(input_ids.shape()[1]);
        cache.check_plan(&self.cfg)?;
        if self.streams.is_none() {
            return Ok(());
        }
        cache.push_tokens(&host_ids(input_ids)?)
    }

    /// A prefix may end at any token. An installed Qwen4 adapter needs identical projection,
    /// attention and recurrence shapes across that cut. Base prefills use native matrix kernels.
    fn prefill_width(&self) -> i32 {
        if self.compute_dtype() == Dtype::Bfloat16 && self.adapter_workspace_per_token != 0 {
            1
        } else {
            qwen4::prefill_tokens()
        }
    }

    /// [`Self::hidden_from_embeds`] over a prompt. Qwen4 (and any Qwen3.5/3.8/Loop model under
    /// [`qwen4::SmallPieces`]) runs pieces of [`Self::prefill_width`] tokens, checks cancellation
    /// between them, and keeps earlier rows only if `all` requests them.
    fn prefill_from_embeds(
        &self,
        embeds: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
        all: bool,
    ) -> Result<Array> {
        let s = embeds.shape()[1];
        let width = self.prefill_width();
        let should_chunk = self.streams.is_some() || (qwen4::SmallPieces::active() && s > width);
        if !should_chunk {
            return self.hidden_from_embeds(embeds, cos, sin, cache);
        }
        cache.capture_across(cache.offset() + s);
        let mut kept = Vec::new();
        for piece in qwen4::prefill_pieces_with_width(s, width) {
            let end = piece.end;
            let part = |a: &Array| qwen4::prefill_piece(a, &piece);
            let h = self.hidden_from_embeds(&part(embeds)?, &part(cos)?, &part(sin)?, cache)?;
            if end < s {
                cache.materialize(all.then_some(&h))?;
            }
            if all || end == s {
                kept.push(h);
            } else {
                drop(h);
            }
            if end < s {
                qwen4::between_prefill_rows(end)?;
            }
        }
        qwen4::join(kept, 1)
    }

    /// Run the decoder stack over `input_ids` `[B, S]` at sequence `offset`, returning the final
    /// hidden states `[B, S, hidden]` (before the final norm / lm_head).
    fn hidden(&self, input_ids: &Array, cache: &mut Qwen35Cache, offset: i32) -> Result<Array> {
        self.push_tokens(input_ids, cache)?;
        let h = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let s = h.shape()[1];
        let (cos, sin) = self.rope.cos_sin(s, offset, compute())?;
        self.hidden_from_embeds(&h, &cos, &sin, cache)
    }

    /// Final RMS-normalized decoder states `[B, S, hidden]`, without a vocabulary projection.
    /// Use an individual unpadded prompt with a fresh cache for text-encoder inference.
    pub fn forward_hidden(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Array> {
        self.forward_hidden_with_block_hook(input_ids, cache, offset, &mut |_, _| Ok(()))
    }

    /// Final-normalized hidden states with a cooperative block execution boundary.
    /// Boundary zero supplies embeddings before the first block; subsequent boundaries supply
    /// each block output, then the final-normalized output. The hook may evaluate each lazy
    /// output before checking cancellation. The ordinary hidden-only entry point uses a no-op
    /// hook and preserves its existing lazy execution. Discard the per-prompt cache after error.
    pub fn forward_hidden_with_block_hook(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
        hook: &mut dyn FnMut(usize, &Array) -> Result<()>,
    ) -> Result<Array> {
        self.push_tokens(input_ids, cache)?;
        let mut h = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin(h.shape()[1], offset, compute())?;
        hook(0, &h)?;
        self.stack.run_visits(&self.cfg, |visit, layer| {
            let mut read = None;
            h = self.visit_layer_tapped(layer, visit, &h, &cos, &sin, cache, &mut read)?;
            hook(visit + 1, &h)?;
            let mut boundary = vec![h.clone()];
            cache.push_layer_boundary_arrays(visit, &mut boundary);
            Ok(boundary)
        })?;
        let normalized = self.output_norm(&h)?;
        hook(self.cfg.visit_count() + 1, &normalized)?;
        Ok(normalized)
    }

    fn language_head(&self) -> Result<&Projection> {
        self.lm_head.as_ref().ok_or_else(|| {
            Error::Config(
                "Qwen35Model was loaded headless; vocabulary logits are unavailable".into(),
            )
        })
    }

    /// The hidden states an MTP head continues from and the logits, for every supplied position:
    /// the final-normalized states, as the upstream runtimes hand Qwen3.8's predictor, or Qwen4's
    /// residual streams before they are mixed.
    pub(crate) fn hidden_and_logits(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        let h = self.hidden(input_ids, cache, offset)?;
        self.mtp_rows_and_logits(h)
    }

    fn mtp_rows_and_logits(&self, h: Array) -> Result<(Array, Array)> {
        let normalized = self.output_norm(&h)?;
        let logits = self.language_head()?.forward(&normalized)?;
        let rows = if self.streams.is_some() {
            h
        } else {
            normalized
        };
        Ok((rows, logits))
    }

    /// [`Self::mtp_rows_and_logits`] of a prompt, whose last position alone is projected.
    fn mtp_rows_and_last_logits(&self, h: Array) -> Result<(Array, Array)> {
        if self.streams.is_some() {
            let logits = self.project_last(&h)?;
            return Ok((h, logits));
        }
        let normalized = self.output_norm(&h)?;
        let s = normalized.shape()[1];
        let last = normalized.take_axis(Array::from_slice(&[s - 1], &[1]), 1)?;
        let logits = self.language_head()?.forward(&last)?;
        Ok((
            normalized,
            logits.reshape(&[logits.shape()[0], self.cfg.vocab_size])?,
        ))
    }

    /// MTP prompt prefill retains every hidden row but projects only the last row.
    pub(crate) fn prefill_hidden_and_last_logits(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        self.push_tokens(input_ids, cache)?;
        let h = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin(h.shape()[1], offset, compute())?;
        let h = self.prefill_from_embeds(&h, &cos, &sin, cache, true)?;
        self.mtp_rows_and_last_logits(h)
    }

    /// [`Self::hidden_and_logits`] for a fused multimodal prompt.
    ///
    /// The returned hidden rows are the authoritative target states used to seed the MTP
    /// predictor. Keeping this beside the ordinary token-id path prevents visual placeholders from
    /// being re-embedded as token ids while building the predictor cache.
    #[cfg(test)]
    pub(crate) fn hidden_and_logits_from_embeds_with_deepstack(
        &self,
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<(Array, Array)> {
        cache.check_plan(&self.cfg)?;
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let h =
            self.deepstack_prefill(embeds, &cos, &sin, cache, visual_pos_mask, deepstack, true)?;
        self.mtp_rows_and_logits(h)
    }

    /// Multimodal MTP prefill with DeepStack/M-RoPE and only the last target logit row.
    /// `input_ids` are the tokens of `embeds`, which Qwen4's lookup reads.
    pub(crate) fn prefill_hidden_and_last_logits_from_embeds_with_deepstack(
        &self,
        input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<(Array, Array)> {
        cache.check_plan(&self.cfg)?;
        cache.push_tokens(input_ids)?;
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let h =
            self.deepstack_prefill(embeds, &cos, &sin, cache, visual_pos_mask, deepstack, true)?;
        self.mtp_rows_and_last_logits(h)
    }

    /// Advance the in-checkpoint predictor from a token embedding plus its aligned target/previous
    /// hidden state. Returns the hidden state the next draft step continues from and next-token
    /// logits for the last position.
    pub(crate) fn mtp_step(
        &self,
        input_ids: &Array,
        hidden_states: &Array,
        cache: &mut MtpCache,
        offset: i32,
    ) -> Result<(Array, Array)> {
        let embeds = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let s = embeds.shape()[1];
        let positions = (offset..offset + s).collect::<Vec<_>>();
        self.mtp_step_from_embeds(
            &embeds,
            hidden_states,
            cache,
            [&positions, &positions, &positions],
        )
    }

    /// Advance the predictor from already-fused token/visual embeddings at explicit M-RoPE
    /// positions. This is the visual-prompt counterpart of [`Self::mtp_step`].
    pub(crate) fn mtp_step_from_embeds(
        &self,
        embeds: &Array,
        hidden_states: &Array,
        cache: &mut MtpCache,
        positions: [&[i32]; 3],
    ) -> Result<(Array, Array)> {
        let (hidden, normalized) =
            self.mtp_hidden_from_embeds(embeds, hidden_states, cache, positions)?;
        let logits = self.language_head()?.forward(&normalized)?;
        let last = logits.take_axis(Array::from_slice(&[normalized.shape()[1] - 1], &[1]), 1)?;
        Ok((
            hidden,
            last.reshape(&[last.shape()[0], self.cfg.vocab_size])?,
        ))
    }

    /// Warm the predictor cache with validated prompt pairs without computing unused logits. Qwen4
    /// warms a long prompt in the pieces its decoder runs it in, and returns the last one's rows.
    pub(crate) fn mtp_warm_from_embeds(
        &self,
        embeds: &Array,
        hidden_states: &Array,
        cache: &mut MtpCache,
        positions: [&[i32]; 3],
    ) -> Result<Array> {
        let s = embeds.shape()[1];
        let width = self.prefill_width();
        if (self.streams.is_none() && !qwen4::SmallPieces::active()) || s <= width {
            let warmed = self.mtp_hidden_from_embeds(embeds, hidden_states, cache, positions)?;
            return Ok(warmed.0);
        }
        let mut last = None;
        for piece in qwen4::prefill_pieces_with_width(s, width) {
            let at = piece.start as usize..piece.end as usize;
            let (rows, _) = self.mtp_hidden_from_embeds(
                &qwen4::prefill_piece(embeds, &piece)?,
                &qwen4::prefill_piece(hidden_states, &piece)?,
                cache,
                positions.map(|axis| &axis[at.clone()]),
            )?;
            if piece.end < s {
                let mut pending = Vec::new();
                cache.push_kv_arrays(&mut pending);
                MlxExecPolicy::new().materialize_all(pending)?;
                drop(rows);
                qwen4::between_prefill_rows(piece.end)?;
            } else {
                last = Some(rows);
            }
        }
        last.ok_or_else(|| Error::Msg("qwen4: no tokens to warm the MTP head with".into()))
    }

    /// The rows a later draft step continues from, and the LM head's input for the same rows.
    fn mtp_hidden_from_embeds(
        &self,
        embeds: &Array,
        hidden_states: &Array,
        cache: &mut MtpCache,
        positions: [&[i32]; 3],
    ) -> Result<(Array, Array)> {
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            Error::Msg("qwen3_5 MTP requested but predictor is not loaded".into())
        })?;
        if mtp.layers.len() != 1 || cache.layers.len() != 1 {
            return Err(Error::Config(
                "qwen3_5 MTP currently requires exactly one predictor layer".into(),
            ));
        }
        let (token, hidden) = (embeds.shape(), hidden_states.shape());
        if token.len() != 3
            || hidden != [token[0], token[1], token[2] * self.residual_streams()].as_slice()
        {
            return Err(Error::Msg(format!(
                "qwen3_5 MTP token/hidden shape mismatch: {token:?} vs {hidden:?}"
            )));
        }
        let embeds = embeds.as_dtype(compute())?;
        let x = match &mtp.fusion {
            MtpFusion::Joined {
                fc,
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                ..
            } => {
                let e = self
                    .precision
                    .norm(&embeds, pre_fc_norm_embedding, self.eps)?;
                let h = self
                    .precision
                    .norm(hidden_states, pre_fc_norm_hidden, self.eps)?;
                self.precision
                    .project(fc, &concatenate_axis(&[&e, &h], 2)?)?
            }
            MtpFusion::Streams(head) => head.fuse(&embeds, hidden_states, self.eps)?,
        };
        let s = x.shape()[1];
        if positions.iter().any(|row| row.len() != s as usize) {
            return Err(Error::Msg(format!(
                "qwen3_5 MTP position length mismatch: sequence {s}, positions [{}, {}, {}]",
                positions[0].len(),
                positions[1].len(),
                positions[2].len()
            )));
        }
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let mut slot = Qwen35LayerCache::Attn(std::mem::take(&mut cache.layers[0]));
        let out = mtp.layers[0].forward(&x, &cos, &sin, &mut slot)?;
        cache.layers[0] = match slot {
            Qwen35LayerCache::Attn(kv) => kv,
            Qwen35LayerCache::Delta(_) => unreachable!("MTP layer is always full attention"),
        };
        cache.steps += s as usize;
        match &mtp.fusion {
            MtpFusion::Joined { norm, .. } => {
                let normalized = self.precision.norm(&out, norm, self.eps)?;
                Ok((normalized.clone(), normalized))
            }
            MtpFusion::Streams(head) => {
                // As in `visit`: no output reads the index before the context outgrows the budget.
                if let Some(index) = &cache.layers[0].index {
                    let mut pending = Vec::new();
                    index.push_arrays(&mut pending);
                    MlxExecPolicy::new().async_eval(pending)?;
                }
                let mixed = head.mixer.read(&out, self.eps)?.0;
                Ok((out, mixed))
            }
        }
    }

    /// Residual streams side by side in a hidden row: one, but for Qwen4.
    pub(crate) fn residual_streams(&self) -> i32 {
        self.cfg
            .qwen4
            .as_ref()
            .map_or(1, |q| q.residual_streams.count as i32)
    }

    /// Run the decoder stack over precomputed input `embeds` `[B, S, hidden]` with the given RoPE
    /// tables, returning the final hidden states `[B, S, hidden]`. The token-id path ([`Self::hidden`])
    /// and the multimodal embeds path ([`Self::decode_logits_from_embeds`]) share this.
    fn hidden_from_embeds(
        &self,
        embeds: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
    ) -> Result<Array> {
        cache.check_plan(&self.cfg)?;
        let mut h = embeds.clone();
        self.stack.run_visits(&self.cfg, |visit, layer| {
            let mut read = None;
            h = self.visit_layer_tapped(layer, visit, &h, cos, sin, cache, &mut read)?;
            let mut boundary = vec![h.clone()];
            cache.push_layer_boundary_arrays(visit, &mut boundary);
            Ok(boundary)
        })?;
        Ok(h)
    }

    /// Final RMSNorm + `lm_head` over hidden states `[B, n, hidden]` → logits `[B, n, vocab]`.
    fn project(&self, h: &Array) -> Result<Array> {
        let normed = self.output_norm(h)?;
        self.language_head()?.forward(&normed)
    }

    /// Project the **last** position of `h` `[B, S, hidden]` → logits `[B, vocab]`.
    fn project_last(&self, h: &Array) -> Result<Array> {
        let s = h.shape()[1];
        let last = h.take_axis(Array::from_slice(&[s - 1], &[1]), 1)?; // [B,1,hidden]
        let logits = self.project(&last)?; // [B,1,vocab]
        Ok(logits.reshape(&[logits.shape()[0], self.cfg.vocab_size])?)
    }

    /// The decoder over `input_ids` with **hidden-state taps** (SW-F360 E2): the rows of each
    /// decoder layer in `layers` (0-based, in order) that a block draft reads
    /// ([`core_llm::BlockDraftFamily`]), concatenated on the feature axis — `[B, rows, layers.len() ·
    /// hidden]` — beside the logits (`all`: every position, else the last, as [`Self::forward`] /
    /// [`Self::decode_logits`]). `keep` caps the tapped rows at the **last** `keep` positions (a block
    /// draft's context window, E5), so a long prefill never holds every prompt row's taps.
    pub(crate) fn forward_tapped(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
        layers: &[usize],
        keep: Option<usize>,
        all: bool,
    ) -> Result<(Array, Array)> {
        self.push_tokens(input_ids, cache)?;
        let h0 = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin(h0.shape()[1], offset, compute())?;
        let (tapped, h) =
            self.tapped_layers(h0, &cos, &sin, cache, layers, keep, all, None, &[])?;
        let logits = if all {
            self.project(&h)?
        } else {
            self.project_last(&h)?
        };
        Ok((tapped, logits))
    }

    /// The tapped decoder over a fused multimodal prompt (SW-7195, E10): the prompt's decoder
    /// input embeddings `[1, S, hidden]` — the vision encoder's rows already spliced in — run
    /// under their explicit three-axis M-RoPE `positions` with the DeepStack features added
    /// after the first layers, exactly as the multimodal prefill
    /// ([`Self::prefill_hidden_and_last_logits_from_embeds_with_deepstack`]) runs them. Returns
    /// the tapped rows of [`Self::forward_tapped`] — image positions included, the last `keep` of
    /// them — and the last position's logits `[1, vocab]`. A layer's tap is the residual stream
    /// the next layer reads, so a DeepStack layer's tap carries its fused features. `input_ids` are
    /// the tokens of `embeds`, which Qwen4's lookup reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_tapped_from_embeds_with_deepstack(
        &self,
        input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
        layers: &[usize],
        keep: Option<usize>,
    ) -> Result<(Array, Array)> {
        cache.check_plan(&self.cfg)?;
        cache.push_tokens(input_ids)?;
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let h0 = embeds.as_dtype(compute())?;
        let (tapped, h) = self.tapped_layers(
            h0,
            &cos,
            &sin,
            cache,
            layers,
            keep,
            false,
            Some(visual_pos_mask),
            deepstack,
        )?;
        Ok((tapped, self.project_last(&h)?))
    }

    /// Run every decoder layer over `h0` roped by (`cos`, `sin`), fusing any DeepStack features
    /// after the first layers, keeping the rows of `layers` that a block draft reads — their last
    /// `keep` rows — concatenated on the feature axis. Returns the taps and the last layer's
    /// (fused) output. Qwen4 (and any Qwen3.5/3.8/Loop model under [`qwen4::SmallPieces`]) runs a
    /// long prompt in pieces as [`prefill_from_embeds`](Self::prefill_from_embeds) does, and unless
    /// `all` returns the output of the last one only.
    #[allow(clippy::too_many_arguments)]
    fn tapped_layers(
        &self,
        h0: Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
        layers: &[usize],
        keep: Option<usize>,
        all: bool,
        visual_pos_mask: Option<&[bool]>,
        deepstack: &[Array],
    ) -> Result<(Array, Array)> {
        use mlx_rs::ops::indexing::TryIndexOp;
        cache.check_plan(&self.cfg)?;
        let s = h0.shape()[1];
        let rows = keep.map_or(s, |k| i32::try_from(k).unwrap_or(i32::MAX).min(s));
        let width = self.prefill_width();
        let width = if self.streams.is_some() || (qwen4::SmallPieces::active() && s > width) {
            cache.capture_across(cache.offset() + s);
            width
        } else {
            s.max(1)
        };
        let (mut tapped, mut out) = (Vec::new(), Vec::new());
        let mut vis_offset = 0i32;
        for piece in qwen4::prefill_pieces_with_width(s, width) {
            let part = |a: &Array| qwen4::prefill_piece(a, &piece);
            let (cos, sin, mut h) = (part(cos)?, part(sin)?, part(&h0)?);
            let mask_piece = visual_pos_mask.map(|m| &m[piece.start as usize..piece.end as usize]);
            let deepstack_piece: Vec<Array> = match mask_piece {
                Some(mp) if !deepstack.is_empty() => {
                    let vis_count = mp.iter().filter(|&&m| m).count() as i32;
                    let sliced = if vis_count == 0 {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| {
                                f.try_index((vis_offset..vis_offset + vis_count, ..))
                                    .map_err(Error::from)
                            })
                            .collect::<Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    sliced
                }
                _ => Vec::new(),
            };
            // The first of this piece's rows to keep.
            let first = (s - rows).clamp(piece.start, piece.end) - piece.start;
            let n = piece.end - piece.start;
            let mut taps: Vec<Option<Array>> = vec![None; layers.len()];
            self.stack.run_visits(&self.cfg, |i, layer_mod| {
                let mut read = None;
                h = self.visit_layer_tapped(layer_mod, i, &h, &cos, &sin, cache, &mut read)?;
                if let (Some(mp), Some(feature)) = (mask_piece, deepstack_piece.get(i)) {
                    h = deepstack::add_visual_features(&h, mp, feature)?;
                }
                // Qwen4's rows of a layer are what the next one reads of its streams.
                let (layer, x) = match self.streams {
                    Some(_) => (i.checked_sub(1), read.as_ref().unwrap_or(&h)),
                    None => (Some(i), &h),
                };
                let mut boundary = vec![h.clone()];
                cache.push_layer_boundary_arrays(i, &mut boundary);
                if first < n {
                    for (tap, _) in taps
                        .iter_mut()
                        .zip(layers)
                        .filter(|(_, &l)| Some(l) == layer)
                    {
                        let t = if first > 0 {
                            let idx = Array::arange::<i32, i32>(first, n, None)?;
                            x.take_axis(&idx, 1)?
                        } else {
                            x.clone()
                        };
                        boundary.push(t.clone());
                        *tap = Some(t);
                    }
                }
                Ok(boundary)
            })?;
            if first < n {
                let taps: Vec<Array> =
                    taps.into_iter().collect::<Option<_>>().ok_or_else(|| {
                        Error::Config(format!(
                            "qwen3_5: tapped layers {layers:?} outside the {}-layer decoder",
                            self.cfg.num_layers
                        ))
                    })?;
                let refs: Vec<&Array> = taps.iter().collect();
                tapped.push(concatenate_axis(&refs, 2)?);
            }
            if piece.end < s {
                cache.materialize(tapped.last().into_iter().chain(all.then_some(&h)))?;
            }
            if all || piece.end == s {
                out.push(h);
            } else {
                drop(h);
            }
            if piece.end < s {
                qwen4::between_prefill_rows(piece.end)?;
            }
        }
        Ok((qwen4::join(tapped, 1)?, qwen4::join(out, 1)?))
    }

    /// Decoder layers (a block draft's `target_layer_ids` must fall inside them).
    pub fn num_layers(&self) -> usize {
        self.cfg.num_layers
    }

    /// The LM head's rows for `ids` (any shape), dense in the compute dtype — a block draft's
    /// refinement scores its candidates against them (SW-F360).
    pub(crate) fn lm_head_rows(&self, ids: &Array) -> Result<Array> {
        self.language_head()?.rows(ids)
    }

    /// The LM head over already-normalized rows `[.., hidden]` → `[.., vocab]`.
    pub(crate) fn lm_head(&self, normalized: &Array) -> Result<Array> {
        self.language_head()?.forward(normalized)
    }

    /// Build a quantized draft-only shadow `lm_head` over a dense BF16 target's head (respecting
    /// `tie_word_embeddings` via `self.language_head()`), returning `Ok(None)` when the decoder is
    /// already quantized or Prism-packed. Target verification still runs the unmodified dense
    /// `self.lm_head`, and target quantization guards (`is_quantized()`, `resident_quant()`,
    /// `apply_qwen_lora_adapter()`) stay untouched (SW-7353 AC2).
    pub(crate) fn build_draft_shadow_lm_head(
        &self,
        precision: core_llm::BlockDraftPrecision,
    ) -> Result<Option<Projection>> {
        use mlx_rs::ops::indexing::TryIndexOp;
        if self.is_quantized() || self.is_prism() {
            return Ok(None);
        }
        let head = self.language_head()?;
        let dense = match head {
            Projection::Dense { weight, bias } => Some((weight.clone(), bias.clone())),
            Projection::Adapted(a) if !a.is_quantized() && a.adapters().is_empty() => {
                match Projection::from_adaptable_linear(a)? {
                    Projection::Dense { weight, bias } => Some((weight, bias)),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some((weight, bias)) = dense else {
            return Ok(None);
        };
        let shape = weight.shape();
        if shape.len() != 2 {
            return Err(Error::Config(format!(
                "draft shadow lm_head requires a rank-2 weight, got {shape:?}"
            )));
        }
        let (vocab, hidden) = (shape[0] as usize, shape[1] as usize);
        let group_size = core_llm::BLOCK_DRAFT_GROUP_SIZE as i32;
        if !hidden.is_multiple_of(group_size as usize) {
            return Err(Error::Config(format!(
                "draft shadow lm_head hidden width {hidden} is not divisible by group size {group_size}"
            )));
        }
        let bits = precision.bits() as i32;
        let chunk_rows = core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS.max(1);
        let exec = MlxExecPolicy::new();
        let proj = if vocab <= chunk_rows {
            let p = Projection::load_with_bias(
                weight.clone(),
                bias.clone(),
                Some(QuantSpec {
                    group_size,
                    bits,
                    grid: crate::primitives::projection::QuantGrid::Computed,
                }),
            )?;
            let mut arrs = Vec::new();
            p.push_arrays(&mut arrs);
            exec.materialize_all(arrs.iter())?;
            p
        } else {
            let mut w_chunks = Vec::new();
            let mut s_chunks = Vec::new();
            let mut b_chunks = Vec::new();
            for start in (0..vocab).step_by(chunk_rows) {
                let end = (start + chunk_rows).min(vocab);
                let slice = weight.try_index((start as i32..end as i32, ..))?;
                let q =
                    crate::primitives::QuantizedLinear::quantize(&slice, group_size, bits, None)?;
                exec.materialize_all([&q.weight, &q.scales, &q.biases])?;
                w_chunks.push(q.weight);
                s_chunks.push(q.scales);
                b_chunks.push(q.biases);
            }
            let w_refs: Vec<&Array> = w_chunks.iter().collect();
            let s_refs: Vec<&Array> = s_chunks.iter().collect();
            let b_refs: Vec<&Array> = b_chunks.iter().collect();
            let w_all = concatenate_axis(&w_refs, 0)?;
            let s_all = concatenate_axis(&s_refs, 0)?;
            let b_all = concatenate_axis(&b_refs, 0)?;
            let spec = QuantSpec {
                group_size,
                bits,
                grid: crate::primitives::projection::QuantGrid::Computed,
            };
            let compute = s_all.dtype();
            let p = Projection::from_quantized_with_bias(w_all, s_all, b_all, bias, spec, compute)?;
            let mut arrs = Vec::new();
            p.push_arrays(&mut arrs);
            exec.materialize_all(arrs.iter())?;
            p
        };
        Ok(Some(proj))
    }

    /// Run the decoder over `input_ids` `[B, S]` at sequence `offset`, returning logits for **every**
    /// position `[B, S, vocab]`.
    pub fn forward(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Array> {
        let h = self.hidden(input_ids, cache, offset)?;
        self.project(&h)
    }

    /// Verify a candidate tree in one forward (feature SW-F328): `input_ids` `[1, rows]` are the
    /// anchor then the candidates in row order, `positions` each row's RoPE position (the
    /// anchor's plus its depth), `plan` the tree's shape and `mask` its additive ancestor-only
    /// mask over `[cache ‖ rows]`. Returns every row's logits `[1, rows, vocab]` and, when asked,
    /// the final-normalized hidden rows. The cache keeps the per-row state until
    /// [`Qwen35Cache::commit_tree`] or [`Qwen35Cache::abort_tree`].
    pub fn forward_tree(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        positions: &[i32],
        plan: std::sync::Arc<TreePlan>,
        mask: &Array,
        want_hidden: bool,
    ) -> Result<(Array, Option<Array>)> {
        self.refuse_streams("tree verification")?;
        cache.arm_tree(plan, mask);
        let h = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin_at(positions, compute())?;
        let h = self.hidden_from_embeds(&h, &cos, &sin, cache)?;
        let normalized = self.output_norm(&h)?;
        let logits = self.language_head()?.forward(&normalized)?;
        Ok((logits, want_hidden.then_some(normalized)))
    }

    /// [`Self::forward_tree`] with **hidden-state taps** (SW-7196): every row's logits
    /// `[1, rows, vocab]` and the outputs of decoder `layers` for every row, concatenated —
    /// `[1, rows, layers.len() · hidden]`, as [`Self::forward_tapped`]. Row `r`'s taps see only
    /// the cached prefix and `r`'s ancestors, so after [`Qwen35Cache::commit_tree`] the accepted
    /// branch's rows are the taps a linear forward of that branch returns — the rows a block
    /// draft's context reads.
    pub(crate) fn forward_tree_tapped(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        positions: &[i32],
        plan: std::sync::Arc<TreePlan>,
        mask: &Array,
        layers: &[usize],
    ) -> Result<(Array, Array)> {
        self.refuse_streams("tree verification")?;
        cache.arm_tree(plan, mask);
        let h0 = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin_at(positions, compute())?;
        let (tapped, h) =
            self.tapped_layers(h0, &cos, &sin, cache, layers, None, true, None, &[])?;
        Ok((self.project(&h)?, tapped))
    }

    /// Run the decoder and return logits for the **last** position only, `[B, vocab]` — the
    /// [`crate::decode::Decode::step`] contract (prefill + single-token decode).
    pub fn decode_logits(
        &self,
        input_ids: &Array,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Array> {
        self.push_tokens(input_ids, cache)?;
        let h = self.embed_tokens.forward(input_ids)?.as_dtype(compute())?;
        let (cos, sin) = self.rope.cos_sin(h.shape()[1], offset, compute())?;
        let h = self.prefill_from_embeds(&h, &cos, &sin, cache, false)?;
        self.project_last(&h)
    }

    /// Full-attention layers in the active visit schedule (`16` on Qwen3.6-27B).
    pub fn full_attention_layers(&self) -> usize {
        (0..self.cfg.visit_count())
            .filter(|&i| !self.cfg.is_linear(self.cfg.physical(i)))
            .count()
    }

    /// Linear Gated DeltaNet layers in the active visit schedule (`48` on Qwen3.6-27B).
    pub fn linear_layers(&self) -> usize {
        self.cfg.visit_count() - self.full_attention_layers()
    }

    /// Whether this hybrid model supports concurrent continuous batching (`B >= 1`).
    pub fn is_continuous_capable(&self) -> bool {
        self.lm_head.is_some() && self.cfg.sensenova_loop.is_none()
    }

    /// Bytes of persistent recurrent DeltaNet state (SSM `f32` state + conv tail) per linear
    /// layer multiplied by active linear layers and `states` per layer (no checkpoint ring -> `1`).
    pub fn recurrent_state_bytes(&self, states: usize) -> Option<u64> {
        let c = &self.cfg;
        let linear = u64::try_from(self.linear_layers()).ok()?;
        let states = u64::try_from(states.max(1)).ok()?;
        let hv = u64::try_from(c.linear_num_value_heads).ok()?;
        let dv = u64::try_from(c.linear_value_head_dim).ok()?;
        let dk = u64::try_from(c.linear_key_head_dim).ok()?;
        let hk = u64::try_from(c.linear_num_key_heads).ok()?;
        let conv_tail = u64::try_from(c.linear_conv_kernel_dim.max(1) - 1).ok()?;
        let conv_dim = hk
            .checked_mul(dk)?
            .checked_mul(2)?
            .checked_add(hv.checked_mul(dv)?)?;
        let conv_elem = crate::primitives::nn::dtype_bytes(self.compute_dtype());
        let ssm_bytes = hv.checked_mul(dv)?.checked_mul(dk)?.checked_mul(4)?;
        let conv_bytes = conv_tail.checked_mul(conv_dim)?.checked_mul(conv_elem)?;
        linear
            .checked_mul(states)?
            .checked_mul(ssm_bytes.checked_add(conv_bytes)?)
    }

    /// Bytes retained per active tree verification pass for compact branch replay (`SW-7354`):
    /// per linear layer, `[K - 1 + tree_rows + 1, conv_dim]` conv input + `(k, v, g, beta)`
    /// rank-1 vectors for `tree_rows + 1` physical rows (`~47 MiB` on 27B at `tree_rows = 16`,
    /// replacing `~2.45 GiB` of `[R, Hv, Dv, Dk]` SSM states). `None` on overflow.
    pub fn tree_replay_bytes(&self, tree_rows: usize) -> Option<u64> {
        let c = &self.cfg;
        let n = |v: i32| u64::try_from(v).ok();
        let linear = u64::try_from(self.linear_layers()).ok()?;
        let rows = u64::try_from(tree_rows).ok()?.checked_add(1)?;
        let hk = n(c.linear_num_key_heads)?;
        let dk = n(c.linear_key_head_dim)?;
        let hv = n(c.linear_num_value_heads)?;
        let dv = n(c.linear_value_head_dim)?;
        let conv_tail = n(c.linear_conv_kernel_dim.max(1) - 1)?;
        let conv_dim = hk
            .checked_mul(dk)?
            .checked_mul(2)?
            .checked_add(hv.checked_mul(dv)?)?;
        let conv_elem = crate::primitives::nn::dtype_bytes(self.compute_dtype());
        let cat_bytes = conv_tail
            .checked_add(rows)?
            .checked_mul(conv_dim)?
            .checked_mul(conv_elem)?;
        let k_bytes = rows.checked_mul(hk)?.checked_mul(dk)?.checked_mul(4)?;
        let v_bytes = rows.checked_mul(hv)?.checked_mul(dv)?.checked_mul(4)?;
        let gates_bytes = rows.checked_mul(hv)?.checked_mul(8)?; // g + beta (f32 each)
        linear.checked_mul(
            cat_bytes
                .checked_add(k_bytes)?
                .checked_add(v_bytes)?
                .checked_add(gates_bytes)?,
        )
    }

    /// Batched forward over `[B, S]` token ids with independent per-sequence [`Qwen35Cache`]s and
    /// explicit RoPE positions `[B * S]` (in row-major `[batch, seq]` order), returning `[B, vocab]`.
    pub fn decode_logits_per_seq(
        &self,
        input_ids: &Array,
        caches: &mut [&mut Qwen35Cache],
        positions: &[i32],
    ) -> Result<Array> {
        if !self.is_continuous_capable() {
            return Err(Error::Unsupported(
                "decode_logits_per_seq is unavailable for headless or SenseNova Loop models".into(),
            ));
        }
        let sh = input_ids.shape();
        if sh.len() != 2 || sh[0] <= 0 || sh[1] <= 0 {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: expected non-empty [b, s], got {sh:?}"
            )));
        }
        let (b, s) = (sh[0], sh[1]);
        if caches.len() != b as usize {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        for c in caches.iter_mut() {
            c.check_plan(&self.cfg)?;
            if c.tree_bytes() > 0 {
                return Err(Error::Unsupported(
                    "decode_logits_per_seq does not run on caches with an active tree verify"
                        .into(),
                ));
            }
            c.close_checkpoints();
        }
        if self.streams.is_some() {
            let ids = host_ids(input_ids)?;
            for (cache, ids) in caches.iter_mut().zip(ids.chunks(s as usize)) {
                cache.push_tokens(ids)?;
            }
        }
        let dtype = compute();
        let mut h = self.embed_tokens.forward(input_ids)?.as_dtype(dtype)?;
        let (cos, sin) = self.rope.cos_sin_at(positions, dtype)?;
        let rd = self.rope.dim();
        let cos = cos.reshape(&[b, s, rd])?;
        let sin = sin.reshape(&[b, s, rd])?;
        self.stack.run_visits(&self.cfg, |i, layer| {
            if let Some(streams) = &self.streams {
                let mut states: Vec<_> = caches
                    .iter_mut()
                    .filter_map(|c| c.streams.as_mut())
                    .collect();
                h = streams.enter_layer(i, &h, &mut states, self.eps)?;
            }
            h = layer.forward_per_seq(&h, &cos, &sin, caches, i)?;
            let mut boundary = vec![h.clone()];
            for cache in caches.iter() {
                cache.push_layer_boundary_arrays(i, &mut boundary);
            }
            Ok(boundary)
        })?;
        if self.streams.is_some() {
            // As in `visit`.
            MlxExecPolicy::new().async_eval(caches.iter().flat_map(|c| c.stream_arrays()))?;
        }
        self.project_last(&h)
    }

    /// Batched speculative verification forward over `[B, S]` token ids with independent
    /// per-sequence [`Qwen35Cache`]s and explicit RoPE positions `[B * S]` (SW-7432).
    ///
    /// Unlike [`Self::decode_logits_per_seq`], open checkpoint windows on `caches` are preserved
    /// so every slot can roll back rejected draft tokens via [`Qwen35Cache::truncate`], and logits
    /// are returned for **all** `S` positions (`[B, S, vocab]`). Optionally returns MTP hidden rows
    /// (`[B, S, hidden]` or Qwen4 residual streams) and/or concatenated layer taps (`[B, S,
    /// layers.len() * hidden]`) for block-draft proposers in the same batched pass.
    pub(crate) fn verify_per_seq(
        &self,
        input_ids: &Array,
        caches: &mut [&mut Qwen35Cache],
        positions: &[i32],
        want_mtp_hidden: bool,
        tap_layers: Option<&[usize]>,
    ) -> Result<PerSeqVerifyOutput> {
        if !self.is_continuous_capable() {
            return Err(Error::Unsupported(
                "verify_per_seq is unavailable for headless or SenseNova Loop models".into(),
            ));
        }
        let sh = input_ids.shape();
        if sh.len() != 2 || sh[0] <= 0 || sh[1] <= 0 {
            return Err(Error::Msg(format!(
                "verify_per_seq: expected non-empty [b, s], got {sh:?}"
            )));
        }
        let (b, s) = (sh[0], sh[1]);
        if caches.len() != b as usize {
            return Err(Error::Msg(format!(
                "verify_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != (b * s) as usize {
            return Err(Error::Msg(format!(
                "verify_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        for c in caches.iter_mut() {
            c.check_plan(&self.cfg)?;
            if c.tree_bytes() > 0 {
                return Err(Error::Unsupported(
                    "verify_per_seq does not run on caches with an active tree verify".into(),
                ));
            }
        }
        if self.streams.is_some() {
            let ids = host_ids(input_ids)?;
            for (cache, ids) in caches.iter_mut().zip(ids.chunks(s as usize)) {
                cache.push_tokens(ids)?;
            }
        }
        let dtype = compute();
        let mut h = self.embed_tokens.forward(input_ids)?.as_dtype(dtype)?;
        let (cos, sin) = self.rope.cos_sin_at(positions, dtype)?;
        let rd = self.rope.dim();
        let cos = cos.reshape(&[b, s, rd])?;
        let sin = sin.reshape(&[b, s, rd])?;
        let mut taps: Vec<Option<Array>> =
            tap_layers.map_or_else(Vec::new, |l| vec![None; l.len()]);
        self.stack.run_visits(&self.cfg, |i, layer| {
            if let Some(streams) = &self.streams {
                let mut states: Vec<_> = caches
                    .iter_mut()
                    .filter_map(|c| c.streams.as_mut())
                    .collect();
                h = streams.enter_layer(i, &h, &mut states, self.eps)?;
            }
            let mut read = None;
            h = layer.forward_per_seq_tapped(&h, &cos, &sin, caches, i, &mut read)?;
            let mut boundary = vec![h.clone()];
            for cache in caches.iter() {
                cache.push_layer_boundary_arrays(i, &mut boundary);
            }
            if let Some(layers) = tap_layers {
                let (tapped_layer, x) = match self.streams {
                    Some(_) => (i.checked_sub(1), read.as_ref().unwrap_or(&h)),
                    None => (Some(i), &h),
                };
                for (tap, _) in taps
                    .iter_mut()
                    .zip(layers)
                    .filter(|(_, &l)| Some(l) == tapped_layer)
                {
                    let t = x.clone();
                    boundary.push(t.clone());
                    *tap = Some(t);
                }
            }
            Ok(boundary)
        })?;
        if self.streams.is_some() {
            MlxExecPolicy::new().async_eval(caches.iter().flat_map(|c| c.stream_arrays()))?;
        }
        let tapped_hidden = if let Some(layers) = tap_layers {
            let collected: Vec<Array> =
                taps.into_iter().collect::<Option<_>>().ok_or_else(|| {
                    Error::Config(format!(
                        "qwen3_5: tapped layers {layers:?} outside the {}-layer decoder",
                        self.cfg.num_layers
                    ))
                })?;
            let refs: Vec<&Array> = collected.iter().collect();
            Some(concatenate_axis(&refs, 2)?)
        } else {
            None
        };
        let (mtp_hidden, logits) = if want_mtp_hidden {
            let (rows, logits) = self.mtp_rows_and_logits(h)?;
            (Some(rows), logits)
        } else {
            (None, self.project(&h)?)
        };
        Ok(PerSeqVerifyOutput {
            logits,
            mtp_hidden,
            tapped_hidden,
        })
    }

    /// Embed token ids `[B, S]` → `[B, S, hidden]` in the compute dtype — the splice point where the
    /// multimodal path overwrites image-token rows with the encoder's projected patch features
    /// ([`Self::splice_image_features`]).
    pub fn embed_input_ids(&self, input_ids: &Array) -> Result<Array> {
        Ok(self.embed_tokens.forward(input_ids)?.as_dtype(compute())?)
    }

    /// Replace the `image_token_id` rows of `embeds` `[1, S, hidden]` with `image_features`
    /// `[num_image_tokens, hidden]` (the vision encoder's projected, merged patch rows), in sequence
    /// order. The number of image-token positions must equal the feature-row count.
    pub fn splice_image_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        image_features: &Array,
        image_token_id: i32,
    ) -> Result<Array> {
        self.splice_vision_features(embeds, input_ids, image_features, &[image_token_id])
    }

    /// Replace every row whose id is **any** of `placeholder_tokens` (`<|image_pad|>` and/or
    /// `<|video_pad|>`) with the next `vision_features` row, in sequence order — the multimodal splice
    /// for a mixed image+video prompt. Features must be concatenated in the same order the
    /// placeholders appear. Reduces to [`Self::splice_image_features`] for a single token.
    pub fn splice_vision_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        vision_features: &Array,
        placeholder_tokens: &[i32],
    ) -> Result<Array> {
        // Invalid-input diagnostics use the shared helper's `vlm splice` prefix; successful output
        // is byte-identical to the former Qwen3.5-local implementation.
        deepstack::splice_vision_features(
            embeds,
            input_ids,
            vision_features,
            placeholder_tokens,
            self.cfg.hidden_size,
            compute(),
        )
    }

    /// Compute the interleaved M-RoPE 3-D position rows (`get_rope_index`, B=1) for `input_ids`
    /// containing `image_grid_thw`-described `image_token_id` runs, plus the `mrope_delta`
    /// (`max_position + 1 − len`) the decode loop adds to continue positions after the prompt.
    ///
    /// The image-only entry point — the multimodal prefill path. See
    /// [`Self::mrope_positions_mm`] for the general (image + video) port; this forwards to it with
    /// no video runs.
    pub fn mrope_positions(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        self.mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            &[],
            image_token_id, // unused: no video runs
            spatial_merge_size,
        )
    }

    /// The full Qwen3-VL `get_rope_index` port (B=1), covering **both** image and video vision runs.
    ///
    /// Text tokens advance all three axes (t,h,w) by 1. A vision run lays its tokens over the
    /// `(t, h/merge, w/merge)` grid — temporal index per frame, height = row, width = col — offset by
    /// the shared cursor `st_idx` (`= max(prev block) + 1`), then advances the cursor by
    /// `max(grid_t, h/merge, w/merge)` (the reference's `llm_positions.max() + 1`).
    ///
    /// **Qwen3-VL video is the synthetic time axis.** Unlike a single multi-`t` block, Qwen3-VL
    /// separates frames with timestamp text, so the processor emits one `video_token_id` run **per
    /// frame** and the model splits `video_grid_thw` via `repeat_interleave(t); t ← 1`. Each frame is
    /// thus its own `gt = 1` block, and the temporal index **resets to 0 each frame** (the frames are
    /// ordered only by the advancing cursor). We mirror that by expanding each `[t, h, w]` video grid
    /// into `t` per-frame `[1, h, w]` blocks, one per consecutive video-token run. Image grids are
    /// consumed one run per `image_grid_thw` entry (Qwen3-VL images are always `gt = 1`).
    ///
    /// `spatial_merge_size` comes from the vision config. Returns `(t_row, h_row, w_row, mrope_delta)`.
    pub fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        // Invalid-input diagnostics use the shared helper's `vlm mrope` prefix; successful position
        // rows and continuation delta are identical to the former Qwen3.5-local implementation.
        deepstack::mrope_positions_mm(
            input_ids,
            image_grid_thw,
            image_token_id,
            video_grid_thw,
            video_token_id,
            spatial_merge_size,
        )
    }

    /// Run the decoder over precomputed input `embeds` `[1, S, hidden]` (text embeds with image
    /// features spliced in) using **interleaved M-RoPE** from the explicit 3-D `positions`
    /// (temporal/height/width rows, each length `S`), returning last-position logits `[1, vocab]`.
    /// With all three rows equal (text-only) this is bit-identical to [`Self::decode_logits`].
    pub fn decode_logits_from_embeds(
        &self,
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
    ) -> Result<Array> {
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let h = self.prefill_from_embeds(&embeds.as_dtype(compute())?, &cos, &sin, cache, false)?;
        self.project_last(&h)
    }

    /// Run the decoder over precomputed input `embeds` `[1, S, hidden]` with interleaved M-RoPE
    /// (the multimodal embeds path) **and DeepStack feature fusion**: after decoder layer `i`, for
    /// `i < deepstack.len()`, the `i`-th tapped/merged ViT feature set is added to the visual-token
    /// rows of the running hidden states (`visual_pos_mask[p]` marks an image-token position).
    ///
    /// This is the Qwen3-VL DeepStack seam (`Qwen3VLTextModel.forward` + `_deepstack_process`):
    /// `deepstack` carries the `deepstack_features` produced by the vision tower at its tap layers,
    /// projected to `out_hidden_size == hidden`, and is injected into the *first* `len(deepstack)`
    /// decoder layers (HF indexes by decoder position, not by the vision tap index). Returns
    /// last-position logits `[1, vocab]`. With an empty `deepstack` this equals
    /// [`Self::decode_logits_from_embeds`].
    ///
    /// Qwen4 also reads the prompt's token ids: pass them through
    /// [`VlmDecode::prefill_with_deepstack`](crate::models::VlmDecode::prefill_with_deepstack).
    pub fn decode_logits_from_embeds_with_deepstack(
        &self,
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        cache.check_plan(&self.cfg)?;
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let h =
            self.deepstack_prefill(embeds, &cos, &sin, cache, visual_pos_mask, deepstack, false)?;
        self.project_last(&h)
    }

    /// The decoder over a fused multimodal prompt: every position's states, or with `all` false at
    /// least the last one's.
    #[allow(clippy::too_many_arguments)]
    fn deepstack_prefill(
        &self,
        embeds: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
        all: bool,
    ) -> Result<Array> {
        let h0 = embeds.as_dtype(compute())?;
        if self.streams.is_some() {
            if !deepstack.is_empty() {
                return Err(Error::Unsupported(
                    "qwen4: DeepStack features have no defined place in its residual streams"
                        .into(),
                ));
            }
            return self.prefill_from_embeds(&h0, cos, sin, cache, all);
        }
        let s = h0.shape()[1];
        if let Some(chunk) = qwen4::small_prefill_tokens() {
            if s > chunk {
                use mlx_rs::ops::indexing::TryIndexOp;
                cache.capture_across(cache.offset() + s);
                let mut vis_offset = 0i32;
                let mut kept = Vec::new();
                for piece in qwen4::prefill_pieces(s) {
                    let end = piece.end;
                    let part = |a: &Array| qwen4::prefill_piece(a, &piece);
                    let (h_in, cos_p, sin_p) = (part(&h0)?, part(cos)?, part(sin)?);
                    let mask_piece = &visual_pos_mask[piece.start as usize..end as usize];
                    let vis_count = mask_piece.iter().filter(|&&m| m).count() as i32;
                    let deepstack_piece: Vec<Array> = if vis_count == 0 || deepstack.is_empty() {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| {
                                f.try_index((vis_offset..vis_offset + vis_count, ..))
                                    .map_err(Error::from)
                            })
                            .collect::<Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    let h = self.run_deepstack_visits(
                        &h_in,
                        &cos_p,
                        &sin_p,
                        cache,
                        mask_piece,
                        &deepstack_piece,
                    )?;
                    if end < s {
                        cache.materialize(all.then_some(&h))?;
                    }
                    if all || end == s {
                        kept.push(h);
                    } else {
                        drop(h);
                    }
                    if end < s {
                        qwen4::between_pieces()?;
                    }
                }
                return qwen4::join(kept, 1);
            }
        }
        self.run_deepstack_visits(&h0, cos, sin, cache, visual_pos_mask, deepstack)
    }

    /// The logits at every position of a fused multimodal prompt without DeepStack features, handed
    /// to `on_row` in order. The prompt runs in the pieces Qwen4's prefill has.
    pub(crate) fn each_logits_from_embeds(
        &self,
        input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> Result<()> {
        use mlx_rs::ops::indexing::TryIndexOp;
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            compute(),
        )?;
        let embeds = embeds.as_dtype(compute())?;
        let mut cache = self.new_cache();
        cache.push_tokens(input_ids)?;
        let len = input_ids.len() as i32;
        let step = qwen4::prefill_tokens();
        for start in (0..len).step_by(step as usize) {
            let end = len.min(start + step);
            let part = |a: &Array| a.try_index((.., start..end, ..));
            let h =
                self.hidden_from_embeds(&part(&embeds)?, &part(&cos)?, &part(&sin)?, &mut cache)?;
            cache.materialize(Some(&h))?;
            for row in 0..end - start {
                let logits = self.project(&h.try_index((.., row..row + 1, ..))?)?;
                on_row(&crate::primitives::nn::to_f32_host(&logits)?);
            }
        }
        Ok(())
    }

    /// Build from a loaded checkpoint (dense). See [`Qwen35Model::from_weights_with`].
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen35Config) -> Result<Self> {
        Self::from_weights_with(w, prefix, cfg, None)
    }

    /// Build only the text decoder and final norm, without reading or allocating an LM head.
    /// `prefix` is the exact decoder root, including any frozen `language_model` wrapper.
    /// Parse wrapped configurations with [`Qwen35Config::from_json`].
    pub fn from_weights_headless(w: &Weights, prefix: &str, cfg: Qwen35Config) -> Result<Self> {
        Self::materialized(w, Self::build_headless_lazy(w, prefix, cfg)?)
    }

    /// Headless dense BF16 decoder with the frozen MOSS Transformers precision boundaries.
    /// Norms, normalized-Q scaling, delta decay and depthwise convolution follow the frozen HF
    /// intermediate casts; weights/projections and hidden outputs remain BF16.
    /// Shared constructors retain their native arithmetic. This profile does not support
    /// quantized, MoE or Prism decoders.
    pub fn from_weights_headless_moss_frozen_hf(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
    ) -> Result<Self> {
        Self::materialized(
            w,
            Self::from_weights_layout(
                w,
                prefix,
                cfg,
                None,
                None,
                false,
                PrecisionProfile::MossFrozenHf,
            )?,
        )
    }

    // Keep headless graph construction private: production loads cross the same coherence boundary.
    fn build_headless_lazy(w: &Weights, prefix: &str, cfg: Qwen35Config) -> Result<Self> {
        Self::from_weights_layout(w, prefix, cfg, None, None, false, PrecisionProfile::Native)
    }

    /// Build from a loaded checkpoint, optionally quantizing the large projections on load.
    ///
    /// `prefix` is the **decoder root** path: keys are read as `{prefix}.embed_tokens.weight`,
    /// `{prefix}.norm.weight`, `{prefix}.layers.{i}.…`. For the VLM-wrapped Qwen3.6 checkpoint this
    /// is `model.language_model`; `lm_head.weight` lives at the **checkpoint root** (untied), not
    /// under the prefix. `quant` (Q4/Q8) is applied to the big matmuls (in/out projections,
    /// attention q/k/v/o, MLP); the per-head decay/delta projections, conv, `A_log`/`dt_bias`, and
    /// all norms stay dense.
    pub fn from_weights_with(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::materialized(w, Self::build_lazy(w, prefix, cfg, quant)?)
    }

    /// Build the Qwen3.5 decoder directly over a validated Prism MLX 2-bit pack.
    pub fn from_prism_weights(w: &Weights, cfg: Qwen35Config, pack: &PrismMlxPack) -> Result<Self> {
        Self::materialized(w, Self::build_prism_lazy(w, cfg, pack)?)
    }

    /// [`Qwen35Model::from_weights_with`] without evaluating anything: every array is a lazy graph
    /// over `w`'s sources. The provider materializes it group by group with
    /// [`Weights::materialize_groups`], releasing each group's consumed sources (sc-24446); a
    /// caller that keeps the map uses [`Qwen35Model::from_weights_with`] instead.
    pub fn build_lazy(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::from_weights_layout(w, prefix, cfg, quant, None, true, PrecisionProfile::Native)
    }

    /// Build a Qwen3.5 / Qwen4 / SenseNova-Loop decoder whose trunk stays resident while its
    /// decoder layers stream from `source` in `window_size`-layer windows (`SW-7428` / `OPT-1`).
    ///
    /// `w` must contain the non-layer trunk tensors (`embed_tokens`, `norm` / Qwen4 streams,
    /// `lm_head`, optional `mtp.*`); decoder layers are NOT read from `w`.
    pub fn build_sequential_lazy(
        w: &Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
        window_size: usize,
    ) -> Result<Self> {
        Self::from_weights_layout_with_residency(
            w,
            prefix,
            cfg,
            quant,
            None,
            Some((source, window_size)),
            true,
            PrecisionProfile::Native,
        )
    }

    /// Build and materialize a sequentially streamed Qwen3.5 / Qwen4 decoder directly from
    /// `source`, loading only non-layer trunk weights up front.
    pub fn from_source_sequential(
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
        window_size: usize,
    ) -> Result<Self> {
        let mut w = source.open_non_layer()?;
        if cfg.qwen4.is_some() {
            if let crate::residency::StreamedWeightsSource::Dir(dir)
            | crate::residency::StreamedWeightsSource::ValidatedDir { dir, .. } = &source
            {
                w.lookup_dir = Some(dir.clone());
            }
        }
        let model = Self::build_sequential_lazy(&w, source, prefix, cfg, quant, window_size)?;
        Self::materialized(&w, model)
    }

    /// [`Qwen35Model::from_prism_weights`] without evaluating anything (see
    /// [`Qwen35Model::build_lazy`]).
    pub(crate) fn build_prism_lazy(
        w: &Weights,
        cfg: Qwen35Config,
        pack: &PrismMlxPack,
    ) -> Result<Self> {
        Self::from_weights_layout_with_residency(
            w,
            "language_model.model",
            cfg,
            None,
            Some(pack),
            None,
            true,
            PrecisionProfile::Native,
        )
    }

    /// Sequential-layer counterpart to [`Self::build_prism_lazy`].
    pub(crate) fn build_prism_sequential_lazy(
        w: &Weights,
        source: crate::residency::StreamedWeightsSource,
        cfg: Qwen35Config,
        pack: &PrismMlxPack,
        window_size: usize,
    ) -> Result<Self> {
        Self::from_weights_layout_with_residency(
            w,
            "language_model.model",
            cfg,
            None,
            Some(pack),
            Some((source, window_size)),
            true,
            PrecisionProfile::Native,
        )
    }

    /// The caller-owned-map load boundary: every source this constructor read is verified
    /// resident (sc-22414) and every derived array evaluated (sc-24446) before the model is
    /// returned, so no forward reads a weight or builds one inside its command stream (sc-24245).
    fn materialized(w: &Weights, model: Self) -> Result<Self> {
        w.verify_accessed_gpu_view()?;
        crate::primitives::weights::eval_groups(&model.param_groups())?;
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_layout(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
        prism: Option<&PrismMlxPack>,
        with_lm_head: bool,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        Self::from_weights_layout_with_residency(
            w,
            prefix,
            cfg,
            quant,
            prism,
            None,
            with_lm_head,
            precision,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_layout_with_residency(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
        prism: Option<&PrismMlxPack>,
        stream_source: Option<(crate::residency::StreamedWeightsSource, usize)>,
        with_lm_head: bool,
        precision: PrecisionProfile,
    ) -> Result<Self> {
        if precision == PrecisionProfile::MossFrozenHf
            && (with_lm_head
                || prism.is_some()
                || quant.is_some()
                || cfg.quantization.is_some()
                || cfg.moe.is_some()
                || compute() != Dtype::Bfloat16)
        {
            return Err(Error::Config(
                "MOSS frozen-HF precision requires a dense unquantized BF16 headless decoder"
                    .into(),
            ));
        }
        let precision = match &cfg.qwen4 {
            Some(qwen4) => PrecisionProfile::Qwen4 {
                gate: qwen4.output_gate,
            },
            None if cfg.sensenova_loop.is_some() => PrecisionProfile::SenseNovaFrozenHf,
            None => precision,
        };
        if cfg.sensenova_loop.is_some() && quant.is_some() {
            return Err(Error::Config(
                "SenseNova-Loop-9B requires a stored native MLX Q4/Q8 tier for quantized execution"
                    .into(),
            ));
        }
        let eps = cfg.rms_norm_eps;
        let req = |key: String| -> Result<Array> { Ok(w.require(&key)?.as_dtype(compute())?) };
        // Dense HF Qwen3.6 norms are zero-centered. Frozen Prism/Bonsai artifacts have already
        // converted every ordinary RMSNorm tensor to its direct multiplier and must remain raw.
        let norm_w = |key: String| -> Result<Array> {
            let t = req(key)?;
            precision.norm_weight(t, prism.is_some())
        };
        let bindings_before = w.native_bindings();
        let stored_quant = cfg.quantization;
        if prism.is_some() && (stored_quant.is_some() || quant.is_some()) {
            return Err(Error::Config(
                "Prism packed weights cannot be combined with generic Q4/Q8 quantization".into(),
            ));
        }
        if stored_quant.is_some() && quant.is_some() {
            return Err(Error::Config(
                "qwen3_5 cannot combine stored quantized weights with load-time quantization"
                    .into(),
            ));
        }
        let saw_stored = Cell::new(false);
        // Per tensor: its per-module entry (a mixed tier, SW-7201), else the snapshot-wide format.
        let overrides = cfg.quantization_overrides.clone();
        let stored_spec = |stem: &str| overrides.get(stem).copied().or(stored_quant);
        let proj_q = |key: String| -> Result<Projection> {
            if let Some(pack) = prism {
                return Ok(Projection::Prism(pack.linear(w, &key, compute())?));
            }
            let stem = key.strip_suffix(".weight").unwrap_or(&key);
            load_projection(w, &key, stored_spec(stem), quant, &saw_stored)
        };
        // A matrix the plain tiers keep dense (`in_proj_a` / `in_proj_b`, the LM head) is read as
        // stored when a fully quantized tier (SW-7201) stores its `.scales` part, else dense.
        let stored_part = |key: &str| -> Option<String> {
            let stem = key.strip_suffix(".weight").unwrap_or(key);
            (prism.is_none() && w.contains(&format!("{stem}.scales"))).then(|| stem.to_string())
        };
        let proj_dense = |key: String| -> Result<Projection> {
            if let Some(native) = Projection::native(w, &key, false)? {
                return Ok(native);
            }
            match stored_part(&key) {
                Some(stem) => load_projection(w, &key, stored_spec(&stem), None, &saw_stored),
                None => Projection::load(w.require(&key)?.as_dtype(compute())?, None),
            }
        };
        let dp = |s: &str| {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };
        // A Qwen4 load that quantizes holds what the prepared tier holds: the embedding and the LM
        // head at 8 bits, and lookup rows at the tier's precision.
        let vocabulary_quant = quant
            .filter(|_| cfg.qwen4.is_some())
            .map(|spec| QuantSpec { bits: 8, ..spec });

        let embed_key = dp("embed_tokens.weight");
        let embed_tokens = if let Some(pack) = prism {
            TokenEmbedding::Prism(pack.embedding(w, &embed_key)?)
        } else if let Some(Projection::Native(p)) = Projection::native(w, &embed_key, false)? {
            TokenEmbedding::Native(p)
        } else if let Some(stem) = stored_part(&embed_key) {
            let spec = stored_spec(&stem).ok_or_else(|| {
                Error::Config(format!(
                    "snapshot stores quantized tensor `{stem}.scales` but config.json has no \
                     `quantization` block"
                ))
            })?;
            saw_stored.set(true);
            TokenEmbedding::Quantized(
                QuantizedEmbedding::from_quantized(
                    w.require(&embed_key)?.clone(),
                    w.require(&format!("{stem}.scales"))?.clone(),
                    w.require(&format!("{stem}.biases"))?.clone(),
                    spec.group_size,
                    spec.bits,
                    compute(),
                )
                .map_err(|e| Error::Config(format!("stored quantized `{stem}`: {e}")))?,
            )
        } else if let Some(spec) = vocabulary_quant {
            let q = QuantizedLinear::quantize(
                &req(embed_key.clone())?,
                spec.group_size,
                spec.bits,
                None,
            )?;
            let (group, bits) = (q.group_size, q.bits);
            TokenEmbedding::Quantized(QuantizedEmbedding::from_quantized(
                q.weight,
                q.scales,
                q.biases,
                group,
                bits,
                compute(),
            )?)
        } else {
            TokenEmbedding::Dense(req(embed_key.clone())?)
        };
        if let TokenEmbedding::Quantized(q) = &embed_tokens {
            if q.hidden_size() != cfg.hidden_size {
                return Err(Error::Config(format!(
                    "stored quantized `{embed_key}` reconstructs width {} but hidden_size is {} \
                     (its per-module bits disagree with the stored words)",
                    q.hidden_size(),
                    cfg.hidden_size
                )));
            }
        }
        let (norm, streams) = match &cfg.qwen4 {
            None => (OutputNorm::Rms(norm_w(dp("norm.weight"))?), None),
            Some(q) => (
                OutputNorm::Streams(Box::new(qwen4::StreamMixer::load(
                    w,
                    &dp("hyper_connection_mixer"),
                    q.residual_streams,
                    false,
                    precision,
                )?)),
                Some(qwen4::Streams::load(
                    w,
                    prefix,
                    q,
                    quant.map(crate::snapshot::qwen4_table_format).transpose()?,
                    precision,
                )?),
            ),
        };
        let lm_head = if !with_lm_head {
            None
        } else {
            Some(if cfg.tie_word_embeddings {
                if prism.is_some() {
                    return Err(Error::Config(
                        "Prism requires an explicit packed lm_head; tied embeddings are unsupported"
                            .into(),
                    ));
                }
                embed_tokens.tied_projection()
            } else if let Some(pack) = prism {
                Projection::Prism(pack.linear(w, "language_model.lm_head.weight", compute())?)
            } else if vocabulary_quant.is_some() {
                load_projection(w, "lm_head.weight", None, vocabulary_quant, &saw_stored)?
            } else {
                proj_dense("lm_head.weight".to_string())?
            })
        };

        let is_sequential = stream_source.is_some();
        let (stack, sequential_native_projections) = match stream_source {
            None => {
                let mut layers = Vec::with_capacity(cfg.num_layers);
                for i in 0..cfg.num_layers {
                    layers.push(build_decoder_layer(
                        w,
                        prefix,
                        &cfg,
                        quant,
                        prism,
                        precision,
                        i,
                        &saw_stored,
                    )?);
                }
                (Qwen35Stack::Resident(layers), false)
            }
            Some((source, window_size)) => {
                let shard_plan = source.resolve_shard_plan()?;
                let has_native = if prism.is_some() {
                    false
                } else {
                    shard_plan.has_native_decoder_projections(cfg.num_layers)?
                };
                (
                    Qwen35Stack::Sequential(Box::new(Qwen35SequentialStack::new(
                        shard_plan,
                        prefix.to_owned(),
                        quant,
                        prism.cloned(),
                        precision,
                        window_size,
                    ))),
                    has_native,
                )
            }
        };

        // The configured native head, by the rule Candle loads by too (E2, E8): built when
        // complete; a declared head the snapshot does not carry, or a variant this runtime does
        // not run (more than one layer, dedicated embeddings), loads the target plain with the
        // reason named — and the config then prices no head state; a PARTIAL `mtp.*` set still
        // fails the load in `build_mtp_predictor` (a missing tensor is integrity, not absence).
        let mut cfg = cfg;
        let mut mtp_fallback = None;
        let mtp = if !with_lm_head || cfg.sensenova_loop.is_some() {
            cfg.mtp_num_hidden_layers = 0;
            None
        } else {
            match core_llm::native_mtp_plan(
                cfg.mtp_num_hidden_layers,
                cfg.mtp_use_dedicated_embeddings,
                w.keys().any(|key| key.starts_with("mtp.")),
            )
            .map_err(|e| Error::Config(e.to_string()))?
            {
                core_llm::NativeMtp::Absent => None,
                // The predictor layer carries the body's FFN choice: the dense MLP (27B) or the
                // sparse-MoE block (35B-A3B), in either expert layout (vLLM `qwen3_5_mtp.py`,
                // sc-24438).
                core_llm::NativeMtp::Build => Some(build_mtp_predictor(
                    w,
                    &cfg,
                    "mtp.",
                    &|key| proj_q(key),
                    &|key| norm_w(key),
                    &|lp| build_ffn(w, lp, &cfg, quant, &proj_q),
                )?),
                core_llm::NativeMtp::Fallback(why) => {
                    mtp_fallback = Some(why);
                    cfg.mtp_num_hidden_layers = 0;
                    None
                }
            }
        };

        let rope = if let Some(plan) = cfg.sensenova_loop {
            let (frequencies, factor) = plan.yarn_frequencies();
            Rope::scaled_neox(frequencies, factor)
        } else {
            Rope::partial(cfg.rotary_dim(), cfg.rope_theta, false)
        };
        let stored_quant_active = saw_stored.get()
            || (is_sequential
                && (stored_quant.is_some() || !cfg.quantization_overrides.is_empty()));
        let model = Self {
            precision,
            embed_tokens,
            stack,
            norm,
            lm_head,
            rope,
            mtp,
            mtp_fallback,
            eps,
            cfg,
            quantized: prism.is_some() || quant.is_some() || stored_quant_active,
            adapter_workspace_per_token: 0,
            native_projections: w.native_bindings() != bindings_before
                || sequential_native_projections,
            resident_quant: match prism {
                Some(_) => None,
                None if stored_quant_active => stored_quant,
                None => quant,
            },
            prism: prism.is_some(),
            streams,
        };
        Ok(model)
    }
}

/// Build one physical Qwen3.5 / Qwen4 / SenseNova-Loop [`DecoderLayer`] from `w` at layer index
/// `i`. Shared verbatim between resident load and [`Qwen35SequentialStack`] per-pass streaming.
#[allow(clippy::too_many_arguments)]
fn build_decoder_layer(
    w: &Weights,
    prefix: &str,
    cfg: &Qwen35Config,
    quant: Option<QuantSpec>,
    prism: Option<&PrismMlxPack>,
    precision: PrecisionProfile,
    i: usize,
    saw_stored: &Cell<bool>,
) -> Result<DecoderLayer> {
    let eps = cfg.rms_norm_eps;
    let req = |key: String| -> Result<Array> { Ok(w.require(&key)?.as_dtype(compute())?) };
    let norm_w = |key: String| -> Result<Array> {
        let t = req(key)?;
        precision.norm_weight(t, prism.is_some())
    };
    let stored_quant = cfg.quantization;
    let stored_spec = |stem: &str| {
        cfg.quantization_overrides
            .get(stem)
            .copied()
            .or(stored_quant)
    };
    let proj_q = |key: String| -> Result<Projection> {
        if let Some(pack) = prism {
            return Ok(Projection::Prism(pack.linear(w, &key, compute())?));
        }
        let stem = key.strip_suffix(".weight").unwrap_or(&key);
        load_projection(w, &key, stored_spec(stem), quant, saw_stored)
    };
    let stored_part = |key: &str| -> Option<String> {
        let stem = key.strip_suffix(".weight").unwrap_or(key);
        (prism.is_none() && w.contains(&format!("{stem}.scales"))).then(|| stem.to_string())
    };
    let proj_dense = |key: String| -> Result<Projection> {
        if let Some(native) = Projection::native(w, &key, false)? {
            return Ok(native);
        }
        match stored_part(&key) {
            Some(stem) => load_projection(w, &key, stored_spec(&stem), None, saw_stored),
            None => Projection::load(w.require(&key)?.as_dtype(compute())?, None),
        }
    };
    let dp = |s: &str| {
        if prefix.is_empty() {
            s.to_string()
        } else {
            format!("{prefix}.{s}")
        }
    };
    let lp = |s: &str| dp(&format!("layers.{i}.{s}"));
    let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
    let value_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
    let conv_dim = key_dim * 2 + value_dim;

    let mixer = if cfg.is_linear(i) {
        // conv1d.weight is [conv_dim, 1, K] (HF) → squeeze the singleton to [conv_dim, K].
        let conv_weight = req(lp("linear_attn.conv1d.weight"))?
            .reshape(&[conv_dim, cfg.linear_conv_kernel_dim])?;
        let in_proj = DeltaInProj::from_parts([
            proj_q(lp("linear_attn.in_proj_qkv.weight"))?,
            proj_q(lp("linear_attn.in_proj_z.weight"))?,
            proj_dense(lp("linear_attn.in_proj_a.weight"))?,
            proj_dense(lp("linear_attn.in_proj_b.weight"))?,
        ])?;
        Mixer::Delta(GatedDeltaNet {
            precision,
            in_proj,
            conv_weight,
            // HF's BF16 loader narrows these source FP32 tensors to their
            // initialized module dtype. compute_g widens them for the decay.
            a_log: req(lp("linear_attn.A_log"))?,
            dt_bias: req(lp("linear_attn.dt_bias"))?,
            norm_weight: req(lp("linear_attn.norm.weight"))?,
            out_proj: proj_q(lp("linear_attn.out_proj.weight"))?,
            num_k_heads: cfg.linear_num_key_heads,
            num_v_heads: cfg.linear_num_value_heads,
            head_k_dim: cfg.linear_key_head_dim,
            head_v_dim: cfg.linear_value_head_dim,
            value_dim,
            conv_dim,
            conv_kernel: cfg.linear_conv_kernel_dim,
            eps,
        })
    } else {
        let qkv = HorizGroup::from_parts([
            proj_q(lp("self_attn.q_proj.weight"))?,
            proj_q(lp("self_attn.k_proj.weight"))?,
            proj_q(lp("self_attn.v_proj.weight"))?,
        ])?;
        Mixer::Attn(Qwen35Attention {
            precision,
            qkv,
            o_proj: proj_q(lp("self_attn.o_proj.weight"))?,
            q_norm: norm_w(lp("self_attn.q_norm.weight"))?,
            k_norm: norm_w(lp("self_attn.k_norm.weight"))?,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f32).powf(-0.5),
            eps,
            index: cfg
                .qwen4
                .as_ref()
                .map(|q| {
                    qwen4::SparseIndex::load(
                        w,
                        &lp("self_attn.indexer"),
                        q.sparse_attention,
                        eps,
                        precision,
                    )
                })
                .transpose()?,
        })
    };
    let ffn = build_ffn(w, &dp(&format!("layers.{i}.")), cfg, quant, &proj_q)?;
    let residual = match &cfg.qwen4 {
        Some(q) => stream_residual(w, &lp(""), q, precision)?,
        None => Residual::Normed {
            routed: cfg
                .sensenova_loop
                .filter(|plan| plan.mhc(i))
                .map(|_| RoutedBlock::load(w, &dp(&format!("layers.{i}")), i, cfg.hidden_size))
                .transpose()?,
            input_ln: norm_w(lp("input_layernorm.weight"))?,
            post_ln: norm_w(lp("post_attention_layernorm.weight"))?,
        },
    };
    Ok(DecoderLayer {
        precision,
        residual,
        mixer,
        ffn,
        eps,
    })
}

/// The FFN of the decoder or MTP predictor layer whose tensors live under `lp` (the layer prefix
/// with its trailing dot: `model.language_model.layers.3.`, `mtp.layers.0.`): a dense SwiGLU (27B)
/// or the sparse-MoE block (35B-A3B). The body and the MTP head share it, so a predictor layer
/// takes exactly the body's FFN choice and expert layout (sc-24438). `proj_q` is the loader's
/// projection reader (stored-quantized, load-time-quantized, Prism or dense).
///
/// MoE experts stay stacked for the gathered matmul. The fused layout (Qwen3.6) stores
/// `experts.gate_up_proj` `[E, 2·moe_inter, hidden]` (gate rows ‖ up rows, matching the reference
/// `linear(x, gate_up_proj[e]).chunk(2, -1)`) and `experts.down_proj` `[E, hidden, moe_inter]`.
/// A snapshot that stores each expert under its own key — the bf16 Qwen3.5 release
/// (`experts.{e}.{gate,up,down}_proj.weight`) or a quantized conversion (their `.scales` /
/// `.biases` parts) — is stacked from its per-expert projections instead. A Qwen4 tier stores the
/// fused banks quantized (`experts.gate_up_proj.{weight,scales,biases}`).
fn build_ffn(
    w: &Weights,
    lp: &str,
    cfg: &Qwen35Config,
    quant: Option<QuantSpec>,
    proj_q: &dyn Fn(String) -> Result<Projection>,
) -> Result<Ffn> {
    let lp = |s: &str| format!("{lp}{s}");
    let req = |key: String| -> Result<Array> { Ok(w.require(&key)?.as_dtype(compute())?) };
    let Some(moe) = &cfg.moe else {
        let gate_up = HorizGroup::from_parts([
            proj_q(lp("mlp.gate_proj.weight"))?,
            proj_q(lp("mlp.up_proj.weight"))?,
        ])?;
        return Ok(Ffn::Dense(Mlp {
            gate_up,
            down: proj_q(lp("mlp.down_proj.weight"))?,
        }));
    };
    let sparse = |moe: SparseMoe| match &cfg.qwen4 {
        Some(_) => Ffn::Moe(moe.for_qwen4()),
        None => Ffn::Moe(moe),
    };
    let h = cfg.hidden_size;
    let mi = moe.moe_intermediate_size;
    let expert0 = lp("mlp.experts.0.gate_proj");
    let per_expert = ["weight", "scales", "biases"]
        .iter()
        .any(|part| w.contains(&format!("{expert0}.{part}")));
    let gate_projection = |key: String| -> Result<Projection> {
        if let Some(p) = Projection::native(w, &key, false)? {
            return Ok(p);
        }
        Projection::load(req(key)?, None)
    };
    let stored_bank = cfg
        .quantization
        .filter(|_| w.contains(&lp("mlp.experts.gate_up_proj.scales")));
    let (gate, up, down) = if stored_bank.is_none() && (cfg.quantization.is_some() || per_expert) {
        let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
        for e in 0..moe.num_experts {
            gate.push(proj_q(lp(&format!("mlp.experts.{e}.gate_proj.weight")))?);
            up.push(proj_q(lp(&format!("mlp.experts.{e}.up_proj.weight")))?);
            down.push(proj_q(lp(&format!("mlp.experts.{e}.down_proj.weight")))?);
        }
        (
            SwitchLinear::stack(gate)?,
            SwitchLinear::stack(up)?,
            SwitchLinear::stack(down)?,
        )
    } else {
        let e = moe.num_experts;
        // The fused bank stays fused (sc-24446): one gathered matmul over gate‖up rows, its
        // output split per token. Splitting the weights here held a second, gathered copy of
        // the whole bank (~44 GB on Qwen3.6-35B-A3B).
        let bank = |key: String, shape: [i32; 3]| match stored_bank {
            Some(spec) => SwitchLinear::from_stored(w, &key, shape, spec, compute()),
            None => SwitchLinear::from_checkpoint(w, &key, shape, || req(key.clone()), quant),
        };
        let gate_up = bank(lp("mlp.experts.gate_up_proj"), [e, 2 * mi, h])?;
        let down = bank(lp("mlp.experts.down_proj"), [e, h, mi])?;
        return Ok(sparse(SparseMoe::with_gate_up(
            gate_projection(lp("mlp.gate.weight"))?,
            crate::primitives::moe::GateUp::Fused(gate_up),
            down,
            shared_expert(&proj_q, &lp)?,
            Some(gate_projection(lp("mlp.shared_expert_gate.weight"))?),
            routing(moe),
        )?));
    };
    Ok(sparse(SparseMoe::with_gate_up(
        gate_projection(lp("mlp.gate.weight"))?,
        crate::primitives::moe::GateUp::Split { gate, up },
        down,
        shared_expert(&proj_q, &lp)?,
        Some(gate_projection(lp("mlp.shared_expert_gate.weight"))?),
        routing(moe),
    )?))
}

pub(crate) fn stacked_expert_key(key: &str) -> bool {
    key.ends_with(".mlp.experts.gate_up_proj") || key.ends_with(".mlp.experts.down_proj")
}

/// The always-on shared expert of the MoE layer under `lp`.
fn shared_expert(
    proj_q: &dyn Fn(String) -> Result<Projection>,
    lp: &dyn Fn(&str) -> String,
) -> Result<SwiGlu> {
    Ok(SwiGlu {
        gate: proj_q(lp("mlp.shared_expert.gate_proj.weight"))?,
        up: proj_q(lp("mlp.shared_expert.up_proj.weight"))?,
        down: proj_q(lp("mlp.shared_expert.down_proj.weight"))?,
    })
}

/// Qwen3.6-MoE routing: top-k renormalized to sum to 1.
fn routing(moe: &MoeParams) -> MoeRouting {
    MoeRouting {
        experts_per_tok: moe.experts_per_tok,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
    }
}

/// Load one `[out, in]` projection that is either a stored MLX affine-quantized triple
/// (`weight`/`scales`/`biases` with `stored_quant` from `config.json`) or a dense matrix
/// (optionally quantized on load with `quant`). `saw_stored` records that a stored triple was used.
fn load_projection(
    w: &Weights,
    key: &str,
    stored_quant: Option<QuantSpec>,
    quant: Option<QuantSpec>,
    saw_stored: &Cell<bool>,
) -> Result<Projection> {
    if let Some(native) = Projection::native(w, key, false)? {
        return Ok(native);
    }
    let base = key.strip_suffix(".weight").unwrap_or(key);
    let scales_key = format!("{base}.scales");
    let biases_key = format!("{base}.biases");
    let present = [
        w.contains(key),
        w.contains(&scales_key),
        w.contains(&biases_key),
    ];
    let any_packed_part = present[1] || present[2];
    if any_packed_part || stored_quant.is_some() {
        let spec = stored_quant.ok_or_else(|| {
            Error::Config(format!(
                "snapshot stores quantized parts for `{base}` but config.json has no \
                 `quantization` block"
            ))
        })?;
        if !present.iter().all(|&part| part) {
            let names = ["weight", "scales", "biases"];
            let missing = names
                .iter()
                .zip(present)
                .filter_map(|(name, yes)| (!yes).then_some(*name))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::Config(format!(
                "stored quantized projection `{base}` is incomplete; missing {missing}"
            )));
        }
        let weight = w.require(key)?.clone();
        let scales = w.require(&scales_key)?.clone();
        let biases = w.require(&biases_key)?.clone();
        let ws = weight.shape();
        let ss = scales.shape();
        let bs = biases.shape();
        if ws.len() != 2 || ss.len() != 2 || bs != ss {
            return Err(Error::Config(format!(
                "stored quantized projection `{base}` has invalid part shapes: weight \
                 {ws:?}, scales {ss:?}, biases {bs:?}"
            )));
        }
        let input = ss[1].checked_mul(spec.group_size).ok_or_else(|| {
            Error::Config(format!(
                "stored quantized projection `{base}` input overflow"
            ))
        })?;
        let packed_cols = input
            .checked_mul(spec.bits)
            .map(|n| n / 32)
            .ok_or_else(|| {
                Error::Config(format!(
                    "stored quantized projection `{base}` pack overflow"
                ))
            })?;
        if ss[0] <= 0
            || ss[1] <= 0
            || ws[0] != ss[0]
            || ws[1] != packed_cols
            || input % spec.group_size != 0
        {
            return Err(Error::Config(format!(
                "stored quantized projection `{base}` shapes do not match Q{} group {}: \
                 weight {ws:?}, scales {ss:?}, biases {bs:?}",
                spec.bits, spec.group_size
            )));
        }
        saw_stored.set(true);
        Projection::from_quantized(weight, scales, biases, spec, compute())
    } else {
        Projection::load(w.require(key)?.as_dtype(compute())?, quant)
    }
}

/// The mixers around the two blocks of the Qwen4 layer whose tensors live under `layer`.
fn stream_residual(
    w: &Weights,
    layer: &str,
    qwen4: &Qwen4Moe,
    precision: PrecisionProfile,
) -> Result<Residual> {
    let mixer = |name: &str| {
        let streams = qwen4.residual_streams;
        qwen4::StreamMixer::load(w, &format!("{layer}{name}"), streams, true, precision)
            .map(Box::new)
    };
    Ok(Residual::Streams {
        attention: mixer("attn_hyper_connection")?,
        ffn: mixer("mlp_hyper_connection")?,
    })
}

/// Build Qwen3.8's one-layer multi-token predictor, or Qwen4's, from tensors named
/// `{prefix}fc.weight`, `{prefix}layers.0.…` etc. The geometry comes from the **target** config: the predictor runs
/// inside the target's residual stream, RoPE and vocabulary.
fn build_mtp_predictor(
    w: &Weights,
    cfg: &Qwen35Config,
    prefix: &str,
    proj: &dyn Fn(String) -> Result<Projection>,
    norm: &dyn Fn(String) -> Result<Array>,
    ffn: &dyn Fn(&str) -> Result<Ffn>,
) -> Result<MtpPredictor> {
    let eps = cfg.rms_norm_eps;
    let lp = |s: &str| format!("{prefix}layers.0.{s}");
    let precision =
        cfg.qwen4
            .as_ref()
            .map_or(PrecisionProfile::Native, |q| PrecisionProfile::Qwen4 {
                gate: q.output_gate,
            });
    let (residual, index, fusion) = match &cfg.qwen4 {
        Some(q) => {
            let index = lp("self_attn.indexer");
            let index = qwen4::SparseIndex::load(w, &index, q.sparse_attention, eps, precision)?;
            let head = qwen4::Head::load(w, q.residual_streams, precision, proj)?;
            (
                stream_residual(w, &lp(""), q, precision)?,
                Some(index),
                MtpFusion::Streams(Box::new(head)),
            )
        }
        None => (
            Residual::Normed {
                input_ln: norm(lp("input_layernorm.weight"))?,
                post_ln: norm(lp("post_attention_layernorm.weight"))?,
                routed: None,
            },
            None,
            MtpFusion::Joined {
                fc: proj(format!("{prefix}fc.weight"))?,
                pre_fc_norm_embedding: norm(format!("{prefix}pre_fc_norm_embedding.weight"))?,
                pre_fc_norm_hidden: norm(format!("{prefix}pre_fc_norm_hidden.weight"))?,
                norm: norm(format!("{prefix}norm.weight"))?,
            },
        ),
    };
    let layer = DecoderLayer {
        precision,
        residual,
        mixer: Mixer::Attn(Qwen35Attention {
            precision,
            qkv: HorizGroup::from_parts([
                proj(lp("self_attn.q_proj.weight"))?,
                proj(lp("self_attn.k_proj.weight"))?,
                proj(lp("self_attn.v_proj.weight"))?,
            ])?,
            o_proj: proj(lp("self_attn.o_proj.weight"))?,
            q_norm: norm(lp("self_attn.q_norm.weight"))?,
            k_norm: norm(lp("self_attn.k_norm.weight"))?,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f32).powf(-0.5),
            eps,
            index,
        }),
        ffn: ffn(&format!("{prefix}layers.0."))?,
        eps,
    };
    Ok(MtpPredictor {
        fusion,
        layers: vec![layer],
    })
}

impl Qwen35Config {
    /// This config projected onto the backend-neutral companion-head contract (sc-24444, E8): the
    /// one geometry check both backends refuse a mismatched head by.
    pub fn companion_mtp_geometry(&self) -> core_llm::CompanionMtpGeometry {
        core_llm::CompanionMtpGeometry {
            hidden_size: self.hidden_size,
            num_attention_heads: self.num_heads,
            num_key_value_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            intermediate_size: self.intermediate_size,
            vocab_size: self.vocab_size,
            rotary_dim: self.rotary_dim(),
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            mrope_section: self.mrope_section_resolved(),
            mtp_num_hidden_layers: self.mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings: self.mtp_use_dedicated_embeddings,
            moe: self.moe.is_some(),
        }
    }
}

/// The `[out, in]` a stored projection computes, whether dense or stored-quantized.
fn logical_matrix_shape(
    w: &Weights,
    key: &str,
    stored_quant: Option<QuantSpec>,
) -> Option<[i32; 2]> {
    let weight = w.get(key)?;
    let base = key.strip_suffix(".weight").unwrap_or(key);
    match (w.get(&format!("{base}.scales")), stored_quant) {
        (Some(scales), Some(spec)) if scales.ndim() == 2 && weight.ndim() == 2 => Some([
            weight.shape()[0],
            scales.shape()[1].checked_mul(spec.group_size)?,
        ]),
        _ if weight.ndim() == 2 => Some([weight.shape()[0], weight.shape()[1]]),
        _ => None,
    }
}

impl Qwen35Model {
    /// Attach a standalone Qwen3.8 MTP proposal head (a directory holding its `config.json` and
    /// `*.safetensors`, `model_type` [`core_llm::COMPANION_MTP_MODEL_TYPE`]) to a target that has none of its
    /// own — the Prism/Bonsai path, whose packed artifact ships no `mtp.*` tensors.
    ///
    /// The head owns only its predictor layer; it reads token embeddings and projects logits
    /// through the target's own embedding and `lm_head` **modules** (for Prism, the packed
    /// [`PrismEmbedding`] and packed `lm_head`), never a raw `.weight`. Its geometry is checked
    /// against the target's config and every projection's `[out, in]` against the target's
    /// widths before anything is built; a mismatch is an [`Error::Config`] naming each
    /// disagreement, and the target is left exactly as it was. Tensor names may be bare
    /// (`fc.weight`, the published layout) or `mtp.`-prefixed. Stored MLX affine quantization is
    /// read from the head's own `quantization` block; its RMSNorm vectors follow the zero-centred
    /// Qwen3.8 checkpoint convention (`1 + w`) of the official lineage the published heads are
    /// derived from. Every tensor in the head must be consumed.
    pub fn attach_companion_mtp(&mut self, dir: &std::path::Path) -> Result<()> {
        self.attach_companion_mtp_report(dir).map(|_| ())
    }

    pub(crate) fn attach_companion_mtp_report(
        &mut self,
        dir: &std::path::Path,
    ) -> Result<core_llm::LoadReport> {
        if self.mtp.is_some() {
            return Err(Error::Config(core_llm::COMPANION_MTP_ALREADY_NATIVE.into()));
        }
        if self.cfg.moe.is_some() {
            return Err(Error::Config(core_llm::COMPANION_MTP_MOE_REFUSAL.into()));
        }
        let value =
            core_llm::read_companion_mtp_config(dir).map_err(|e| Error::Config(e.to_string()))?;
        let head_cfg = Qwen35Config::from_json(&value)?;
        if head_cfg.sensenova_loop.is_some() != self.cfg.sensenova_loop.is_some() {
            return Err(Error::Config(
                "companion MTP head and target model families differ".into(),
            ));
        }
        let head_geometry = head_cfg.companion_mtp_geometry();
        head_geometry
            .check_against(&self.cfg.companion_mtp_geometry())
            .map_err(Error::Config)?;
        let source = core_llm::companion_head_weight_source(dir);
        let w = if source.is_file() {
            Weights::from_shards(vec![source])?
        } else {
            Weights::from_dir(&source)?
        };
        let prefix = core_llm::companion_mtp_prefix(|key| w.contains(key))
            .map_err(|e| Error::Config(e.to_string()))?;
        let stored = head_cfg.quantization;
        // The shared stored-tensor check (E8: Candle refuses exactly the same heads).
        let as_usize = |shape: &[i32]| -> Option<Vec<usize>> {
            shape.iter().map(|&d| usize::try_from(d).ok()).collect()
        };
        head_geometry
            .check_tensors(
                prefix,
                |key| {
                    let [rows, cols] = logical_matrix_shape(&w, key, stored)?;
                    Some([usize::try_from(rows).ok()?, usize::try_from(cols).ok()?])
                },
                |key| w.get(key).and_then(|a| as_usize(a.shape())),
            )
            .map_err(Error::Config)?;
        let saw_stored = Cell::new(false);
        let proj = |key: String| load_projection(&w, &key, stored, None, &saw_stored);
        let predictor = build_mtp_predictor(
            &w,
            &self.cfg,
            prefix,
            &proj,
            &|key| checkpoint_norm_weight(w.require(&key)?.as_dtype(compute())?, false),
            // A dense target (MoE targets are refused above) → the dense SwiGLU arm.
            &|lp| build_ffn(&w, lp, &self.cfg, None, &proj),
        )?;
        core_llm::check_companion_unused(w.unused_keys().into_iter().map(Into::into).collect())
            .map_err(Error::Config)?;
        w.verify_accessed_gpu_view()?;
        // Its `1 + w` norms and any cast exist before the first draft step needs them (sc-24446).
        crate::primitives::weights::eval_groups(&predictor.param_groups())?;
        self.mtp = Some(predictor);
        // The target now carries one predictor layer: what its config prices the head's state by
        // (the prefix-cache snapshot's head KV, sc-24437).
        self.cfg.mtp_num_hidden_layers = 1;
        Ok(w.native_load_report())
    }
}

impl KvCache for Qwen35Cache {
    fn offset(&self) -> i32 {
        Qwen35Cache::offset(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn batch_size(&self) -> i32 {
        self.layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Attn(a) => Some(a.batch_size()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .unwrap_or(0)
    }

    fn reset(&mut self) -> Result<()> {
        Qwen35Cache::reset(self)
    }

    // The hybrid cache is driven natively by `Qwen35Model` (which downcasts via `as_any_mut`); the
    // softmax-only trait mutators below are never invoked through the trait object on this path.
    fn update(&mut self, _layer: usize, _keys: &Array, _values: &Array) -> Result<(Array, Array)> {
        Err(Error::Msg(
            "Qwen35Cache: generic KvCache::update is not supported (hybrid cache is driven natively)"
                .into(),
        ))
    }

    fn retain_sequences(&mut self, _keep: &[i32]) -> Result<()> {
        Err(Error::Msg(
            "Qwen35Cache: retain_sequences not yet supported".into(),
        ))
    }

    fn truncate(&mut self, len: i32) -> Result<()> {
        Qwen35Cache::truncate(self, len)
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl crate::decode::Decode for Qwen35Model {
    fn make_cache(&self) -> Box<dyn KvCache> {
        Box::new(self.new_cache())
    }

    fn step(&self, input_ids: &Array, cache: &mut dyn KvCache, offset: i32) -> Result<Array> {
        let cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| Error::Msg("Qwen35Model::step: cache is not a Qwen35Cache".into()))?;
        self.decode_logits(input_ids, cache, offset)
    }
}

impl crate::models::VlmDecode for Qwen35Model {
    fn embed_input_ids(&self, input_ids: &Array) -> Result<Array> {
        Qwen35Model::embed_input_ids(self, input_ids)
    }

    fn splice_vision_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        vision_features: &Array,
        placeholder_tokens: &[i32],
    ) -> Result<Array> {
        Qwen35Model::splice_vision_features(
            self,
            embeds,
            input_ids,
            vision_features,
            placeholder_tokens,
        )
    }

    fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        Qwen35Model::mrope_positions_mm(
            self,
            input_ids,
            image_grid_thw,
            image_token_id,
            video_grid_thw,
            video_token_id,
            spatial_merge_size,
        )
    }

    fn prefill_with_deepstack(
        &self,
        input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array> {
        // The hybrid decoder drives its own concrete cache; recover it (the same downcast
        // `Qwen35Model::step` performs) before the deepstack prefill.
        let cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| {
                Error::Msg("Qwen35Model::prefill_with_deepstack: cache is not a Qwen35Cache".into())
            })?;
        cache.check_plan(&self.cfg)?;
        cache.push_tokens(input_ids)?;
        self.decode_logits_from_embeds_with_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
        )
    }
}

/// Token ids on the CPU, waiting for any that are still being sampled.
fn host_ids(input_ids: &Array) -> Result<Vec<i32>> {
    let _part = step_profile::part("wait for the table's tokens");
    let ids = crate::primitives::nn::contiguous(&input_ids.as_dtype(Dtype::Int32)?)?;
    MlxExecPolicy::new().materialize(&ids)?;
    Ok(ids.as_slice::<i32>().to_vec())
}

/// Expand a single vision placeholder token into `count` copies — the Qwen3-VL image/video
/// placeholder token expansion (`Qwen3VLProcessor`).
///
/// The chat template renders each visual as `<|vision_start|> <placeholder> <|vision_end|>` with a
/// **single** `placeholder_token` (image `151655` or video `151656`). The processor then replaces
/// that one placeholder with `grid_t · grid_h · grid_w / merge²` copies (`counts[k]` here — the
/// merged-patch count the vision tower emits for visual `k`), leaving the `vision_start` /
/// `vision_end` frame and all surrounding text untouched. The resulting ids line up one-to-one with
/// the spliced patch-feature rows ([`Qwen35Model::splice_image_features`]) and the M-RoPE layout
/// ([`Qwen35Model::mrope_positions_mm`]).
///
/// `counts` must have one entry per placeholder occurrence of `placeholder_token`, in sequence
/// order. Returns the expanded id stream.
pub fn expand_vision_placeholders(
    ids: &[i32],
    placeholder_token: i32,
    counts: &[usize],
) -> Result<Vec<i32>> {
    let n_placeholders = ids.iter().filter(|&&x| x == placeholder_token).count();
    if n_placeholders != counts.len() {
        return Err(Error::Msg(format!(
            "qwen3_5 token-expansion: {n_placeholders} placeholders for token {placeholder_token} \
             but {} counts supplied",
            counts.len()
        )));
    }
    let total: usize = counts.iter().sum();
    let mut out = Vec::with_capacity(ids.len() - n_placeholders + total);
    let mut ci = 0usize;
    for &id in ids {
        if id == placeholder_token {
            out.extend(std::iter::repeat_n(placeholder_token, counts[ci]));
            ci += 1;
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// The merged-patch token count for a vision grid `[t, h, w]` (patch units): `t · h · w / merge²`
/// — the number of placeholder tokens the processor emits and the number of feature rows the vision
/// tower produces for that visual.
pub fn vision_merged_token_count(grid_thw: [i32; 3], spatial_merge_size: i32) -> usize {
    let merge = spatial_merge_size.max(1);
    let [t, h, w] = grid_thw;
    (t.max(0) * (h.max(0) / merge) * (w.max(0) / merge)) as usize
}

// Tensor-independent traversal lets CPU contract tests exercise cancellation short-circuiting
// without initializing a backend device. Production supplies real layer/cache pairs and Arrays.
#[cfg(test)]
fn walk_hidden_blocks<T, L>(
    mut hidden: T,
    layers: impl IntoIterator<Item = L>,
    mut forward: impl FnMut(T, L) -> Result<T>,
    mut hook: impl FnMut(usize, &T) -> Result<()>,
) -> Result<T> {
    hook(0, &hidden)?;
    for (index, layer) in layers.into_iter().enumerate() {
        hidden = forward(hidden, layer)?;
        hook(index + 1, &hidden)?;
    }
    Ok(hidden)
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod hidden_block_hook_cpu_tests {
    use super::*;
    #[test]
    fn noop_preserves_values_and_hooks_observe_completed_boundaries() {
        let mut boundaries = Vec::new();
        let output = walk_hidden_blocks(
            1u32,
            [2, 3, 4],
            |v, n| Ok(v + n),
            |index, v| {
                boundaries.push((index, *v));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(output, 10);
        assert_eq!(boundaries, [(0, 1), (1, 3), (2, 6), (3, 10)]);
        assert_eq!(
            walk_hidden_blocks(1u32, [2, 3, 4], |v, n| Ok(v + n), |_, _| Ok(())).unwrap(),
            output
        );
    }
    #[test]
    fn typed_cancel_prevents_later_blocks_and_initial_cancel_runs_none() {
        let mut forwards = 0;
        let result = walk_hidden_blocks(
            0,
            [1, 2, 3],
            |v, n| {
                forwards += 1;
                Ok(v + n)
            },
            |index, _| {
                if index == 1 {
                    Err(Error::Canceled)
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(forwards, 1);
        let result = walk_hidden_blocks(
            0,
            [1, 2, 3],
            |v, n| {
                forwards += 1;
                Ok(v + n)
            },
            |_, _| Err(Error::Canceled),
        );
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(forwards, 1);
    }
}
