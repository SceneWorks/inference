//! Qwen3.6 (`model_type` `qwen3_5`, the Qwen3-Next architecture) — the hybrid decoder (story sc-7632,
//! the candle mirror of mlx-llm sc-7628/7629).
//!
//! Unlike the generic [`CausalLm`](super::llama::CausalLm) (all softmax attention over a growing KV
//! cache), this decoder interleaves two mixer types on a fixed schedule (`full_attention_interval`,
//! default 4 → **3 Gated DeltaNet linear-attention layers : 1 gated full-attention layer**):
//!
//! - `GatedDeltaNet` — linear attention carrying a fixed-size recurrent state (the verified
//!   primitives in [`crate::primitives::gated_delta`]): a 4-way in-projection → short conv → q/k
//!   L2-norm → gated delta recurrence → gated RMS-norm → out-proj.
//! - `Qwen35Attention` — grouped-query attention with **partial RoPE** (`partial_rotary_factor`,
//!   reusing the [`Rope::partial`] path), per-head q/k RMSNorm, and an **output gate** (the queries
//!   projection is doubled into `[queries ‖ gate]`, and the attended output is multiplied by
//!   `sigmoid(gate)` before the output projection).
//!
//! Each decoder layer is `input_layernorm → mixer → residual → post_attention_layernorm → MLP →
//! residual`. The MLP is a dense SwiGLU (the 27B) or a sparse Mixture-of-Experts bank (the shared
//! [`SparseMoe`] block, the 35B-A3B). The KV cache (full-attn layers) and the recurrent
//! [`DeltaNetCache`] (linear layers) live side by side in a per-layer [`Qwen35Cache`]. RMSNorm weights follow the Qwen3-Next
//! `(1 + weight)` convention; the recurrence accumulates in f32 (matching the reference GPU kernel)
//! while the rest of the decoder runs in the device compute dtype (bf16 on GPU, f32 on CPU).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;
use candle_quant_kernels::nvfp4_shape_refusal;
use serde_json::Value;

use crate::decode::cancel::check_canceled;
use crate::decode::step::{
    LogitsScope, StepModel, StepOutput, StepRequest, StepTokens, TreeOutput, TreeVerify,
};
use crate::decode::step_profile::part;
use crate::device::compute_dtype;
use crate::error::{Error, Result};
use crate::models::deepstack;
use crate::primitives::attention::{
    repeat_kv, sdpa, sdpa_gqa, sdpa_gqa_causal, AttnFormulation, AttnMask,
};
use crate::primitives::decode_cache::{tensor_bytes, CacheMemory, DecodeCache};
use crate::primitives::device_positions::{DevicePositions, DeviceRope, MAX_DEVICE_STEP_TOKENS};
use crate::primitives::fused;
use crate::primitives::gated_delta::{
    causal_depthwise_conv_traced, compute_g, gated_delta_recurrence_with_sink,
    gated_delta_step_batched, rms_norm_gated, tree_conv_windows, tree_depthwise_conv_for_plan,
    tree_verify_serves_layer, DeltaNetCache, DeltaTreeWorkspace, RingSpec, TreePlan,
};
mod lora;
mod mhc;
use crate::primitives::lora::LinearAdapters;
pub(crate) mod qwen4;
mod tp;
pub mod training;
use crate::primitives::kv_cache::{storage_address, KvCacheKind, StaticKvCache};
use crate::primitives::moe::{MoeRouting, MoeWorkspace, SparseMoe, SwiGlu};
use crate::primitives::nn::{embed, rms_norm, rms_norm_residual, sigmoid_round_once, swiglu};
use crate::primitives::paged_kv_cache::ThroughputGather;
use crate::primitives::projection::{Projection, ProjectionFormat, QuantSpec, WeightCensus};
use crate::primitives::quant::is_ggml_block_tensor;
use crate::primitives::rope::{rms_norm_rope, Rope};
use crate::primitives::{BlockPool, KvCache, PagedKvCache, PrismRegistry, Weights};
use core_llm::adapter::{QwenLoraProjection, ValidatedLlmAdapter};
use core_llm::qwen4::{OutputGate, Qwen4Moe};
use core_llm::sensenova_loop::SenseNovaLoop;

/// Whether a dense [`Qwen35Model`] / [`Qwen35Mtp`] load stores the checkpoint tensor `key` in a
/// requested projection format rather than dense: in every decoder (and MTP) layer the Gated
/// DeltaNet in/out projections (`in_proj_qkv`, `in_proj_z`, `out_proj`), the attention q/k/v/o,
/// the dense MLP, the MoE experts (stacked, or per expert) and the shared expert; and the MTP `fc`
/// (two matrices in a Qwen4 head). The per-head `in_proj_a` / `in_proj_b`, the conv, `A_log` / `dt_bias`, the norms, the MoE router and
/// shared-expert gate, and the embeddings stay dense. The LM head is quantized under every
/// format — a tied head from a copy of the embedding — and is not a keyed rule here.
///
/// The rule load admission prices the quantized copy by (sc-24140); every loader site that
/// quantizes a keyed tensor debug-asserts it.
pub(crate) fn quantizes_tensor(key: &str) -> bool {
    const LAYER_PROJECTIONS: [&str; 15] = [
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
    ];
    const MTP_FUSION: [&str; 3] = [
        "mtp.fc.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
    ];
    MTP_FUSION.contains(&key)
        || super::split_layer_key(key).is_some_and(|(_, _, suffix)| {
            LAYER_PROJECTIONS.contains(&suffix) || is_per_expert_projection(suffix)
        })
}

/// A layer-relative key of one routed expert's projection in the per-expert layout (the bf16
/// Qwen3.5 release): `mlp.experts.{e}.{gate,up,down}_proj.weight`.
fn is_per_expert_projection(suffix: &str) -> bool {
    suffix
        .strip_prefix("mlp.experts.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(e, part)| {
            e.parse::<usize>().is_ok()
                && matches!(
                    part,
                    "gate_proj.weight" | "up_proj.weight" | "down_proj.weight"
                )
        })
}

/// Whether a [`Qwen35Model`] / [`Qwen35Mtp`] load of a snapshot with this config stores the
/// checkpoint tensor `key` in a requested projection format: a [`quantizes_tensor`] key of a
/// decoder layer the loader builds (under the snapshot's decoder root `prefix`, `layer <
/// num_layers`) or of the configured MTP head. The one rule both load admission prices the
/// quantized copy by and the snapshot preparer stores GGML blocks for (sc-19375).
pub(crate) fn loads_quantized(cfg: &Qwen35Config, prefix: &str, key: &str) -> bool {
    if cfg.sensenova_loop.is_some() && key == "lm_head.weight" {
        return true;
    }
    let mtp_layers = cfg.mtp_num_hidden_layers;
    let loaded = match super::split_layer_key(key) {
        Some((root, layer, _)) => {
            (root == prefix && layer < cfg.num_layers) || (root == "mtp" && layer < mtp_layers)
        }
        None => mtp_layers > 0,
    };
    loaded && quantizes_tensor(key)
}

/// The dense tensor `key` in the compute `dtype`, refusing a stored GGML block tensor (sc-19375)
/// in a slot the loader reads dense — its bytes are block codes, not weights.
fn dense_weight(w: &Weights, key: &str, dtype: DType) -> Result<Tensor> {
    if let Some(dense) = w.encoded_dense(key, dtype, None)? {
        return Ok(dense);
    }
    let t = w.require(key)?;
    if is_ggml_block_tensor(t) {
        return Err(Error::Config(format!(
            "stored GGML block tensor `{key}` cannot be interpreted as a dense weight; only a \
             quantized projection may be stored as GGML blocks"
        )));
    }
    if core_llm::modelopt::quantized_stem(key, |k| w.contains(k)).is_some() {
        return Err(Error::Config(format!(
            "ModelOpt NVFP4 tensor `{key}` holds packed codes and cannot be read as a dense weight"
        )));
    }
    Ok(t.to_dtype(dtype)?)
}

/// The format a weight without its own quantization stores in: `format`, except in a ModelOpt
/// checkpoint (`modelopt`), whose scale-less weights the publisher left unquantized and so load
/// dense — re-quantizing them would add a lossy step the published checkpoint never took.
fn scale_less_format(
    modelopt: bool,
    format: Option<&ProjectionFormat>,
) -> Option<&ProjectionFormat> {
    if modelopt {
        None
    } else {
        format
    }
}

/// The keyed projection `key` on `device`: a prepared tier's stored GGML blocks exactly as stored
/// (sc-19375), else the dense weight stored in `format`. In a ModelOpt checkpoint (`modelopt`) a
/// weight without `.weight_scale` is one the publisher left unquantized, so it loads dense.
fn keyed_projection(
    w: &Weights,
    key: &str,
    dtype: DType,
    format: Option<&ProjectionFormat>,
    modelopt: bool,
    device: &Device,
) -> Result<Projection> {
    if let Some(p) = w.checkpoint_projection(key, dtype, device, None)? {
        return Ok(p);
    }
    if let Some(p) = crate::modelopt::modelopt_projection(w, key, format, device)? {
        return Ok(p);
    }
    let format = scale_less_format(modelopt, format);
    let t = w.require(key)?;
    if is_ggml_block_tensor(t) {
        let stem = key.strip_suffix(".weight").unwrap_or(key);
        return Projection::load_stored_blocks(stem, t, None, format, device);
    }
    Projection::load_as(t.to_dtype(dtype)?, None, format)
}

/// The debug half of [`quantizes_tensor`]'s contract: a keyed tensor the loader stores in a
/// requested `format` must be one admission priced.
fn debug_assert_priced(key: &str, format: Option<&ProjectionFormat>) {
    debug_assert!(
        format.is_none() || quantizes_tensor(key),
        "`{key}` is quantized on load but `quantizes_tensor` does not price it"
    );
}

#[cfg(test)]
thread_local! {
    static FORCE_UNFUSED_PROJECTIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn unfused_projections_forced() -> bool {
    #[cfg(test)]
    {
        FORCE_UNFUSED_PROJECTIONS.with(std::cell::Cell::get)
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

#[derive(Clone, Copy)]
struct HorizPart<'a> {
    key: &'a str,
    width: usize,
    quantized_slot: bool,
}

#[derive(Clone, Copy)]
struct HorizLoadCtx<'a> {
    w: &'a Weights,
    cfg: &'a Qwen35Config,
    dtype: DType,
    base_format: Option<&'a ProjectionFormat>,
    modelopt: bool,
    prism: Option<&'a PrismRegistry>,
    device: &'a Device,
    consumed: Option<&'a std::cell::RefCell<Vec<String>>>,
}

enum WeightsAccess<'a> {
    Shared(&'a Weights),
    Consuming(&'a mut Weights),
}

impl WeightsAccess<'_> {
    fn as_ref(&self) -> &Weights {
        match self {
            Self::Shared(w) => w,
            Self::Consuming(w) => w,
        }
    }
}

enum HorizGroup<const N: usize> {
    Separate([Projection; N]),
    Fused {
        proj: Projection,
        widths: [usize; N],
    },
}

fn same_projection_format(a: Option<&ProjectionFormat>, b: Option<&ProjectionFormat>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ProjectionFormat::Ggml(x)), Some(ProjectionFormat::Ggml(y))) => x == y,
        (Some(ProjectionFormat::Nvfp4(_)), Some(ProjectionFormat::Nvfp4(_))) => true,
        _ => false,
    }
}

fn clear_projection_adapter(p: &mut Projection) -> Result<()> {
    if let Projection::Adapted(adapt) = p {
        let base = adapt.dense_base().ok_or_else(|| {
            Error::Unsupported("cannot clear LoRA adapter from non-dense projection".into())
        })?;
        *p = Projection::Dense(base.clone());
    }
    Ok(())
}

impl<const N: usize> HorizGroup<N> {
    fn from_separate(parts: [Projection; N]) -> Self {
        Self::Separate(parts)
    }

    fn try_fuse_keys(ctx: HorizLoadCtx<'_>, parts: [HorizPart<'_>; N]) -> Result<Option<Self>> {
        let HorizLoadCtx {
            w,
            cfg,
            dtype,
            base_format,
            modelopt,
            device,
            ..
        } = ctx;
        if unfused_projections_forced() || modelopt {
            return Ok(None);
        }
        let mut raw_tensors = Vec::with_capacity(N);
        for part in &parts {
            let stem = part.key.strip_suffix(".weight").unwrap_or(part.key);
            if w.has_native_projection(part.key)
                || w.contains(&format!("{stem}.scales"))
                || core_llm::modelopt::quantized_stem(part.key, |k| w.contains(k)).is_some()
            {
                return Ok(None);
            }
            let Some(t) = w.plain(part.key)? else {
                return Ok(None);
            };
            raw_tensors.push(t);
        }
        let widths: [usize; N] = std::array::from_fn(|i| parts[i].width);
        let stored_infos: Vec<Option<(candle_core::quantized::GgmlDType, usize, usize)>> =
            raw_tensors
                .iter()
                .map(|t| {
                    if t.rank() == 3 {
                        crate::primitives::quant::ggml_block_storage(
                            t.dtype() == DType::U8,
                            t.dims(),
                        )
                    } else {
                        None
                    }
                })
                .collect();

        if stored_infos.iter().all(Option::is_some) {
            let mut infos = stored_infos.into_iter().map(Option::unwrap);
            let (dtype0, rows0, cols0) = infos.next().expect("N >= 1");
            if rows0 != parts[0].width {
                return Ok(None);
            }
            for ((dt, r, c), part) in infos.zip(&parts[1..]) {
                if dt != dtype0 || c != cols0 || r != part.width {
                    return Ok(None);
                }
            }
            let fmt0 = cfg.tensor_format(parts[0].key, base_format);
            let format_compat = |fmt: &Option<ProjectionFormat>| -> Option<(u32, bool)> {
                match fmt {
                    None => Some((0, false)),
                    Some(ProjectionFormat::Ggml(q)) => Some((q.bits(), q.dequantizes_forward())),
                    Some(ProjectionFormat::Nvfp4(_)) => None,
                }
            };
            let Some(key0) = format_compat(&fmt0) else {
                return Ok(None);
            };
            for part in &parts[1..] {
                let fmt_i = cfg.tensor_format(part.key, base_format);
                if format_compat(&fmt_i) != Some(key0) {
                    return Ok(None);
                }
            }
            let fused_blocks = Tensor::cat(&raw_tensors, 0)?;
            let stem = parts[0].key.strip_suffix(".weight").unwrap_or(parts[0].key);
            let proj =
                Projection::load_stored_blocks(stem, &fused_blocks, None, fmt0.as_ref(), device)?;
            if let Some(consumed) = ctx.consumed {
                consumed
                    .borrow_mut()
                    .extend(parts.iter().map(|p| p.key.to_string()));
            }
            return Ok(Some(Self::Fused { proj, widths }));
        }

        if raw_tensors.iter().any(|t| is_ggml_block_tensor(t)) {
            return Ok(None);
        }
        let mut cols0 = None;
        for (t, part) in raw_tensors.iter().zip(&parts) {
            let Ok((rows, cols)) = t.dims2() else {
                return Ok(None);
            };
            if rows != part.width {
                return Ok(None);
            }
            match cols0 {
                None => cols0 = Some(cols),
                Some(c0) if c0 != cols => return Ok(None),
                Some(_) => {}
            }
        }
        let cols0 = cols0.expect("N >= 1");
        let eff_fmt = |part: &HorizPart<'_>| -> Option<ProjectionFormat> {
            if part.quantized_slot {
                scale_less_format(modelopt, cfg.tensor_format(part.key, base_format).as_ref())
                    .cloned()
            } else {
                None
            }
        };
        let fmt0 = eff_fmt(&parts[0]);
        for part in &parts[1..] {
            let fmt_i = eff_fmt(part);
            if !same_projection_format(fmt0.as_ref(), fmt_i.as_ref()) {
                return Ok(None);
            }
        }
        if matches!(fmt0, Some(ProjectionFormat::Nvfp4(_))) {
            let total_rows: usize = widths.iter().sum();
            if parts
                .iter()
                .any(|p| nvfp4_shape_refusal(p.width, cols0).is_err())
                || nvfp4_shape_refusal(total_rows, cols0).is_err()
            {
                return Ok(None);
            }
        }
        let cast: Vec<Tensor> = raw_tensors
            .iter()
            .map(|t| t.to_dtype(dtype))
            .collect::<candle_core::Result<_>>()?;
        let refs: Vec<&Tensor> = cast.iter().collect();
        let fused_dense = Tensor::cat(&refs, 0)?;
        drop(cast);
        let proj = Projection::load_as(fused_dense, None, fmt0.as_ref())?;
        if let Some(consumed) = ctx.consumed {
            consumed
                .borrow_mut()
                .extend(parts.iter().map(|p| p.key.to_string()));
        }
        Ok(Some(Self::Fused { proj, widths }))
    }

    fn keyed(ctx: HorizLoadCtx<'_>, parts: [HorizPart<'_>; N]) -> Result<Self> {
        let HorizLoadCtx {
            w,
            cfg,
            dtype,
            base_format,
            modelopt,
            prism,
            device,
            ..
        } = ctx;
        for part in &parts {
            if part.quantized_slot {
                debug_assert_priced(part.key, base_format);
            }
        }
        if prism.is_none() {
            if let Some(fused) = Self::try_fuse_keys(ctx, parts)? {
                return Ok(fused);
            }
        }
        let mut separate = Vec::with_capacity(N);
        for part in &parts {
            let proj = if let Some(weight) = prism.and_then(|registry| registry.get(part.key)) {
                Projection::load_prism(weight.clone())
            } else if part.quantized_slot {
                let fmt = cfg.tensor_format(part.key, base_format);
                keyed_projection(w, part.key, dtype, fmt.as_ref(), modelopt, device)?
            } else {
                match w
                    .plain(part.key)?
                    .filter(|t| prism.is_none() && is_ggml_block_tensor(t))
                {
                    Some(t) => {
                        let stem = part.key.strip_suffix(".weight").unwrap_or(part.key);
                        let fmt = cfg.tensor_format(part.key, base_format);
                        Projection::load_stored_blocks(stem, t, None, fmt.as_ref(), device)?
                    }
                    None => w.linear(part.key, dtype, None)?,
                }
            };
            separate.push(proj);
        }
        Ok(Self::Separate(
            separate.try_into().unwrap_or_else(|_| unreachable!()),
        ))
    }

    fn record(&self, census: &mut WeightCensus) {
        match self {
            Self::Fused { proj, .. } => census.projections.record(proj),
            Self::Separate(parts) => {
                for p in parts {
                    census.projections.record(p);
                }
            }
        }
    }

    fn ensure_dense_base_dtype(&self, name: &str, allow_f32: bool) -> Result<()> {
        let check = |p: &Projection| -> Result<()> {
            match p {
                Projection::Dense(linear) => {
                    let dt = linear.weight().dtype();
                    if dt != DType::BF16 && !(allow_f32 && dt == DType::F32) {
                        return Err(Error::Unsupported(format!(
                            "native LoRA training requires dense BF16 base weights; `{name}` has dtype {dt:?}"
                        )));
                    }
                    Ok(())
                }
                other => Err(Error::Unsupported(format!(
                    "native LoRA training requires dense base weights; `{name}` is {:?}",
                    other.kind()
                ))),
            }
        };
        match self {
            Self::Fused { proj, .. } => check(proj),
            Self::Separate(parts) => {
                for p in parts {
                    check(p)?;
                }
                Ok(())
            }
        }
    }

    fn collect_base_tensors(&self, values: &mut Vec<Tensor>) -> Result<()> {
        let mut push_proj = |p: &Projection| -> Result<()> {
            match p {
                Projection::Dense(linear) => {
                    values.push(linear.weight().clone());
                    values.extend(linear.bias().cloned());
                    Ok(())
                }
                other => Err(Error::Unsupported(format!(
                    "frozen base audit requires dense projection, got {:?}",
                    other.kind()
                ))),
            }
        };
        match self {
            Self::Fused { proj, .. } => push_proj(proj),
            Self::Separate(parts) => {
                for p in parts {
                    push_proj(p)?;
                }
                Ok(())
            }
        }
    }

    #[cfg(feature = "test-support")]
    fn push_frozen_tensors(&self, values: &mut Vec<Tensor>) -> Result<()> {
        fn push_proj(p: &Projection, values: &mut Vec<Tensor>) -> Result<()> {
            match p {
                Projection::Dense(linear) => {
                    values.push(linear.weight().clone());
                    values.extend(linear.bias().cloned());
                    Ok(())
                }
                _ => Err(Error::Msg(
                    "frozen dense encoder audit cannot inspect a packed projection".into(),
                )),
            }
        }
        match self {
            Self::Fused { proj, widths } => match proj {
                Projection::Dense(linear) => {
                    let w = linear.weight();
                    let b = linear.bias();
                    let mut off = 0usize;
                    for &width in widths.iter() {
                        values.push(w.narrow(0, off, width)?);
                        if let Some(bias) = b {
                            values.push(bias.narrow(0, off, width)?);
                        }
                        off += width;
                    }
                    Ok(())
                }
                _ => Err(Error::Msg(
                    "frozen dense encoder audit cannot inspect a packed projection".into(),
                )),
            },
            Self::Separate(parts) => {
                for p in parts {
                    push_proj(p, values)?;
                }
                Ok(())
            }
        }
    }

    fn part_dims(&self, idx: usize) -> Option<(usize, usize)> {
        match self {
            Self::Separate(parts) => parts.get(idx).map(Projection::dims),
            Self::Fused { proj, widths } => {
                let &width = widths.get(idx)?;
                let (_, in_features) = proj.dims();
                Some((width, in_features))
            }
        }
    }

    fn part_is_dense(&self, idx: usize) -> Option<(&'static str, bool)> {
        match self {
            Self::Separate(parts) => parts
                .get(idx)
                .map(|p| (p.kind().label(), matches!(p, Projection::Dense(_)))),
            Self::Fused { proj, .. } => {
                Some((proj.kind().label(), matches!(proj, Projection::Dense(_))))
            }
        }
    }

    fn part_is_adapted(&self, idx: usize) -> bool {
        match self {
            Self::Separate(parts) => parts
                .get(idx)
                .is_some_and(|p| matches!(p, Projection::Adapted(_))),
            Self::Fused { .. } => false,
        }
    }

    fn part_ref(&self, idx: usize) -> Option<&Projection> {
        match self {
            Self::Separate(parts) => parts.get(idx),
            Self::Fused { .. } => None,
        }
    }

    fn ensure_separate(&mut self) -> Result<&mut [Projection; N]> {
        if let Self::Fused { proj, widths } = self {
            let Projection::Dense(linear) = proj else {
                return Err(Error::Unsupported(format!(
                    "cannot slice fused {} projection",
                    proj.kind().label()
                )));
            };
            let (total_rows, _) = linear.weight_dims()?;
            let expected: usize = widths.iter().sum();
            if total_rows != expected {
                return Err(Error::Config(format!(
                    "fused projection rows {total_rows} != sum of slice widths {expected}"
                )));
            }
            let w = linear.weight();
            let b = linear.bias();
            let mut off = 0usize;
            let mut separate = Vec::with_capacity(N);
            for &width in widths.iter() {
                let w_slice = w.narrow(0, off, width)?;
                let b_slice = b.map(|bias| bias.narrow(0, off, width)).transpose()?;
                separate.push(Projection::Dense(candle_nn::Linear::new(w_slice, b_slice)));
                off += width;
            }
            *self = Self::Separate(separate.try_into().unwrap_or_else(|_| unreachable!()));
        }
        match self {
            Self::Separate(parts) => Ok(parts),
            Self::Fused { .. } => unreachable!(),
        }
    }

    fn clear_adapters_and_refuse(&mut self) -> Result<()> {
        let Self::Separate(parts) = self else {
            return Ok(());
        };
        for p in parts.iter_mut() {
            clear_projection_adapter(p)?;
        }
        if unfused_projections_forced() {
            return Ok(());
        }
        let Some(ref0) = parts.first().and_then(|p| match p {
            Projection::Dense(l) => Some(l),
            _ => None,
        }) else {
            return Ok(());
        };
        let (rows0, cols0) = ref0.weight_dims()?;
        let dt0 = ref0.weight().dtype();
        let dev0 = ref0.weight().device().clone();
        let has_bias0 = ref0.bias().is_some();
        let mut weights = Vec::with_capacity(N);
        let mut biases = Vec::with_capacity(N);
        let mut widths = [rows0; N];
        for (i, p) in parts.iter().enumerate() {
            let Projection::Dense(l) = p else {
                return Ok(());
            };
            let (r, c) = l.weight_dims()?;
            if c != cols0
                || l.weight().dtype() != dt0
                || !l.weight().device().same_device(&dev0)
                || l.bias().is_some() != has_bias0
            {
                return Ok(());
            }
            widths[i] = r;
            weights.push(l.weight());
            if let Some(bias) = l.bias() {
                biases.push(bias);
            }
        }
        let fused_w = Tensor::cat(&weights, 0)?;
        let fused_b = if has_bias0 {
            Some(Tensor::cat(&biases, 0)?)
        } else {
            None
        };
        *self = Self::Fused {
            proj: Projection::Dense(candle_nn::Linear::new(fused_w, fused_b)),
            widths,
        };
        Ok(())
    }

    fn forward_split(&self, x: &Tensor) -> Result<[Tensor; N]> {
        match self {
            Self::Separate(parts) => {
                let mut outs = Vec::with_capacity(N);
                for p in parts {
                    outs.push(p.forward(x)?);
                }
                Ok(outs.try_into().unwrap_or_else(|_| unreachable!()))
            }
            Self::Fused { proj, widths } => {
                let y = proj.forward(x)?;
                let axis = y.rank() - 1;
                let mut off = 0usize;
                let mut outs = Vec::with_capacity(N);
                for &width in widths.iter() {
                    outs.push(y.narrow(axis, off, width)?.contiguous()?);
                    off += width;
                }
                Ok(outs.try_into().unwrap_or_else(|_| unreachable!()))
            }
        }
    }
}

enum DeltaInProj {
    FusedAll(HorizGroup<4>),
    Paired {
        qkvz: HorizGroup<2>,
        ab: HorizGroup<2>,
    },
}

impl DeltaInProj {
    fn keyed(ctx: HorizLoadCtx<'_>, parts: [HorizPart<'_>; 4]) -> Result<Self> {
        for part in &parts {
            if part.quantized_slot {
                debug_assert_priced(part.key, ctx.base_format);
            }
        }
        if ctx.prism.is_none() {
            if let Some(fused) = HorizGroup::<4>::try_fuse_keys(ctx, parts)? {
                return Ok(Self::FusedAll(fused));
            }
        }
        let qkvz = HorizGroup::<2>::keyed(ctx, [parts[0], parts[1]])?;
        let ab = HorizGroup::<2>::keyed(ctx, [parts[2], parts[3]])?;
        Ok(Self::Paired { qkvz, ab })
    }

    fn record(&self, census: &mut WeightCensus) {
        match self {
            Self::FusedAll(g) => g.record(census),
            Self::Paired { qkvz, ab } => {
                qkvz.record(census);
                ab.record(census);
            }
        }
    }

    fn ensure_dense_base_dtype(&self, name: &str, allow_f32: bool) -> Result<()> {
        match self {
            Self::FusedAll(g) => g.ensure_dense_base_dtype(name, allow_f32),
            Self::Paired { qkvz, ab } => {
                qkvz.ensure_dense_base_dtype(name, allow_f32)?;
                ab.ensure_dense_base_dtype(name, allow_f32)
            }
        }
    }

    fn collect_base_tensors(&self, values: &mut Vec<Tensor>) -> Result<()> {
        match self {
            Self::FusedAll(g) => g.collect_base_tensors(values),
            Self::Paired { qkvz, ab } => {
                qkvz.collect_base_tensors(values)?;
                ab.collect_base_tensors(values)
            }
        }
    }

    #[cfg(feature = "test-support")]
    fn push_frozen_tensors(&self, values: &mut Vec<Tensor>) -> Result<()> {
        match self {
            Self::FusedAll(g) => g.push_frozen_tensors(values),
            Self::Paired { qkvz, ab } => {
                qkvz.push_frozen_tensors(values)?;
                ab.push_frozen_tensors(values)
            }
        }
    }

    fn part_dims(&self, idx: usize) -> Option<(usize, usize)> {
        match self {
            Self::FusedAll(g) => g.part_dims(idx),
            Self::Paired { qkvz, ab } => match idx {
                0 | 1 => qkvz.part_dims(idx),
                2 | 3 => ab.part_dims(idx - 2),
                _ => None,
            },
        }
    }

    fn part_is_dense(&self, idx: usize) -> Option<(&'static str, bool)> {
        match self {
            Self::FusedAll(g) => g.part_is_dense(idx),
            Self::Paired { qkvz, ab } => match idx {
                0 | 1 => qkvz.part_is_dense(idx),
                2 | 3 => ab.part_is_dense(idx - 2),
                _ => None,
            },
        }
    }

    fn part_is_adapted(&self, idx: usize) -> bool {
        match self {
            Self::FusedAll(g) => g.part_is_adapted(idx),
            Self::Paired { qkvz, ab } => match idx {
                0 | 1 => qkvz.part_is_adapted(idx),
                2 | 3 => ab.part_is_adapted(idx - 2),
                _ => false,
            },
        }
    }

    fn part_ref(&self, idx: usize) -> Option<&Projection> {
        match self {
            Self::FusedAll(g) => g.part_ref(idx),
            Self::Paired { qkvz, ab } => match idx {
                0 | 1 => qkvz.part_ref(idx),
                2 | 3 => ab.part_ref(idx - 2),
                _ => None,
            },
        }
    }

    fn ensure_separate_mut(&mut self, idx: usize) -> Result<&mut Projection> {
        match self {
            Self::FusedAll(g) => Ok(&mut g.ensure_separate()?[idx]),
            Self::Paired { qkvz, ab } => match idx {
                0 | 1 => Ok(&mut qkvz.ensure_separate()?[idx]),
                2 | 3 => Ok(&mut ab.ensure_separate()?[idx - 2]),
                _ => Err(Error::Config(format!("invalid DeltaInProj index {idx}"))),
            },
        }
    }

    fn clear_adapters_and_refuse(&mut self) -> Result<()> {
        match self {
            Self::FusedAll(g) => g.clear_adapters_and_refuse(),
            Self::Paired { qkvz, ab } => {
                qkvz.clear_adapters_and_refuse()?;
                ab.clear_adapters_and_refuse()
            }
        }
    }

    fn forward_split(&self, x: &Tensor) -> Result<[Tensor; 4]> {
        match self {
            Self::FusedAll(g) => g.forward_split(x),
            Self::Paired { qkvz, ab } => {
                let [qkv, z] = qkvz.forward_split(x)?;
                let [a, b] = ab.forward_split(x)?;
                Ok([qkv, z, a, b])
            }
        }
    }
}

fn checkpoint_norm_weight(weight: Tensor, prism: bool) -> Result<Tensor> {
    if prism {
        Ok(weight)
    } else {
        Ok(weight.affine(1.0, 1.0)?)
    }
}

#[derive(Clone)]
enum QwenEmbedding {
    Dense(Tensor),
    /// A fully quantized tier's stored Q8_0 table (SW-7201).
    Q8(std::sync::Arc<crate::primitives::quant::Q8RowEmbedding>),
    Prism(std::sync::Arc<crate::primitives::PrismPackedWeight>),
}

impl QwenEmbedding {
    /// The rows of `ids` on the device of `ids`. Where the table is in system memory
    /// ([`Qwen35Config::embedding_device`]) and `ids` is not, this waits for the device: a caller that
    /// knows the ids on the host takes [`rows`](Self::rows).
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        if !self.device(ids.device()).same_device(ids.device()) {
            crate::primitives::host_sync::note_host_sync();
        }
        self.rows(ids, ids.device())
    }

    /// The rows of `ids`, which are on the host or where the table is, on `device`.
    fn rows(&self, ids: &Tensor, device: &Device) -> Result<Tensor> {
        let rows = || -> Result<Tensor> {
            let ids = ids.to_device(self.device(device))?;
            let rows = match self {
                Self::Dense(weight) => embed(weight, &ids)?,
                Self::Q8(table) => table.forward(&ids)?,
                Self::Prism(weight) => weight.embedding(&ids)?,
            };
            Ok(rows.to_device(device)?)
        };
        __model_proof_output!(rows())
    }

    /// The device of the table of a decoder on `device`.
    fn device<'a>(&'a self, device: &'a Device) -> &'a Device {
        match self {
            Self::Dense(weight) => weight.device(),
            Self::Q8(table) => table.device(),
            Self::Prism(_) => device,
        }
    }
}

/// Interleaved M-RoPE output of [`Qwen35Model::mrope_positions`]: the temporal / height / width
/// position rows (each length `S`) plus the `mrope_delta` (`max_position + 1 − len`) for continuing
/// positions after the prompt.
pub type MropePositions = (Vec<i32>, Vec<i32>, Vec<i32>, i32);

/// Mixture-of-Experts FFN parameters (`qwen3_5_moe`, the 35B-A3B): the routed-expert count / top-k
/// and the per-expert + shared-expert FFN widths that drive the MoE block.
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
    /// What a Qwen4 (`qwen4_moe`) decoder adds to the hybrid.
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
    /// Number of checkpoint-native multi-token-prediction layers. Zero means the checkpoint has no
    /// auxiliary MTP predictor and ordinary autoregressive decoding remains fully valid.
    pub mtp_num_hidden_layers: usize,
    /// Whether the MTP predictor owns an embedding table rather than sharing the target embedding.
    /// Qwen3.8-27B publishes `false` and carries no `mtp.embed_tokens.weight` tensor.
    pub mtp_use_dedicated_embeddings: bool,
    /// Stored GGML block tensors whose format differs from the tier's own (a mixed tier, SW-7201:
    /// a Q4_K body with a Q8_0 `lm_head` / `embed_tokens`), keyed by checkpoint tensor stem
    /// (`crate::prepare::persisted_ggml_overrides`).
    pub stored_overrides: std::collections::BTreeMap<String, QuantSpec>,
}

/// Why a SenseNova-Loop decoder cannot verify a candidate tree: its routed layers and its
/// depthwise conv's activation-dtype rounding have no tree forward (PR #1485 review).
pub const SENSENOVA_TREE_UNSUPPORTED: &str = "SenseNova-Loop: tree verification is not supported";

/// Why a Qwen4 decoder cannot verify a candidate tree: its attention index, its lookup's
/// convolution and its n-gram history all follow one line of tokens.
pub const QWEN4_TREE_UNSUPPORTED: &str = "Qwen4: tree verification is not supported";

impl Qwen35Config {
    /// Why a decoder of this config cannot verify a candidate tree, or `None` when it can
    /// (feature SW-F328): every qwen3_5 hybrid but SenseNova-Loop
    /// ([`SENSENOVA_TREE_UNSUPPORTED`]) and Qwen4 ([`QWEN4_TREE_UNSUPPORTED`]).
    pub fn tree_unsupported(&self) -> Option<&'static str> {
        match (&self.sensenova_loop, &self.qwen4) {
            (Some(_), _) => Some(SENSENOVA_TREE_UNSUPPORTED),
            (_, Some(_)) => Some(QWEN4_TREE_UNSUPPORTED),
            _ => None,
        }
    }

    /// Whether the decoder follows its reference in computing norms, gates and recurrence inputs
    /// in f32 under a narrower compute dtype, and the activation of the Gated DeltaNet output gate
    /// when it does.
    fn f32_output_gate(&self) -> Option<OutputGate> {
        match (&self.sensenova_loop, &self.qwen4) {
            (Some(_), _) => Some(OutputGate::Silu),
            (_, Some(qwen4)) => Some(qwen4.output_gate),
            _ => None,
        }
    }

    /// Whether the gates that the decoder's reference applies in the compute dtype are computed in
    /// f32 and rounded once ([`sigmoid_round_once`]), and not by Candle's kernels of the dtype,
    /// which round after every step. PyTorch does the former for every model; the others here keep
    /// the output they have.
    fn round_once(&self) -> bool {
        self.qwen4.is_some()
    }

    /// Parse from a `config.json` value, descending into `text_config` for the VLM wrapper.
    pub fn from_json(v: &Value) -> Result<Self> {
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

        let hidden_size = req("hidden_size")?;
        let num_heads = req("num_attention_heads")?;
        if num_heads <= 0 || hidden_size <= 0 {
            return Err(Error::Config(
                "qwen3_5 hidden_size and num_attention_heads must be positive".into(),
            ));
        }
        // The MoE variant (`qwen3_5_moe`) has no dense `intermediate_size` — every layer is MoE — so
        // fall back to the per-expert width (unused on the MoE path, but keeps the field valid).
        let intermediate_size = int("intermediate_size")
            .or_else(|| int("moe_intermediate_size"))
            .unwrap_or(0);
        Ok(Self {
            sensenova_loop,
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
            full_attention_interval: int("full_attention_interval").unwrap_or(4).max(1) as usize,
            linear_num_value_heads: req("linear_num_value_heads")?,
            linear_num_key_heads: req("linear_num_key_heads")?,
            linear_key_head_dim: req("linear_key_head_dim")?,
            linear_value_head_dim: req("linear_value_head_dim")?,
            linear_conv_kernel_dim: int("linear_conv_kernel_dim").unwrap_or(4),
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
            mtp_num_hidden_layers: match &qwen4 {
                Some(qwen4) => qwen4.mtp.map_or(0, |mtp| mtp.layers),
                None => int("mtp_num_hidden_layers").unwrap_or(0).max(0) as usize,
            },
            mtp_use_dedicated_embeddings: match &qwen4 {
                Some(qwen4) => qwen4.mtp.is_some_and(|mtp| mtp.dedicated_embeddings),
                None => c
                    .get("mtp_use_dedicated_embeddings")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false),
            },
            stored_overrides: crate::prepare::persisted_ggml_overrides(v)?,
            qwen4,
        })
    }

    /// The format the stored tensor `key` is read in under the load's `format`: its per-tensor
    /// entry when the load reads GGML blocks (a mixed tier), else `format` itself.
    fn tensor_format(
        &self,
        key: &str,
        format: Option<&ProjectionFormat>,
    ) -> Option<ProjectionFormat> {
        let stem = key.strip_suffix(".weight").unwrap_or(key);
        match (format, self.stored_overrides.get(stem)) {
            (Some(ProjectionFormat::Ggml(_)), Some(spec)) => Some(ProjectionFormat::Ggml(*spec)),
            (Some(ProjectionFormat::Ggml(_)), None) if self.is_qwen4_vocabulary_matrix(key) => {
                Some(crate::prepare::REMAINING_MATRIX_SPEC.into())
            }
            (format, _) => format.cloned(),
        }
    }

    /// Whether `key` is a matrix every quantized Qwen4 tier holds at
    /// [`REMAINING_MATRIX_SPEC`](crate::prepare::REMAINING_MATRIX_SPEC): the token embedding or the
    /// LM head, prepared or quantized at load. (Published Qwen4 models do not tie the two.)
    pub(crate) fn is_qwen4_vocabulary_matrix(&self, key: &str) -> bool {
        self.qwen4.is_some()
            && !self.tie_word_embeddings
            && (key == "lm_head.weight"
                || key
                    .strip_suffix("embed_tokens.weight")
                    .is_some_and(|root| matches!(root, "model.language_model." | "model.")))
    }

    /// Whether a CUDA load leaves the token embedding in system RAM. A Qwen4 decoder has the token
    /// ids on the host before every forward anyway and uploads their lookup rows from there, so
    /// the embedding's rows go along and the table's bytes are free for the context. A tied table
    /// is also the LM head and stays on the device.
    pub(crate) fn embedding_on_host(&self) -> bool {
        self.qwen4.is_some() && !self.tie_word_embeddings
    }

    /// The device the token embedding of a decoder on `device` is held on.
    fn embedding_device(&self, device: &Device) -> Device {
        if self.embedding_on_host() {
            Device::Cpu
        } else {
            device.clone()
        }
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

    /// Whether layer `i` (0-indexed) is a linear (Gated DeltaNet) layer; otherwise full attention.
    pub fn is_linear(&self, i: usize) -> bool {
        !(i + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Number of head dimensions partial RoPE rotates (even).
    pub fn rotary_dim(&self) -> i32 {
        let rd = (self.head_dim as f32 * self.partial_rotary_factor).round() as i32;
        rd & !1
    }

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

/// L2-normalize over the last axis: `x · rsqrt(Σ x² + eps)` (the FLA `use_qk_l2norm_in_kernel`
/// convention — `eps` is added to the **sum**, not the mean). Computed in `x`'s dtype, matching the
/// reference kernel which normalizes the projected q/k before the recurrence.
fn l2norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let last = x.rank() - 1;
    let ss = x.sqr()?.sum_keepdim(last)?; // Σ x²  → [.., 1]
    let inv = (ss + eps)?.powf(-0.5)?;
    Ok(x.broadcast_mul(&inv)?)
}

/// [`rms_norm_gated`] for a reference that applies the gate `z` in F32: one launch on CUDA,
/// bit-identical to [`f32_gated_norm_reference`].
fn f32_gated_norm(
    y: &Tensor,
    weight: &Tensor,
    z: &Tensor,
    gate: OutputGate,
    eps: f64,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(out) = fused::attempt(&[y, weight, z], || {
        let silu = matches!(gate, OutputGate::Silu);
        candle_quant_kernels::fused_decode::gated_norm(y, z, weight, silu, eps)
    }) {
        return out;
    }
    #[cfg(not(feature = "cuda"))]
    fused::note_not_attempted();
    f32_gated_norm_reference(y, weight, z, gate, eps)
}

fn f32_gated_norm_reference(
    y: &Tensor,
    weight: &Tensor,
    z: &Tensor,
    gate: OutputGate,
    eps: f64,
) -> Result<Tensor> {
    let dtype = z.dtype();
    let y = y.to_dtype(dtype)?.to_dtype(DType::F32)?;
    let normed = crate::primitives::nn::rms_norm_unscaled(&y, eps)?.to_dtype(dtype)?;
    let weighted = normed.broadcast_mul(weight)?.to_dtype(DType::F32)?;
    let z = z.to_dtype(DType::F32)?;
    let gate = match gate {
        OutputGate::Silu => crate::primitives::nn::silu(&z)?,
        OutputGate::Sigmoid => sigmoid(&z)?,
    };
    Ok(weighted.broadcast_mul(&gate)?.to_dtype(dtype)?)
}

/// The Gated DeltaNet linear-attention layer (`Qwen3_5GatedDeltaNet`).
///
/// The Qwen3.6 checkpoint splits the input projection **four ways** — `in_proj_qkv` (fused q‖k‖v, the
/// only part the short conv mixes), `in_proj_z` (the output gate), and the per-value-head `in_proj_a`
/// / `in_proj_b` (decay / delta-strength). After the conv, q/k/v are a **contiguous** split of the
/// `[key_dim, key_dim, value_dim]` channels (no head interleaving).
struct GatedDeltaNet {
    adapters: LinearAdapters<5>,
    /// Set for a decoder whose reference keeps Q/K normalization, decay and output gate math in
    /// F32 (SenseNova-Loop, Qwen4): the output gate's activation.
    f32_gate: Option<OutputGate>,
    /// [`Qwen35Config::round_once`], for the delta strength.
    round_once: bool,
    in_proj: DeltaInProj, // [qkv, z, a, b] horizontally fused when compatible
    conv_weight: Tensor,  // [conv_dim, K]
    a_log: Tensor,        // [Hv]
    dt_bias: Tensor,      // [Hv]
    norm_weight: Tensor,  // [Dv] (RMSNormGated; loaded directly, ones-centered)
    out_proj: Projection,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_kernel: usize,
    eps: f64,
}

impl GatedDeltaNet {
    fn record(&self, census: &mut WeightCensus) {
        self.adapters.record(census);
        self.in_proj.record(census);
        census.projections.record(&self.out_proj);
        for t in [
            &self.conv_weight,
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
        ] {
            census.record_tensor(t);
        }
    }

    #[cfg(test)]
    fn forward(&self, x: &Tensor, cache: &mut DeltaNetCache) -> Result<Tensor> {
        self.forward_at(x, cache, None)
    }

    /// [`forward`](Self::forward) with the checkpoint ring read and written through the device
    /// indices of `positions` when they are staged (sc-24441, see [`DeltaNetCache::advance_at`]).
    fn forward_at(
        &self,
        x: &Tensor,
        cache: &mut DeltaNetCache,
        positions: Option<&DevicePositions>,
    ) -> Result<Tensor> {
        self.forward_mode(x, cache, positions, None)
    }

    /// The layer over a verify **tree** (feature SW-F328): each row convolves and recurs along
    /// its own branch ([`tree_depthwise_conv`], [`DeltaNetCache::advance_tree`]); the cache keeps
    /// the per-row states aside until the engine keeps one branch.
    fn forward_tree(
        &self,
        x: &Tensor,
        cache: &mut DeltaNetCache,
        plan: &TreePlan,
    ) -> Result<Tensor> {
        self.forward_mode(x, cache, None, Some(plan))
    }

    fn forward_mode(
        &self,
        x: &Tensor,
        cache: &mut DeltaNetCache,
        positions: Option<&DevicePositions>,
        tree: Option<&TreePlan>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let timed = part("DeltaNet projections in", x.device());
        let (mixed, dt, z, a_in, b_in) = self.project_conv_inputs(x)?;
        drop(timed);

        // Short conv over the q‖k‖v channels (only these are convolved), seeded by the cache tail,
        // then a *contiguous* split into q [key_dim] ‖ k [key_dim] ‖ v [value_dim] and reshape to heads.
        // A tree row convolves its own branch instead of the rows packed before it.
        let timed = part("DeltaNet convolution", x.device());
        let conv_state = match cache.live_conv_state(positions)? {
            Some(cs) => cs,
            None => Tensor::zeros((b, self.conv_kernel - 1, self.conv_dim), dt, x.device())?,
        };
        let (conv_out, conv) = match tree {
            None => {
                let causal = if self.f32_gate.is_some() {
                    crate::primitives::gated_delta::sensenova_depthwise_conv
                } else {
                    causal_depthwise_conv_traced
                };
                let (out, trace) = causal(&mixed, &self.conv_weight, &conv_state)?;
                (out, Ok(trace))
            }
            // The tree conv does not reproduce the reference wrapper's activation-dtype rounding.
            Some(_) if self.f32_gate.is_some() => {
                return Err(Error::Unsupported(SENSENOVA_TREE_UNSUPPORTED.into()))
            }
            Some(plan) => {
                let windows = tree_conv_windows(plan, self.conv_kernel);
                let (out, cat) = tree_depthwise_conv_for_plan(
                    &mixed,
                    &self.conv_weight,
                    &conv_state,
                    plan,
                    &windows,
                )?;
                (out, Err((cat, windows)))
            }
        };
        drop(timed);
        let timed = part("DeltaNet preparation", x.device());
        let (q, k, v, g, beta) =
            self.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s, dt)?;
        drop(timed);

        // The gated delta recurrence, accumulated in f32 (matching the reference kernel), run by
        // the cache so every token's post-step state (conv tail + SSM state) lands in its
        // checkpoint ring (sc-24131) — except in a prompt prefill, whose positions are never
        // rolled back to: it runs final-state-only and rings just its last state (sc-24446).
        // GQA (q/k from Hk key heads → Hv value heads) is handled inside the recurrence
        // primitive. A tree forward recurs along each row's branch and keeps the per-row states
        // aside (SW-F328).
        let timed = part("DeltaNet recurrence", x.device());
        let y = match conv {
            Err((cat, windows)) => {
                let plan = tree.expect("a tree conv implies a plan");
                cache.advance_tree(plan, cat, windows, &q, &k, &v, &g, &beta)?
            }
            Ok(trace) if crate::primitives::in_prefill() => {
                cache.advance_prefill(&trace, &q, &k, &v, &g, &beta)?
            }
            Ok(trace) => cache.advance_at(&trace, &q, &k, &v, &g, &beta, positions)?,
        };
        drop(timed);

        let _timed = part("DeltaNet output", x.device());
        self.finish_output(&y, &z, b, s, dt)
    }

    /// Capture-safe bucketed tree verify forward reading pre-staged `parents` (`[P]` `U32`) and
    /// writing compact rank-1 replay data in place into `dws` (`0 B` global intermediate SSM state
    /// allocation, single conv dispatch + single recurrence dispatch).
    #[allow(clippy::too_many_arguments)]
    fn forward_tree_bucket(
        &self,
        x: &Tensor,
        cache: &mut DeltaNetCache,
        positions: &DevicePositions,
        parents: &Tensor,
        dws: &DeltaTreeWorkspace,
        padded_rows: usize,
    ) -> Result<Tensor> {
        if self.f32_gate.is_some() {
            return Err(Error::Unsupported(SENSENOVA_TREE_UNSUPPORTED.into()));
        }
        let (b, s, _) = x.dims3()?;
        if b != 1 || s != padded_rows {
            return Err(Error::Msg(format!(
                "GatedDeltaNet::forward_tree_bucket: expected [1, {padded_rows}, _], got {:?}",
                x.dims()
            )));
        }
        let (mixed, dt, z, a_in, b_in) = self.project_conv_inputs(x)?;
        let conv_state = cache.live_conv_state(Some(positions))?.ok_or_else(|| {
            Error::Msg(format!(
                "GatedDeltaNet::forward_tree_bucket: no conv state at offset {}",
                cache.offset()
            ))
        })?;
        let (cat_slot, conv_out_slot) = dws.conv_views(padded_rows)?;
        candle_quant_kernels::gdn_tree_conv_silu_into(
            &conv_state,
            &mixed,
            &self.conv_weight,
            parents,
            &cat_slot,
            &conv_out_slot,
        )?;
        let (q, k, v, g, beta) =
            self.prepare_recurrence_inputs(&conv_out_slot, &a_in, &b_in, b, s, dt)?;
        let y = cache.advance_tree_staged(parents, positions, dws, &q, &k, &v, &g, &beta)?;
        self.finish_output(&y, &z, b, s, dt)
    }

    fn forward_per_seq(&self, x: &Tensor, caches: &mut [&mut DeltaNetCache]) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        if caches.len() != b {
            return Err(Error::Msg(format!(
                "GatedDeltaNet::forward_per_seq: {} caches for batch {b}",
                caches.len()
            )));
        }
        let (mixed, dt, z, a_in, b_in) = self.project_conv_inputs(x)?;

        let mut zero_conv: Option<Tensor> = None;
        let mut zero_ssm: Option<Tensor> = None;
        let mut conv_parts = Vec::with_capacity(caches.len());
        let mut ssm_parts = Vec::with_capacity(caches.len());
        let mut any_ssm = false;
        for c in caches.iter() {
            let cs = match c.conv_state() {
                Some(cs) => cs.clone(),
                None => match &zero_conv {
                    Some(z0) => z0.clone(),
                    None => {
                        let z0 = Tensor::zeros(
                            (1, self.conv_kernel - 1, self.conv_dim),
                            dt,
                            x.device(),
                        )?;
                        zero_conv = Some(z0.clone());
                        z0
                    }
                },
            };
            conv_parts.push(cs);
            let ss = match c.ssm_state() {
                Some(ss) => {
                    any_ssm = true;
                    ss.clone()
                }
                None => match &zero_ssm {
                    Some(z0) => z0.clone(),
                    None => {
                        let z0 = Tensor::zeros(
                            (1, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                            DType::F32,
                            x.device(),
                        )?;
                        zero_ssm = Some(z0.clone());
                        z0
                    }
                },
            };
            ssm_parts.push(ss);
        }
        let conv_state = if conv_parts.len() == 1 {
            conv_parts.pop().expect("len 1")
        } else {
            let refs: Vec<&Tensor> = conv_parts.iter().collect();
            Tensor::cat(&refs, 0)?
        };
        let ssm_state = if !any_ssm {
            None
        } else if ssm_parts.len() == 1 {
            Some(ssm_parts.pop().expect("len 1").contiguous()?)
        } else {
            let refs: Vec<&Tensor> = ssm_parts.iter().collect();
            Some(Tensor::cat(&refs, 0)?.contiguous()?)
        };

        let causal = if self.f32_gate.is_some() {
            crate::primitives::gated_delta::sensenova_depthwise_conv
        } else {
            causal_depthwise_conv_traced
        };
        let (conv_out, trace) = causal(&mixed, &self.conv_weight, &conv_state)?;
        let (q, k, v, g, beta) =
            self.prepare_recurrence_inputs(&conv_out, &a_in, &b_in, b, s, dt)?;
        let any_ring = caches.iter().any(|c| c.has_ring());
        let step = i32::try_from(s).map_err(|_| {
            Error::Msg("GatedDeltaNet::forward_per_seq: step length overflow".into())
        })?;
        let y = if any_ring {
            let mut ring_info: Vec<Option<(usize, i32, bool)>> = Vec::with_capacity(b);
            let mut min_first_write = s;
            for c in caches.iter_mut() {
                let info = c.prepare_batched_ring(s)?;
                if let Some((fw, _, _)) = info {
                    min_first_write = min_first_write.min(fw);
                }
                ring_info.push(info);
            }
            let run = {
                let mut sink = |ti: usize, state_b: &Tensor| -> Result<()> {
                    let conv_b = trace.tail_after(ti)?;
                    for (bi, (c, info)) in caches.iter_mut().zip(&ring_info).enumerate() {
                        if let Some((first_write, offset, _)) = *info {
                            if ti >= first_write {
                                let conv_i = if b == 1 {
                                    conv_b.clone()
                                } else {
                                    conv_b.narrow(0, bi, 1)?.force_contiguous()?
                                };
                                let ssm_i = if b == 1 {
                                    state_b.clone()
                                } else {
                                    state_b.narrow(0, bi, 1)?.force_contiguous()?
                                };
                                c.write_batched_ring_token(
                                    offset + ti as i32 + 1,
                                    &conv_i,
                                    &ssm_i,
                                )?;
                            }
                        }
                    }
                    Ok(())
                };
                gated_delta_recurrence_with_sink(
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    ssm_state.as_ref(),
                    min_first_write,
                    &mut sink,
                )
            };
            let (y, next_ssm) = match run {
                Ok(out) => out,
                Err(err) => {
                    for (c, info) in caches.iter_mut().zip(&ring_info) {
                        if let Some((_, _, clobbers)) = *info {
                            c.abort_batched_ring(clobbers);
                        }
                    }
                    return Err(err);
                }
            };
            let next_conv = trace.tail_after(s - 1)?;
            for (bi, (c, info)) in caches.iter_mut().zip(&ring_info).enumerate() {
                if info.is_some() {
                    c.finish_batched_ring(s)?;
                } else {
                    let tail_i = if b == 1 {
                        next_conv.force_contiguous()?
                    } else {
                        next_conv.narrow(0, bi, 1)?.force_contiguous()?
                    };
                    let ssm_i = if b == 1 {
                        next_ssm.force_contiguous()?
                    } else {
                        next_ssm.narrow(0, bi, 1)?.force_contiguous()?
                    };
                    c.update(tail_i, ssm_i, step)?;
                }
            }
            y
        } else {
            let (y, next_ssm) =
                gated_delta_step_batched(&q, &k, &v, &g, &beta, ssm_state.as_ref())?;
            let next_conv = trace.tail_after(s - 1)?;
            for (bi, c) in caches.iter_mut().enumerate() {
                let tail_i = if b == 1 {
                    next_conv.force_contiguous()?
                } else {
                    next_conv.narrow(0, bi, 1)?.force_contiguous()?
                };
                let ssm_i = if b == 1 {
                    next_ssm.force_contiguous()?
                } else {
                    next_ssm.narrow(0, bi, 1)?.force_contiguous()?
                };
                c.update(tail_i, ssm_i, step)?;
            }
            y
        };
        self.finish_output(&y, &z, b, s, dt)
    }

    fn project_conv_inputs(&self, x: &Tensor) -> Result<(Tensor, DType, Tensor, Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let [mixed, z_flat, a_in, b_in] =
            self.adapters.add_parts(x, self.in_proj.forward_split(x)?)?;
        let dt = mixed.dtype();
        let z = z_flat.reshape((b, s, self.num_v_heads, self.head_v_dim))?; // output gate
        Ok((mixed, dt, z, a_in, b_in))
    }

    fn prepare_recurrence_inputs(
        &self,
        conv_out: &Tensor,
        a_in: &Tensor,
        b_in: &Tensor,
        b: usize,
        s: usize,
        dt: DType,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        // Fused preparation (bit-identical to the chains below) when it serves this layer.
        let q_scale = (self.head_k_dim as f64).powf(-0.5);
        match self.fused_prep(conv_out, a_in, b_in, q_scale)? {
            Some(prepared) => Ok(prepared),
            None => {
                let qc = conv_out
                    .narrow(2, 0, self.key_dim)?
                    .contiguous()?
                    .reshape((b, s, self.num_k_heads, self.head_k_dim))?;
                let kc = conv_out
                    .narrow(2, self.key_dim, self.key_dim)?
                    .contiguous()?
                    .reshape((b, s, self.num_k_heads, self.head_k_dim))?;
                let vc = conv_out
                    .narrow(2, 2 * self.key_dim, self.value_dim)?
                    .contiguous()?
                    .reshape((b, s, self.num_v_heads, self.head_v_dim))?;

                // L2-normalize q/k (eps 1e-6), then scale q by 1/√head_k_dim —
                // `use_qk_l2norm_in_kernel`.
                let inv = (self.head_k_dim as f64).powf(-0.5);
                let prep_dtype = if self.f32_gate.is_some() {
                    DType::F32
                } else {
                    dt
                };
                let qn = l2norm(&qc.to_dtype(prep_dtype)?, 1e-6)?.affine(inv, 0.0)?;
                let kn = l2norm(&kc.to_dtype(prep_dtype)?, 1e-6)?;
                let beta = gate_sigmoid(b_in, self.round_once)?;
                let g = compute_g(&a_in.to_dtype(prep_dtype)?, &self.a_log, &self.dt_bias)?;
                let f = DType::F32;
                Ok((
                    qn.to_dtype(f)?,
                    kn.to_dtype(f)?,
                    vc.to_dtype(f)?,
                    g.to_dtype(f)?,
                    beta.to_dtype(f)?,
                ))
            }
        }
    }

    fn finish_output(
        &self,
        y: &Tensor,
        z: &Tensor,
        b: usize,
        s: usize,
        dt: DType,
    ) -> Result<Tensor> {
        // Gated RMS-norm with z (back in the layer dtype), then the output projection.
        let out = if let Some(gate) = self.f32_gate {
            f32_gated_norm(y, &self.norm_weight, z, gate, self.eps)?
        } else {
            rms_norm_gated(&y.to_dtype(dt)?, &self.norm_weight, z, self.eps)?
        };
        let x = out.reshape((b, s, self.value_dim))?;
        self.adapters.add(4, &x, self.out_proj.forward(&x)?)
    }
}

impl GatedDeltaNet {
    /// The recurrence inputs `(q, k, v, g, beta)` (all `F32`) from the fused preparation kernels,
    /// when they serve this layer (bf16 on CUDA, a key head they fit): bit-identical to the
    /// `l2norm` / `affine` / `sigmoid` / `compute_g` / `to_dtype` chains in
    /// [`forward_at`](Self::forward_at). `None` keeps those chains.
    #[allow(clippy::type_complexity)]
    fn fused_prep(
        &self,
        conv_out: &Tensor,
        a_in: &Tensor,
        b_in: &Tensor,
        q_scale: f64,
    ) -> Result<Option<(Tensor, Tensor, Tensor, Tensor, Tensor)>> {
        use crate::primitives::gated_delta::{note_gdn, plan_fused_prep, GdnRefusal};
        let plan = plan_fused_prep(conv_out).and_then(|()| {
            if !candle_quant_kernels::gdn_qkv_serves_key_dim(self.head_k_dim) {
                Err(GdnRefusal::KeyDim)
            } else if ![a_in, b_in, &self.a_log, &self.dt_bias]
                .iter()
                .all(|t| t.dtype() == DType::BF16)
            {
                Err(GdnRefusal::Dtype)
            } else {
                Ok(())
            }
        });
        note_gdn(plan);
        if plan.is_err() {
            return Ok(None);
        }
        let wide = self.f32_gate.is_some();
        let (q, k, v) = candle_quant_kernels::gdn_qkv(
            conv_out,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
            1e-6,
            q_scale,
            wide,
        )?;
        let (g, beta) = candle_quant_kernels::gdn_gates(
            a_in,
            b_in,
            &self.a_log,
            &self.dt_bias,
            wide,
            self.round_once,
        )?;
        Ok(Some((q, k, v, g, beta)))
    }
}

/// The sigmoid of `x`, as [`Qwen35Config::round_once`] says.
fn gate_sigmoid(x: &Tensor, round_once: bool) -> Result<Tensor> {
    if round_once {
        sigmoid_round_once(x)
    } else {
        Ok(sigmoid(x)?)
    }
}

/// The gated full-attention layer (`Qwen3NextAttention`).
struct Qwen35Attention {
    adapters: LinearAdapters<4>,
    qkv: HorizGroup<3>, // [q_proj, k_proj, v_proj] (q_proj = queries ‖ gate)
    o_proj: Projection,
    q_norm: Tensor,
    k_norm: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    groups: usize,
    scale: f32,
    eps: f64,
    /// [`Qwen35Config::round_once`], for the output gate.
    round_once: bool,
}

/// The KV slot a full-attention layer writes this step into: the growing reference slot, or the
/// preallocated static cache (story sc-24132). Both attend through [`sdpa_gqa_causal`] by default,
/// so the growing slot — the parity oracle — and the static one share one attention arithmetic and
/// are token-identical by construction; [`AttnFormulation::Expanded`] keeps the pre-S4
/// `repeat_kv` + [`sdpa`] arithmetic selectable on the growing slot as a labelled comparison row.
enum KvSlot<'a> {
    /// The growing reference slot; with a step start, a short cached step attends with the
    /// length-aware decode attention (sc-24441).
    Growing(&'a mut AttnKv, Option<&'a Tensor>),
    /// A static slot written at its host offset; the start as for `Growing`.
    Static(&'a mut StaticKvCache, Option<&'a Tensor>),
    /// The static cache on the device-positions step (sc-24441): written at the staged device
    /// start, attended by the length-aware decode attention over the whole buffers.
    Indexed(&'a mut StaticKvCache, &'a DevicePositions),
    /// A tree verify forward (feature SW-F328): the rows appended to the growing slot, attended
    /// through the ancestor-only additive mask over `[cache ‖ rows]`.
    GrowingTree(&'a mut AttnKv, &'a Tensor),
    /// A tree verify forward on the static slot, written at its host offset.
    StaticTree(&'a mut StaticKvCache, &'a Tensor),
    /// A capture-safe bucketed tree verify forward on the static slot (`SW-F391`): writes rows at
    /// device index `start` (`[1]` `U32`) and attends across full static buffers using the
    /// staged additive mask `[1, 1, P, kv_cap]`.
    IndexedTree(&'a mut StaticKvCache, &'a Tensor, &'a Tensor),
    /// A Qwen4 step whose queries read a part of what is before them: written the same way, and
    /// attended over copies of the tokens they read.
    IndexedReads(&'a mut StaticKvCache, &'a Tensor, &'a qwen4::Reads),
    /// A pooled continuous-batching full-attention slot (`attn_idx` in `0..full_attention_layers`).
    Paged(&'a mut PagedKvCache, usize),
}

impl Qwen35Attention {
    fn project_qkv_gate(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let (nh, nkv, hd) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let _timed = part("attention projections, QK norm, RoPE", x.device());

        // q_proj is doubled into [queries ‖ gate]; split along the head_dim axis.
        let [qg_flat, k_flat, v_flat] = self.adapters.add_parts(x, self.qkv.forward_split(x)?)?;
        let qg = qg_flat.reshape((b, s, nh, 2 * hd))?;
        let q = qg.narrow(3, 0, hd)?.contiguous()?;
        let gate = qg
            .narrow(3, hd, hd)?
            .contiguous()?
            .reshape((b, s, nh * hd))?;
        let k = k_flat.reshape((b, s, nkv, hd))?;
        let v = v_flat.reshape((b, s, nkv, hd))?;

        // Per-head QK-norm then partial RoPE (NeoX) — one fused leaf each (sc-24137) — then
        // transpose into head-major [b,H,s,hd].
        let q = rms_norm_rope(&q, &self.q_norm, self.eps, cos, sin, false)? // [b,s,H,hd]
            .transpose(1, 2)?
            .contiguous()?;
        let k = rms_norm_rope(&k, &self.k_norm, self.eps, cos, sin, false)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        Ok((q, gate, k, v))
    }

    fn finish_output(&self, out: &Tensor, gate: &Tensor, b: usize, s: usize) -> Result<Tensor> {
        let _timed = part("attention output", out.device());
        let merged =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.num_heads * self.head_dim))?;
        // Output gate: multiply by sigmoid(gate) before the output projection.
        let gated = merged.broadcast_mul(&gate_sigmoid(gate, self.round_once)?)?;
        self.adapters.add(3, &gated, self.o_proj.forward(&gated)?)
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: KvSlot<'_>,
        formulation: AttnFormulation,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let (q, gate, k, v) = self.project_qkv_gate(x, cos, sin)?;
        let timed = part("KV write and attention", x.device());

        let decode = |q: &Tensor, k_all: &Tensor, v_all: &Tensor, start: &Tensor| {
            candle_layers::attention::AttentionOp::attend_decode_cuda(
                q,
                &k_all.contiguous()?,
                &v_all.contiguous()?,
                start,
                candle_layers::attention::DecodeAttnSpec {
                    scale: self.scale,
                    softcap: None,
                    window: None,
                },
            )
        };
        let out = match (cache, formulation) {
            // A tree verify forward (SW-F328): the same un-expanded grouped-query attention as
            // the causal step, through the ancestor-only mask.
            (KvSlot::GrowingTree(growing, mask), _) => {
                let (k_all, v_all) = growing.update(&k, &v)?;
                sdpa_gqa(&q, &k_all, &v_all, self.scale, AttnMask::Additive(mask))?
            }
            (KvSlot::StaticTree(fixed, mask), _) => {
                let (k_all, v_all) = fixed.update(0, &k, &v)?;
                sdpa_gqa(&q, &k_all, &v_all, self.scale, AttnMask::Additive(mask))?
            }
            (KvSlot::IndexedTree(fixed, start, mask), _) => {
                let (k_all, v_all) = fixed.update_at(0, &k, &v, start)?;
                sdpa_gqa(&q, &k_all, &v_all, self.scale, AttnMask::Additive(mask))?
            }
            (KvSlot::IndexedReads(fixed, start, reads), _) => {
                let (k_all, v_all) = fixed.update_at(0, &k, &v, start)?;
                reads.attend(&q, &reads.of(&k_all)?, &reads.of(&v_all)?, self.scale)?
            }
            // A short cached step of a model with device positions (sc-24441): the static
            // path's length-aware attention, over the growing concat — one arithmetic still.
            (
                KvSlot::Growing(growing, Some(start)),
                AttnFormulation::Gqa | AttnFormulation::DecodeAttention,
            ) => {
                let (k_all, v_all) = growing.update(&k, &v)?;
                decode(&q, &k_all, &v_all, start)?
            }
            // Reference path: growing concat, then the same grouped-query attention the static
            // path runs (the S4 decision: one attention arithmetic for both slots).
            (
                KvSlot::Growing(growing, _),
                AttnFormulation::Gqa | AttnFormulation::DecodeAttention,
            ) => {
                let (k_all, v_all) = growing.update(&k, &v)?;
                sdpa_gqa_causal(&q, &k_all, &v_all, self.scale)? // [b,H,s,hd]
            }
            // The pre-S4 reference arithmetic, selectable only for comparison rows: growing
            // concat, GQA expanded per step, eager/fused SDPA.
            (KvSlot::Growing(growing, _), AttnFormulation::Expanded) => {
                let (k_all, v_all) = growing.update(&k, &v)?;
                let k_all = repeat_kv(&k_all, self.groups)?;
                let v_all = repeat_kv(&v_all, self.groups)?;
                sdpa(&q, &k_all, &v_all, self.scale, None, AttnMask::Causal)? // [b,H,s,hd]
            }
            // Static path: in-place write, bounded views, grouped-query attention over them —
            // no `cat`, no `repeat_kv`, no copy of the cached history. The formulation selector
            // does not apply: expanding would be exactly the copy this cache exists to remove.
            (KvSlot::Static(fixed, Some(start)), _) => {
                let (k_all, v_all) = fixed.update(0, &k, &v)?;
                decode(&q, &k_all, &v_all, start)?
            }
            (KvSlot::Static(fixed, None), _) => {
                let (k_all, v_all) = fixed.update(0, &k, &v)?;
                sdpa_gqa_causal(&q, &k_all, &v_all, self.scale)? // [b,H,s,hd]
            }
            (KvSlot::Paged(paged, attn_idx), _) => {
                let (k_all, v_all) = paged.update(attn_idx, &k, &v)?;
                sdpa_gqa_causal(&q, &k_all, &v_all, self.scale)?
            }
            // The device-positions step: the same write and causal grouped-query attention, with
            // the position read on the device so the step replays as a CUDA graph.
            (KvSlot::Indexed(fixed, positions), _) => {
                let start = positions.start()?;
                let (k_all, v_all) = fixed.update_at(0, &k, &v, &start)?;
                candle_layers::attention::AttentionOp::attend_decode_cuda(
                    &q,
                    &k_all,
                    &v_all,
                    &start,
                    candle_layers::attention::DecodeAttnSpec {
                        scale: self.scale,
                        softcap: None,
                        window: None,
                    },
                )? // [b,H,s,hd]
            }
        };
        drop(timed);
        self.finish_output(&out, &gate, b, s)
    }

    /// [`forward`](Self::forward) with every query reading only what `selection` picked for it
    /// (Qwen4); without one it reads everything before it.
    fn forward_selected(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: KvSlot<'_>,
        selection: Option<&qwen4::Selection>,
        ordinals: &mut qwen4::Ordinals,
    ) -> Result<Tensor> {
        let Some(selection) = selection else {
            return self.forward(x, cos, sin, cache, AttnFormulation::Gqa);
        };
        let (b, s, _) = x.dims3()?;
        let (q, gate, k, v) = self.project_qkv_gate(x, cos, sin)?;
        let timed = part("KV write and attention", x.device());
        let (k, v) = match cache {
            KvSlot::Growing(growing, _) => growing.update(&k, &v)?,
            KvSlot::Static(fixed, _) => fixed.update(0, &k, &v)?,
            KvSlot::Paged(paged, attn_idx) => paged.update(attn_idx, &k, &v)?,
            _ => return Err(qwen4::unsupported("this attention cache")),
        };
        let out = selection.attend(&q, &k, &v, self.scale, ordinals)?;
        drop(timed);
        self.finish_output(&out, &gate, b, s)
    }

    /// One step of several sequences with a cache each. `selected` says what each sequence's
    /// queries may read (Qwen4; see [`forward_selected`](Self::forward_selected)), or is empty.
    #[allow(clippy::too_many_arguments)]
    fn forward_per_seq(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &[&mut PagedKvCache],
        gather: &ThroughputGather,
        attn_idx: usize,
        selected: &mut [(Option<qwen4::Selection>, &mut qwen4::Ordinals)],
    ) -> Result<Tensor> {
        let (q, gate, k, v) = self.project_qkv_gate(x, cos, sin)?;
        let (b, _h, s, _hd) = q.dims4()?;
        let (kvh, hd) = (self.num_kv_heads, self.head_dim);

        let total_new = b * s;
        let k_tm = k
            .transpose(1, 2)?
            .contiguous()?
            .reshape((total_new, kvh, hd))?;
        let v_tm = v
            .transpose(1, 2)?
            .contiguous()?
            .reshape((total_new, kvh, hd))?;
        caches[0]
            .pool()
            .borrow()
            .scatter_write(attn_idx, &gather.write_index, &k_tm, &v_tm)?;

        let pool = caches[0].pool().borrow();
        // A sequence that reads a part of what is before it takes only that out of the pool.
        let reads = selected
            .iter_mut()
            .map(|(selection, ordinals)| match selection {
                Some(selection) => selection.reads(ordinals),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let all = match reads.iter().any(Option::is_some) {
            true => None,
            false => Some(pool.gather(attn_idx, &gather.index)?),
        };

        #[cfg(feature = "flash-attn")]
        if let (Some((k_rag, v_rag)), true) = (
            &all,
            selected.iter().all(|(selection, _)| selection.is_none()),
        ) {
            if let Some(out) = crate::primitives::attention::try_flash_attn_varlen(
                &q,
                k_rag,
                v_rag,
                &gather.cu_k,
                gather.max_k,
                self.scale,
                None,
            )? {
                return self.finish_output(&out, &gate, b, s);
            }
        }

        let mut outs = Vec::with_capacity(b);
        for i in 0..b {
            let start = gather.cu_k[i] as usize;
            let li = gather.cu_k[i + 1] as usize - start;
            let qi = q.narrow(0, i, 1)?;
            if let Some(Some(reads)) = reads.get(i) {
                let slots = gather.index.narrow(0, start, li)?;
                let (k, v) = reads.of_pool(&pool, attn_idx, &slots)?;
                outs.push(reads.attend(&qi, &k, &v, self.scale)?);
                continue;
            }
            let (k_i, v_i) = match &all {
                Some((k, v)) => (k.narrow(0, start, li)?, v.narrow(0, start, li)?),
                None => pool.gather(attn_idx, &gather.index.narrow(0, start, li)?)?,
            };
            let to_hm = |t: &Tensor| -> Result<Tensor> {
                Ok(t.reshape((1, li, kvh, hd))?.transpose(1, 2)?.contiguous()?)
            };
            let (k_all, v_all) = (to_hm(&k_i)?, to_hm(&v_i)?);
            outs.push(match selected.get_mut(i) {
                Some((Some(selection), ordinals)) => {
                    selection.attend(&qi, &k_all, &v_all, self.scale, ordinals)?
                }
                _ => sdpa_gqa_causal(&qi, &k_all, &v_all, self.scale)?,
            });
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        let out = Tensor::cat(&refs, 0)?;
        self.finish_output(&out, &gate, b, s)
    }
}

/// Dense SwiGLU MLP (`Qwen3_5MLP`) — the 27B FFN.
struct Mlp {
    gate_up: HorizGroup<2>,
    down: Projection,
}

impl Mlp {
    fn record(&self, census: &mut WeightCensus) {
        self.gate_up.record(census);
        census.projections.record(&self.down);
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let [gate, up] = self.gate_up.forward_split(x)?;
        self.down.forward(&swiglu(&gate, &up)?)
    }
}

/// The per-layer FFN: a dense SwiGLU (27B) or a sparse MoE block (35B-A3B).
///
/// The MoE block is the crate's shared [`SparseMoe`] (sc-24440): a softmax router over the experts
/// (top-`experts_per_tok` per token, weights renormalized to sum to 1) plus an always-on
/// **sigmoid-gated** shared expert, routed on the device.
enum Ffn {
    Dense(Mlp),
    Moe(SparseMoe),
}

impl Ffn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Ffn::Dense(m) => {
                let _timed = part("dense MLP", x.device());
                m.forward(x)
            }
            Ffn::Moe(m) => m.forward(x),
        }
    }
}

enum Mixer {
    Delta(GatedDeltaNet),
    Attn(Qwen35Attention),
}

/// What joins a decoder layer's mixer and FFN to the residual stream.
enum Residual {
    Norms(Norms),
    /// Qwen4's several streams, each mixer and FFN between a gated mix and a write-back.
    Streams(Box<qwen4::LayerStreams>),
}

struct Norms {
    routers: Option<mhc::Routers>,
    input_ln: Tensor,
    post_ln: Tensor,
}

/// What each sequence's queries may read in one attention layer of a Qwen4 decoder, with the
/// buffer its ties are broken by.
type Selected<'a> = Vec<(Option<qwen4::Selection>, &'a mut qwen4::Ordinals)>;

struct DecoderLayer {
    residual: Residual,
    mixer: Mixer,
    ffn: Ffn,
    eps: f64,
}

impl DecoderLayer {
    fn record(&self, census: &mut WeightCensus) {
        match &self.residual {
            Residual::Norms(norms) => {
                if let Some(r) = &norms.routers {
                    for t in r.tensors() {
                        census.record_tensor(t);
                    }
                }
                census.record_tensor(&norms.input_ln);
                census.record_tensor(&norms.post_ln);
            }
            Residual::Streams(streams) => streams.record(census),
        }
        match &self.mixer {
            Mixer::Delta(d) => d.record(census),
            Mixer::Attn(a) => {
                a.adapters.record(census);
                a.qkv.record(census);
                census.projections.record(&a.o_proj);
                census.record_tensor(&a.q_norm);
                census.record_tensor(&a.k_norm);
            }
        }
        match &self.ffn {
            Ffn::Dense(m) => m.record(census),
            Ffn::Moe(moe) => moe.record(census),
        }
    }
}

/// `input_ids` read back from the device.
fn host_ids(input_ids: &Tensor) -> Result<Vec<u32>> {
    crate::primitives::host_sync::note_host_sync();
    Ok(input_ids
        .flatten_all()?
        .to_dtype(DType::U32)?
        .to_vec1::<u32>()?)
}

impl DecoderLayer {
    /// The layer's norms, refusing a Qwen4 layer: a forward that reads them cannot run one.
    fn norms(&self) -> Result<&Norms> {
        match &self.residual {
            Residual::Norms(norms) => Ok(norms),
            Residual::Streams(_) => Err(qwen4::unsupported("this decoder pass")),
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        formulation: AttnFormulation,
    ) -> Result<Tensor> {
        self.forward_with(x, cos, sin, cache, formulation, None, None)
    }

    /// [`forward`](Self::forward) on the device-positions step when `positions` is set
    /// (sc-24441): a static attention slot writes and attends at the staged device start, a
    /// DeltaNet ring is indexed on the device. With `decode_start` set instead, an ordinary
    /// attention slot attends with the same length-aware decode attention from that host-staged
    /// start.
    #[allow(clippy::too_many_arguments)]
    fn forward_with(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        formulation: AttnFormulation,
        positions: Option<&DevicePositions>,
        decode_start: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_with_slot(
            x,
            cos,
            sin,
            cache,
            formulation,
            positions,
            decode_start,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_paged(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        formulation: AttnFormulation,
        positions: Option<&DevicePositions>,
        decode_start: Option<&Tensor>,
        paged: Option<(&mut PagedKvCache, usize)>,
    ) -> Result<Tensor> {
        self.forward_with_slot(
            x,
            cos,
            sin,
            cache,
            formulation,
            positions,
            decode_start,
            paged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_slot(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        formulation: AttnFormulation,
        positions: Option<&DevicePositions>,
        decode_start: Option<&Tensor>,
        paged: Option<(&mut PagedKvCache, usize)>,
    ) -> Result<Tensor> {
        let mut paged = paged;
        let norms = self.norms()?;
        let attention = |x: &Tensor| -> Result<Tensor> {
            let normed = rms_norm(x, &norms.input_ln, self.eps)?;
            Ok(match (&self.mixer, cache) {
                (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => {
                    d.forward_at(&normed, c, positions)?
                }
                (Mixer::Attn(a), Qwen35LayerCache::Attn(_)) if paged.is_some() => {
                    let (pkv, attn_idx) = paged.take().expect("checked is_some");
                    a.forward(&normed, cos, sin, KvSlot::Paged(pkv, attn_idx), formulation)?
                }
                (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => a.forward(
                    &normed,
                    cos,
                    sin,
                    KvSlot::Growing(c, decode_start),
                    formulation,
                )?,
                (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c)) => {
                    let slot = match positions {
                        Some(p) => KvSlot::Indexed(c, p),
                        None => KvSlot::Static(c, decode_start),
                    };
                    a.forward(&normed, cos, sin, slot, formulation)?
                }
                _ => return Err(Error::Msg("qwen3_5: cache/mixer type mismatch".into())),
            })
        };
        if let Some(routers) = &norms.routers {
            return routers.forward(x, attention, |branch| {
                self.ffn
                    .forward(&rms_norm(branch, &norms.post_ln, self.eps)?)
            });
        }
        let r = attention(x)?;
        self.finish(x, &r)
    }

    /// A Qwen4 layer over its residual streams `[B, S, count · hidden]`. `mixer` runs the layer's
    /// DeltaNet or attention; an attention also gets what each sequence's queries may read.
    fn forward_streams(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        step: &mut qwen4::Step<'_>,
        mixer: impl FnOnce(&Tensor, &mut Selected<'_>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let Residual::Streams(streams) = &self.residual else {
            return Err(Self::mismatch());
        };
        let step = std::cell::RefCell::new(step);
        streams.forward(
            x,
            |lookup, x| lookup.forward(x, &mut step.borrow_mut()),
            |x| {
                let qwen4::Step {
                    indexes,
                    ordinals,
                    keep,
                    ..
                } = &mut **step.borrow_mut();
                let selections = match &streams.index {
                    None => Vec::new(),
                    Some(index) => {
                        let mut states = indexes.next().ok_or_else(Self::mismatch)?;
                        index.select(x, cos, sin, &mut states, *keep)?
                    }
                };
                let ordinals = ordinals.iter_mut().map(|o| &mut **o);
                mixer(x, &mut selections.into_iter().zip(ordinals).collect())
            },
            |x| self.ffn.forward(x),
        )
    }

    /// A Qwen4 layer of the step staged in `fixed` ([`qwen4::Fixed`]). `at` counts the lookup and
    /// the attention layers passed so far. `tap` gets what the layer's DeltaNet or attention reads.
    #[allow(clippy::too_many_arguments)]
    fn forward_streams_at(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        positions: &DevicePositions,
        fixed: &qwen4::Fixed,
        visible: Option<&qwen4::Visible>,
        [lookups, attentions]: &mut [usize; 2],
        tap: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let Residual::Streams(streams) = &self.residual else {
            return Err(Self::mismatch());
        };
        streams.forward(
            x,
            |lookup, x| {
                *lookups += 1;
                fixed.lookup(lookup, *lookups - 1, x)
            },
            |x| {
                tap(x)?;
                match (&self.mixer, &streams.index, cache) {
                    (Mixer::Delta(d), _, Qwen35LayerCache::Delta(c)) => {
                        d.forward_at(x, c, Some(positions))
                    }
                    (Mixer::Attn(a), Some(index), Qwen35LayerCache::StaticAttn(c)) => {
                        *attentions += 1;
                        let reads = fixed.select(index, *attentions - 1, x, cos, sin, visible)?;
                        let start = positions.start()?;
                        let slot = match &reads {
                            Some(reads) => KvSlot::IndexedReads(c, &start, reads),
                            None => KvSlot::Indexed(c, positions),
                        };
                        a.forward(x, cos, sin, slot, AttnFormulation::Gqa)
                    }
                    _ => Err(Self::mismatch()),
                }
            },
            |x| self.ffn.forward(x),
        )
    }

    /// [`forward_streams`](Self::forward_streams) of one sequence. `tap` gets what the layer's
    /// DeltaNet or attention reads.
    #[allow(clippy::too_many_arguments)]
    fn forward_streams_one(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        paged: Option<(&mut PagedKvCache, usize)>,
        step: &mut qwen4::Step<'_>,
        tap: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.forward_streams(x, cos, sin, step, |x, selected| {
            tap(x)?;
            let (a, slot) = match (&self.mixer, cache, paged) {
                (Mixer::Delta(d), Qwen35LayerCache::Delta(c), _) => {
                    return d.forward_at(x, c, None)
                }
                (Mixer::Attn(a), Qwen35LayerCache::Attn(_), Some((kv, attn_idx))) => {
                    (a, KvSlot::Paged(kv, attn_idx))
                }
                (Mixer::Attn(a), Qwen35LayerCache::Attn(c), None) => (a, KvSlot::Growing(c, None)),
                (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c), _) => {
                    (a, KvSlot::Static(c, None))
                }
                _ => return Err(Self::mismatch()),
            };
            let (selection, ordinals) = selected.first_mut().ok_or_else(Self::mismatch)?;
            a.forward_selected(x, cos, sin, slot, selection.as_ref(), ordinals)
        })
    }

    fn mismatch() -> Error {
        Error::Msg("qwen4: cache/mixer type mismatch".into())
    }

    /// One DeltaNet layer of a batched step; `step` is a Qwen4 decoder's, over its streams.
    fn forward_per_seq_delta(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &mut [&mut DeltaNetCache],
        step: Option<&mut qwen4::Step<'_>>,
        tap: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let Mixer::Delta(d) = &self.mixer else {
            return Err(Error::Msg("qwen3_5: expected GatedDeltaNet mixer".into()));
        };
        if let Some(step) = step {
            return self.forward_streams(x, cos, sin, step, |x, _| {
                tap(x)?;
                d.forward_per_seq(x, caches)
            });
        }
        let norms = self.norms()?;
        if norms.routers.is_some() {
            return Err(Error::Unsupported(
                "SenseNova-Loop: continuous batching is not supported".into(),
            ));
        }
        let normed = rms_norm(x, &norms.input_ln, self.eps)?;
        let r = d.forward_per_seq(&normed, caches)?;
        self.finish(x, &r)
    }

    /// One attention layer of a batched step; `step` is a Qwen4 decoder's, over its streams.
    #[allow(clippy::too_many_arguments)]
    fn forward_per_seq_attn(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        caches: &[&mut PagedKvCache],
        gather: &ThroughputGather,
        attn_idx: usize,
        step: Option<&mut qwen4::Step<'_>>,
        tap: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let Mixer::Attn(a) = &self.mixer else {
            return Err(Error::Msg("qwen3_5: expected Qwen35Attention mixer".into()));
        };
        if let Some(step) = step {
            return self.forward_streams(x, cos, sin, step, |x, selected| {
                tap(x)?;
                a.forward_per_seq(x, cos, sin, caches, gather, attn_idx, selected)
            });
        }
        let norms = self.norms()?;
        if norms.routers.is_some() {
            return Err(Error::Unsupported(
                "SenseNova-Loop: continuous batching is not supported".into(),
            ));
        }
        let normed = rms_norm(x, &norms.input_ln, self.eps)?;
        let r = a.forward_per_seq(&normed, cos, sin, caches, gather, attn_idx, &mut [])?;
        self.finish(x, &r)
    }

    /// Residual add + post-attention norm as one fused leaf (sc-24137), then the FFN; `h` carries
    /// forward.
    fn finish(&self, x: &Tensor, r: &Tensor) -> Result<Tensor> {
        let (h, normed) = rms_norm_residual(x, r, &self.norms()?.post_ln, self.eps)?;
        let m = self.ffn.forward(&normed)?;
        Ok(h.broadcast_add(&m)?)
    }

    /// The layer over a verify tree (feature SW-F328): a DeltaNet layer recurs along each row's
    /// branch, an attention layer attends through the ancestor-only `mask`.
    fn forward_tree(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35LayerCache,
        plan: &TreePlan,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let norms = self.norms()?;
        if norms.routers.is_some() {
            return Err(Error::Unsupported(SENSENOVA_TREE_UNSUPPORTED.into()));
        }
        let normed = rms_norm(x, &norms.input_ln, self.eps)?;
        let r = match (&self.mixer, cache) {
            (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => d.forward_tree(&normed, c, plan)?,
            (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => a.forward(
                &normed,
                cos,
                sin,
                KvSlot::GrowingTree(c, mask),
                AttnFormulation::Gqa,
            )?,
            (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c)) => a.forward(
                &normed,
                cos,
                sin,
                KvSlot::StaticTree(c, mask),
                AttnFormulation::Gqa,
            )?,
            _ => return Err(Error::Msg("qwen3_5: cache/mixer type mismatch".into())),
        };
        self.finish(x, &r)
    }
}

/// A single full-attention layer's growing KV (the linear layers use [`DeltaNetCache`] instead).
#[derive(Clone, Debug, Default)]
pub struct AttnKv {
    kv: Option<(Tensor, Tensor)>,
}

impl AttnKv {
    fn update(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let merged = match self.kv.take() {
            Some((pk, pv)) => {
                crate::primitives::kv_cache::note_kv_materialize();
                (Tensor::cat(&[&pk, k], 2)?, Tensor::cat(&[&pv, v], 2)?)
            }
            None => (k.clone(), v.clone()),
        };
        self.kv = Some((merged.0.clone(), merged.1.clone()));
        Ok(merged)
    }

    fn offset(&self) -> i32 {
        self.kv
            .as_ref()
            .map(|(k, _)| k.dims()[2] as i32)
            .unwrap_or(0)
    }

    /// Keep positions `0..len` along the sequence axis (the growing-KV half of a rollback). The
    /// narrowed views are made contiguous so the next append copies only what is kept.
    fn truncate(&mut self, len: i32) -> Result<()> {
        let Some((k, v)) = self.kv.take() else {
            return Ok(());
        };
        let cur = k.dims()[2];
        let len = usize::try_from(len).map_err(|_| Error::Msg("AttnKv: negative length".into()))?;
        if len > cur {
            return Err(Error::Msg(format!(
                "AttnKv: cannot truncate to {len} past {cur} cached positions"
            )));
        }
        if len == 0 {
            return Ok(());
        }
        if len == cur {
            self.kv = Some((k, v));
            return Ok(());
        }
        self.kv = Some((
            k.narrow(2, 0, len)?.contiguous()?,
            v.narrow(2, 0, len)?.contiguous()?,
        ));
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.kv
            .as_ref()
            .map(|(k, v)| tensor_bytes(k).saturating_add(tensor_bytes(v)))
            .unwrap_or(0)
    }
}

/// The shape of one linear layer's recurrent state — what a [`RingSpec`] is built from
/// (the batch is 1: the step seam and the provider decode one request per cache).
#[derive(Clone, Debug)]
struct RecurrentShape {
    conv_dims: (usize, usize, usize),
    conv_dtype: DType,
    ssm_dims: (usize, usize, usize, usize),
    device: Device,
}

impl RecurrentShape {
    fn ring_spec(&self, depth: usize) -> RingSpec {
        RingSpec {
            slots: depth + 1,
            conv_dims: self.conv_dims,
            conv_dtype: self.conv_dtype,
            ssm_dims: self.ssm_dims,
            ssm_dtype: DType::F32,
            device: self.device.clone(),
        }
    }
}

/// Positions before the current one a cache built through [`Qwen35Model::new_cache`] (and so
/// `Decode::make_cache`) can roll back to — the reference and MTP paths the provider runs. Neither
/// calls [`Qwen35Cache::rollback_to`] (the MTP loop restores a clone), so they keep **no**
/// checkpoint ring: such a cache holds exactly one recurrent state (the live one), which is what
/// request admission charges (E6, [`Qwen35Model::recurrent_state_bytes`]`(1)`).
pub const REFERENCE_MAX_CHECKPOINTS: usize = 0;

/// Positions before the current one a cache built through the unbounded [`StepModel::new_cache`]
/// can roll back to: its per-token checkpoint ring holds `1 + STEP_MAX_CHECKPOINTS` states (the
/// live one plus this many earlier positions). The bounded [`StepModel::new_cache_for`] — what
/// every request runs on — sizes the ring for the caller's overshoot instead (`K` drafts → a ring
/// of `K + 2` positions: the step start plus the `K + 1` verify positions), and admission prices
/// exactly that ([`Qwen35Model::recurrent_state_bytes`]). Each ring slot is one full recurrent
/// state — on Qwen3.8-27B ~151 MB of SSM state (48 linear layers × 48 value heads × 128 × 128 × 4 B)
/// plus a ~2.9 MB bf16 conv tail (48 × 3 × 10240 × 2 B). Deeper history is opt-in via
/// [`Qwen35Cache::set_max_checkpoints`].
pub const STEP_MAX_CHECKPOINTS: usize = 2;

/// The per-layer cache slot — a recurrent [`DeltaNetCache`] for linear layers, and for
/// full-attention layers either the growing reference KV ([`AttnKv`]) or a single-layer
/// preallocated [`StaticKvCache`] (story sc-24132). A cache holds one kind of attention slot
/// throughout; [`Qwen35Cache::kv_kind`] says which.
///
/// Not `Clone`: a static slot's copy is a full device copy that can fail, so copying goes through
/// the fallible [`try_clone`](Self::try_clone) (and [`Qwen35Cache::try_clone`]) instead of a
/// `Clone` that would have to panic.
#[derive(Debug)]
pub enum Qwen35LayerCache {
    /// Boxed: the recurrent slot (state, conv tail and checkpoint ring) is several times the
    /// attention slots' size, and every access already goes through a reference.
    Delta(Box<DeltaNetCache>),
    Attn(AttnKv),
    StaticAttn(StaticKvCache),
}

impl Qwen35LayerCache {
    /// A deep copy of the slot (see [`StaticKvCache::try_clone`] for the static case).
    pub fn try_clone(&self) -> Result<Self> {
        Ok(match self {
            Qwen35LayerCache::Delta(c) => Qwen35LayerCache::Delta(Box::new(c.try_clone()?)),
            Qwen35LayerCache::Attn(a) => Qwen35LayerCache::Attn(a.clone()),
            Qwen35LayerCache::StaticAttn(s) => Qwen35LayerCache::StaticAttn(s.try_clone()?),
        })
    }
}

/// Padded candidate-count buckets captured as CUDA graphs for Qwen3.5/3.8 tree verification (`SW-F391`).
/// Physical rows forwarded for a bucket are `bucket + 1` (anchor + `bucket` candidate slots).
pub const TREE_GRAPH_BUCKETS: [usize; 2] = [8, 16];

/// Select the smallest padded candidate bucket in [`TREE_GRAPH_BUCKETS`] serving `candidates`.
pub fn tree_graph_bucket_for_candidates(candidates: usize) -> Option<usize> {
    TREE_GRAPH_BUCKETS
        .iter()
        .copied()
        .find(|&cap| candidates > 0 && candidates <= cap)
}

/// Shared fixed-address buffers on [`Qwen35Cache`] for bucketed tree verification graphs
/// (`max_rows = 1 + MAX_TREE_ROWS`).
#[derive(Debug)]
pub(crate) struct BucketWorkspace {
    ids: Tensor,
    rope_pos: Tensor,
    parents: Tensor,
    vis: Tensor,
    attn_mask: Tensor,
    max_rows: usize,
}

impl BucketWorkspace {
    fn new(max_rows: usize, kv_capacity: usize, dtype: DType, device: &Device) -> Result<Self> {
        if max_rows == 0 || kv_capacity == 0 {
            return Err(Error::Msg(format!(
                "BucketWorkspace: invalid max_rows={max_rows}, kv_capacity={kv_capacity}"
            )));
        }
        Ok(Self {
            ids: Tensor::zeros((1, max_rows), DType::U32, device)?,
            rope_pos: Tensor::zeros(max_rows, DType::F32, device)?,
            parents: Tensor::zeros(max_rows, DType::U32, device)?,
            vis: Tensor::zeros(max_rows * max_rows, DType::U32, device)?,
            attn_mask: Tensor::zeros((1, 1, max_rows, kv_capacity), dtype, device)?,
            max_rows,
        })
    }

    fn addresses(&self) -> Result<[usize; 5]> {
        Ok([
            storage_address(&self.ids)?,
            storage_address(&self.rope_pos)?,
            storage_address(&self.parents)?,
            storage_address(&self.vis)?,
            storage_address(&self.attn_mask)?,
        ])
    }

    fn bytes(&self) -> usize {
        [
            &self.ids,
            &self.rope_pos,
            &self.parents,
            &self.vis,
            &self.attn_mask,
        ]
        .into_iter()
        .fold(0usize, |acc, t| acc.saturating_add(tensor_bytes(t)))
    }

    fn views(&self, padded_rows: usize) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        if padded_rows == 0 || padded_rows > self.max_rows {
            return Err(Error::Msg(format!(
                "BucketWorkspace: padded_rows={padded_rows} outside 1..={}",
                self.max_rows
            )));
        }
        Ok((
            self.ids.narrow(1, 0, padded_rows)?,
            self.rope_pos.narrow(0, 0, padded_rows)?,
            self.parents.narrow(0, 0, padded_rows)?,
            self.vis.narrow(0, 0, padded_rows * padded_rows)?,
            self.attn_mask.narrow(2, 0, padded_rows)?,
        ))
    }

    fn stage(
        &self,
        base: i32,
        rope_delta: i32,
        tree: &TreeVerify<'_>,
        padded_rows: usize,
    ) -> Result<()> {
        let active_rows = tree.tree.rows();
        if padded_rows > self.max_rows || active_rows > padded_rows {
            return Err(Error::Msg(format!(
                "BucketWorkspace::stage: active_rows={active_rows} / padded_rows={padded_rows} exceeds max_rows={}",
                self.max_rows
            )));
        }
        let dev = self.ids.device();
        let mut ids = Vec::with_capacity(padded_rows);
        ids.push(u32::try_from(tree.anchor).map_err(|_| {
            Error::Msg(format!(
                "stage_tree_verify: negative anchor {}",
                tree.anchor
            ))
        })?);
        for n in tree.tree.nodes() {
            ids.push(u32::try_from(n.token).map_err(|_| {
                Error::Msg(format!(
                    "stage_tree_verify: negative node token {}",
                    n.token
                ))
            })?);
        }
        ids.resize(padded_rows, 0u32);
        self.ids
            .slice_set(&Tensor::from_vec(ids, (1, padded_rows), dev)?, 1, 0)?;

        let start_rope = base + rope_delta;
        let mut rope_pos: Vec<f32> = tree
            .positions(start_rope)
            .into_iter()
            .map(|p| p as f32)
            .collect();
        rope_pos.resize(padded_rows, start_rope as f32);
        self.rope_pos
            .slice_set(&Tensor::from_vec(rope_pos, padded_rows, dev)?, 0, 0)?;

        let plan = TreePlan::new(tree.tree);
        let mut parents: Vec<u32> = plan
            .parents
            .iter()
            .map(|p| p.map_or(u32::MAX, |r| r as u32))
            .collect();
        parents.resize(padded_rows, 0u32);
        self.parents
            .slice_set(&Tensor::from_vec(parents, padded_rows, dev)?, 0, 0)?;

        let visible = tree.tree.visibility();
        let mut vis = vec![0u32; padded_rows * padded_rows];
        for i in 0..active_rows {
            for j in 0..active_rows {
                if visible[i * active_rows + j] {
                    vis[i * padded_rows + j] = 1;
                }
            }
        }
        for i in active_rows..padded_rows {
            vis[i * padded_rows] = 1;
            vis[i * padded_rows + i] = 1;
        }
        self.vis.slice_set(
            &Tensor::from_vec(vis, padded_rows * padded_rows, dev)?,
            0,
            0,
        )?;
        Ok(())
    }
}

/// Fixed-address workspace lazily allocated on [`Qwen35Cache`] for bucketed tree CUDA graphs
/// (`SW-F391` / `SW-7354`): separate from [`Qwen35Cache::graph_identity`] so lazy allocation never
/// invalidates linear decode/verify graphs.
#[derive(Debug)]
pub(crate) struct TreeGraphWorkspace {
    pub(crate) shared: BucketWorkspace,
    pub(crate) delta: Vec<DeltaTreeWorkspace>,
}

impl TreeGraphWorkspace {
    fn bytes(&self) -> usize {
        self.delta
            .iter()
            .fold(self.shared.bytes(), |acc, d| acc.saturating_add(d.bytes()))
    }
}

/// The hybrid decoder's cache: one slot per decoder layer, with the linear layers' per-token
/// checkpoint rings that make it a [`DecodeCache`].
///
/// Every linear layer's [`DeltaNetCache`] holds a preallocated ring of the recurrent state after
/// each of the newest [`max_checkpoints`](Self::set_max_checkpoints)` + 1` positions (story
/// sc-24131): a multi-token verify forward checkpoints every one of its positions, so
/// [`rollback_to`](Self::rollback_to) can return to **any** position inside the last verify step
/// exactly — no replay forward — and refuses positions older than the ring holds rather than
/// approximating them. Rollback is a slot selection; the ring's buffers and addresses never move.
///
/// Retention depends on who built the cache: [`Qwen35Model::new_cache`] (reference / MTP paths)
/// keeps [`REFERENCE_MAX_CHECKPOINTS`] (no ring), [`StepModel::new_cache`] keeps
/// [`STEP_MAX_CHECKPOINTS`], [`StepModel::new_cache_for`] the caller's overshoot plus one.
///
/// The full-attention slots are either the growing [`AttnKv`] (the reference path and the parity
/// oracle) or, for a cache built by [`Qwen35Model::new_static_cache`] / [`StepModel::new_cache_for`],
/// one preallocated [`StaticKvCache`] per attention layer sized for the request's capacity: written
/// in place, rolled back by moving the offset, buffers never reallocated (story sc-24132).
///
/// Not `Clone` — see [`try_clone`](Self::try_clone).
#[derive(Debug)]
pub struct Qwen35Cache {
    owner: std::sync::Arc<[usize]>,
    layers: Vec<Qwen35LayerCache>,
    /// Positions before the current one the linear layers' rings can roll back to (`0`: no ring).
    max_checkpoints: usize,
    /// One linear layer's state shape — what a ring of any depth is built from.
    recurrent_shape: RecurrentShape,
    /// Added to the cache position to form the RoPE position of every token a
    /// [`StepModel::forward_step`] feeds (see [`set_rope_delta`](Self::set_rope_delta)).
    rope_delta: i32,
    /// The device-staged step positions of a static cache built with them (sc-24441; see
    /// [`Qwen35Model::set_device_positions`]); `None` otherwise.
    positions: Option<DevicePositions>,
    /// Shared paged KV cache for full-attention layers during continuous batching; `None`
    /// otherwise.
    paged_kv: Option<PagedKvCache>,
    /// Lazily allocated fixed buffers for bucketed tree CUDA graphs (`None` until used).
    tree_workspace: Option<TreeGraphWorkspace>,
    /// What a Qwen4 decoder keeps beside its layers' slots.
    qwen4: Option<qwen4::State>,
    /// Mirrored rank-1 cache shard under TP=2 (`None` for single-device models; `SW-7362`).
    tp_rank1: Option<Box<Qwen35Cache>>,
}

impl Qwen35Cache {
    /// A deep copy of the whole cache (every layer slot, checkpoint rings included). The MTP
    /// loop's "verify on a trial copy, restore the base on rejection" rollback is built on this.
    /// For a static cache the copy is a full device copy of every attention buffer (and of every
    /// ring), and a failed copy is returned as the device's error rather than panicking.
    pub fn try_clone(&self) -> Result<Self> {
        if self.paged_kv.is_some() {
            return Err(Error::Unsupported(
                "Qwen35Cache: paged continuous-batching caches cannot be cloned".into(),
            ));
        }
        Ok(Self {
            owner: self.owner.clone(),
            layers: self
                .layers
                .iter()
                .map(Qwen35LayerCache::try_clone)
                .collect::<Result<Vec<_>>>()?,
            max_checkpoints: self.max_checkpoints,
            recurrent_shape: self.recurrent_shape.clone(),
            rope_delta: self.rope_delta,
            // Own buffers (staged per step, so nothing to copy).
            positions: self
                .positions
                .as_ref()
                .map(|p| DevicePositions::new(p.device()))
                .transpose()?,
            paged_kv: None,
            tree_workspace: None,
            qwen4: self
                .qwen4
                .as_ref()
                .map(qwen4::State::try_clone)
                .transpose()?,
            tp_rank1: self
                .tp_rank1
                .as_deref()
                .map(Self::try_clone)
                .transpose()?
                .map(Box::new),
        })
    }

    /// Bytes currently held by the lazily allocated bucketed tree CUDA-graph workspace, if any.
    pub fn tree_graph_workspace_bytes(&self) -> usize {
        self.tree_workspace
            .as_ref()
            .map_or(0, TreeGraphWorkspace::bytes)
            .saturating_add(
                self.tp_rank1
                    .as_deref()
                    .map_or(0, Self::tree_graph_workspace_bytes),
            )
    }

    /// The staged device positions, when this cache keeps them (sc-24441).
    pub fn device_positions(&self) -> Option<&DevicePositions> {
        self.positions.as_ref()
    }

    /// The linear layers' checkpoint-ring length (`None` without a ring): what the device ring
    /// indices are taken modulo.
    fn ring_slots(&self) -> Option<usize> {
        self.layers.iter().find_map(|l| match l {
            Qwen35LayerCache::Delta(c) => c.ring_spec().map(|s| s.slots),
            _ => None,
        })
    }

    /// The shift between cache positions and RoPE positions for tokens fed through the step seam
    /// ([`StepModel::forward_step`] uses `offset() + rope_delta()`): zero for a text prompt, the
    /// interleaved M-RoPE `mrope_delta` after a multimodal prefill, whose 3-D positions end past
    /// the sequence length. Set by the caller that prefilled the cache; a configuration, not a
    /// state — `reset` and `rollback_to` leave it alone.
    pub fn set_rope_delta(&mut self, delta: i32) {
        self.rope_delta = delta;
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.set_rope_delta(delta);
        }
    }

    /// Say on the host which tokens the next forward feeds, placeholders of a multimodal prompt
    /// included: a Qwen4 decoder looks its n-gram table up by token id. A forward over embeddings
    /// needs them; one over token ids would read them back from the device. Nothing else reads
    /// them.
    pub fn set_prompt_ids(&mut self, ids: &[i32]) {
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.set_prompt_ids(ids);
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.set_prompt_ids(ids);
        }
    }

    /// The step seam's RoPE shift (see [`set_rope_delta`](Self::set_rope_delta)).
    pub fn rope_delta(&self) -> i32 {
        self.rope_delta
    }

    /// Positions already cached — the RoPE offset for the next step (read from the first full-attn
    /// layer, or the first linear layer when the schedule has no full-attention layer; all layers
    /// advance in lockstep).
    pub fn offset(&self) -> i32 {
        if let Some(paged) = &self.paged_kv {
            if self
                .layers
                .iter()
                .any(|l| !matches!(l, Qwen35LayerCache::Delta(_)))
            {
                return paged.offset();
            }
        }
        self.layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Attn(a) => Some(a.offset()),
                Qwen35LayerCache::StaticAttn(s) => Some(s.offset()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .or_else(|| {
                self.layers.iter().find_map(|l| match l {
                    Qwen35LayerCache::Delta(c) => Some(c.offset()),
                    Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => None,
                })
            })
            .unwrap_or(0)
    }

    /// Drop all cached state. A static cache keeps its buffers, and so does every checkpoint ring
    /// (offsets go to zero; the bytes are overwritten by the next prefill).
    pub fn reset(&mut self) {
        if let Some(paged) = &mut self.paged_kv {
            paged.reset();
        }
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.reset(),
                Qwen35LayerCache::Attn(a) => a.kv = None,
                Qwen35LayerCache::StaticAttn(s) => s.reset(),
            }
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.reset();
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.reset();
        }
    }

    /// Which KV cache implementation the full-attention layers run on.
    pub fn kv_kind(&self) -> KvCacheKind {
        if self
            .layers
            .iter()
            .any(|l| matches!(l, Qwen35LayerCache::StaticAttn(_)))
        {
            KvCacheKind::Static
        } else {
            KvCacheKind::Growing
        }
    }

    /// Positions a static cache can hold, or `None` for a growing cache.
    pub fn kv_capacity(&self) -> Option<usize> {
        self.layers.iter().find_map(|l| match l {
            Qwen35LayerCache::StaticAttn(s) => Some(s.capacity()),
            _ => None,
        })
    }

    /// The `(keys, values)` storage addresses of every static attention layer's buffers, in layer
    /// order (see [`crate::primitives::storage_address`]) — empty for a growing
    /// cache. The pointer-stability gate (AC3) reads these across steps and rollbacks.
    pub fn static_kv_addresses(&self) -> Result<Vec<(usize, usize)>> {
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::StaticAttn(s) => Some(s.storage_addresses(0)),
                _ => None,
            })
            .collect()
    }

    /// The storage addresses of every linear layer's `(conv, ssm)` checkpoint ring, in layer
    /// order (see [`crate::primitives::storage_address`]) — empty for a cache
    /// without rings or whose rings are not yet allocated. The pointer-stability gate reads these
    /// across verify steps and rollbacks; the CUDA-graph runner (S6) captures them.
    pub fn recurrent_ring_addresses(&self) -> Result<Vec<(usize, usize)>> {
        let mut out = Vec::new();
        for l in &self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                if let Some(addresses) = c.ring_addresses()? {
                    out.push(addresses);
                }
            }
        }
        Ok(out)
    }

    /// Every linear layer's live recurrent state `(conv tail, SSM state)`, in layer order —
    /// `None` before the first forward. What the rollback gate compares against a fresh decode.
    pub fn recurrent_states(&self) -> Vec<(Option<&Tensor>, Option<&Tensor>)> {
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen35LayerCache::Delta(c) => Some((c.conv_state(), c.ssm_state())),
                Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => None,
            })
            .collect()
    }

    /// Allocate every linear layer's checkpoint ring now (a no-op without rings or once
    /// allocated), so a request fails closed at admission rather than at its first forward.
    pub fn preallocate_recurrent(&mut self) -> Result<()> {
        for l in &mut self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                c.preallocate()?;
            }
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.preallocate_recurrent()?;
        }
        Ok(())
    }

    /// Called at the start of every forward over `steps` new positions: refuses a step that would
    /// end past a static cache's capacity ([`Error::KvCapacityExceeded`], before any layer runs or
    /// any state changes). The per-token checkpoints are written by the layers themselves.
    fn begin_forward(&self, steps: usize) -> Result<()> {
        if let Some(capacity) = self.kv_capacity() {
            let end = usize::try_from(self.offset())
                .unwrap_or(0)
                .saturating_add(steps);
            if end > capacity {
                return Err(Error::KvCapacityExceeded {
                    requested: end,
                    capacity,
                });
            }
        }
        if let Some(rank1) = &self.tp_rank1 {
            rank1.begin_forward(steps)?;
        }
        Ok(())
    }

    /// Whether a forward of `steps` tokens at RoPE position `offset` runs the device-positions path.
    fn steps_on_device(&self, steps: usize, offset: i32) -> bool {
        steps <= MAX_DEVICE_STEP_TOKENS
            && self.offset() > 0
            && self.positions.is_some()
            && offset == self.offset() + self.rope_delta()
            && !crate::primitives::in_prefill()
    }

    /// Change how many positions before the current one the cache can roll back to: every linear
    /// layer's ring is reallocated for `max + 1` positions, carrying over the restorable positions
    /// that still fit (`0` drops the rings: rollback to anything but the current position and
    /// zero is refused). Every layer's replacement is built before any is swapped in, so a failed
    /// allocation (or carry-over) leaves the cache untouched — every ring, its depth, the
    /// recurrent bytes and `max_checkpoints` as they were; the price is that the old and new rings
    /// coexist until the swap. No-op when unchanged.
    pub fn set_max_checkpoints(&mut self, max: usize) -> Result<()> {
        if max == self.max_checkpoints {
            return Ok(());
        }
        let spec = (max > 0).then(|| self.recurrent_shape.ring_spec(max));
        self.replace_rings(max, &mut |_| spec.clone())?;
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.set_max_checkpoints(max)?;
        }
        Ok(())
    }

    /// Rebuild every linear layer's ring with `spec_for(i)` (`i` counts the linear layers) and
    /// swap them all in only once every one succeeded; the cache is untouched on error.
    fn replace_rings(
        &mut self,
        max: usize,
        spec_for: &mut dyn FnMut(usize) -> Option<RingSpec>,
    ) -> Result<()> {
        let mut replacements = Vec::new();
        for (at, l) in self.layers.iter().enumerate() {
            if let Qwen35LayerCache::Delta(c) = l {
                replacements.push((at, c.resized(spec_for(replacements.len()))?));
            }
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.retain(max)?;
        }
        for (at, c) in replacements {
            self.layers[at] = Qwen35LayerCache::Delta(Box::new(c));
        }
        self.max_checkpoints = max;
        Ok(())
    }

    /// How many positions before the current one this cache can roll back to at most.
    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Logical bytes of recurrent (Gated DeltaNet) state the cache holds: every linear layer's
    /// ring (live slot plus checkpoint slots), or its live state for a ring-less cache. The
    /// attention KV is excluded — this is the term admission prices as `recurrent_bytes`
    /// ([`Qwen35Model::recurrent_state_bytes`]).
    pub fn recurrent_bytes(&self) -> usize {
        self.layers
            .iter()
            .fold(0usize, |acc, l| match l {
                Qwen35LayerCache::Delta(c) => {
                    let (live, checkpoint) = c.memory_bytes();
                    acc.saturating_add(live).saturating_add(checkpoint)
                }
                Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => acc,
            })
            .saturating_add(self.tp_rank1.as_deref().map_or(0, Self::recurrent_bytes))
    }

    /// The positions [`rollback_to`](Self::rollback_to) can currently return to, ascending
    /// (`0` and the current position are always possible and not listed): the window the
    /// linear layers' rings hold.
    pub fn checkpoint_offsets(&self) -> Vec<i32> {
        self.layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Delta(c) => Some(c.restorable()),
                Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => None,
            })
            .unwrap_or_default()
    }

    /// Roll the cache back so the next step continues from position `n` (see
    /// [`DecodeCache::rollback_to`]): the full-attention KV is narrowed to `n` (a static cache
    /// just moves its offset — its buffers and their addresses are untouched) and every linear
    /// layer's ring selects its slot for `n` (no copy). `n == offset()` is a no-op once every linear
    /// layer is at `n` too, and `n == 0` is a [`reset`](Self::reset); any other `n` the rings no
    /// longer hold is
    /// [`Error::RollbackUnavailable`] (typed, so a speculative engine can fall back without matching
    /// message text) and leaves the cache untouched. `n` outside `0..=offset()` is [`Error::Msg`].
    pub fn rollback_to(&mut self, n: i32) -> Result<()> {
        let cur = self.offset();
        if n < 0 || n > cur {
            return Err(Error::Msg(format!(
                "Qwen35Cache: cannot roll back to {n} with {cur} positions cached"
            )));
        }
        // A forward that failed part-way advanced the layers before the one that failed, and
        // `offset` is the first attention layer's.
        let level =
            |l: &Qwen35LayerCache| !matches!(l, Qwen35LayerCache::Delta(c) if c.offset() != n);
        let rank1_level = self
            .tp_rank1
            .as_deref()
            .is_none_or(|r| r.offset() == n && r.layers.iter().all(level));
        if n == cur && self.layers.iter().all(level) && rank1_level {
            return Ok(());
        }
        if n == 0 {
            self.reset();
            return Ok(());
        }
        // Every linear layer advances in lockstep, so one refusal means all refuse: check before
        // touching anything.
        for l in &self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                if !c.can_rollback_to(n) {
                    return Err(Error::RollbackUnavailable {
                        n,
                        have: c.restorable(),
                    });
                }
            }
        }
        if let Some(qwen4) = &self.qwen4 {
            if !qwen4.can_rollback_to(n as usize) {
                return Err(Error::RollbackUnavailable {
                    n,
                    have: Vec::new(),
                });
            }
        }
        if let Some(rank1) = &self.tp_rank1 {
            for l in &rank1.layers {
                if let Qwen35LayerCache::Delta(c) = l {
                    if !c.can_rollback_to(n) {
                        return Err(Error::RollbackUnavailable {
                            n,
                            have: c.restorable(),
                        });
                    }
                }
            }
            if let Some(qwen4) = &rank1.qwen4 {
                if !qwen4.can_rollback_to(n as usize) {
                    return Err(Error::RollbackUnavailable {
                        n,
                        have: Vec::new(),
                    });
                }
            }
        }
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.rollback_to(n)?,
                Qwen35LayerCache::Attn(a) => a.truncate(n)?,
                Qwen35LayerCache::StaticAttn(s) => s.truncate(n)?,
            }
        }
        if let Some(paged) = &mut self.paged_kv {
            use crate::primitives::kv_cache::KvCache as _;
            paged.truncate(n)?;
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.rollback_to(n as usize)?;
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.rollback_to(n)?;
        }
        Ok(())
    }

    /// Logical bytes referenced by the live state and by the checkpoint slots (see
    /// [`CacheMemory`] for what is and is not counted). A static cache's attention layers count
    /// their **full preallocation**, and so does every checkpoint ring (one slot live, the rest
    /// checkpoints) — that is what the request holds from its first step.
    pub fn memory(&self) -> CacheMemory {
        let (live_bytes, checkpoint_bytes) =
            self.layers
                .iter()
                .fold((0usize, 0usize), |(live, checkpoint), l| match l {
                    Qwen35LayerCache::Delta(c) => {
                        let (l, c) = c.memory_bytes();
                        (live.saturating_add(l), checkpoint.saturating_add(c))
                    }
                    Qwen35LayerCache::Attn(a) => (live.saturating_add(a.bytes()), checkpoint),
                    Qwen35LayerCache::StaticAttn(s) => (live.saturating_add(s.bytes()), checkpoint),
                });
        let live_bytes = live_bytes
            .saturating_add(
                self.paged_kv
                    .as_ref()
                    .map_or(0, PagedKvCache::reserved_bytes),
            )
            .saturating_add(
                self.tree_workspace
                    .as_ref()
                    .map_or(0, TreeGraphWorkspace::bytes),
            )
            .saturating_add(self.qwen4.as_ref().map_or(0, qwen4::State::bytes));
        let rank1_mem = self
            .tp_rank1
            .as_deref()
            .map(Self::memory)
            .unwrap_or(CacheMemory {
                live_bytes: 0,
                checkpoint_bytes: 0,
            });
        CacheMemory {
            live_bytes: live_bytes.saturating_add(rank1_mem.live_bytes),
            checkpoint_bytes: checkpoint_bytes.saturating_add(rank1_mem.checkpoint_bytes),
        }
    }
}

/// A [`Qwen35Cache`]'s state after its first `len` positions, held by the cross-turn prefix cache
/// (story sc-24437): every full-attention layer's KV `[1, heads, len, dim]` and every linear
/// layer's conv tail and recurrent state — **copies**, so the live cache's in-place writes (the
/// static KV buffers, the checkpoint ring) can never reach it.
#[derive(Clone, Debug)]
pub struct Qwen35PrefixState {
    owner: std::sync::Arc<[usize]>,
    layers: Vec<Qwen35PrefixLayer>,
    qwen4: Option<std::sync::Arc<qwen4::State>>,
    tp_rank1: Option<Box<Qwen35PrefixState>>,
    len: usize,
}

#[derive(Clone, Debug)]
enum Qwen35PrefixLayer {
    Attn(Option<(Tensor, Tensor)>),
    Delta(Option<(Tensor, Tensor)>),
}

impl Qwen35PrefixState {
    /// Dummy prefix state covering `len` positions for non-inference prefix-checkpoint tests.
    #[cfg(test)]
    pub(crate) fn dummy_for_test(len: usize) -> Self {
        let t = Tensor::ones((1, 1, len, 2), DType::F32, &Device::Cpu).unwrap();
        Self {
            owner: std::sync::Arc::new([0]),
            layers: vec![Qwen35PrefixLayer::Attn(Some((t.clone(), t)))],
            qwen4: None,
            tp_rank1: None,
            len,
        }
    }

    /// The positions the state covers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the state covers no position.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every held tensor on the host, in layer order (`(K, V)` or `(conv, ssm)` per layer).
    #[cfg(test)]
    pub(crate) fn host_tensors(&self) -> Vec<Vec<f32>> {
        self.layers
            .iter()
            .flat_map(|l| match l {
                Qwen35PrefixLayer::Attn(Some((a, b))) | Qwen35PrefixLayer::Delta(Some((a, b))) => {
                    vec![a.clone(), b.clone()]
                }
                _ => Vec::new(),
            })
            .map(|t| {
                t.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            })
            .collect()
    }

    /// Bytes the held tensors occupy.
    pub fn bytes(&self) -> usize {
        let qwen4 = self.qwen4.as_deref().map_or(0, qwen4::State::bytes);
        self.layers
            .iter()
            .fold(qwen4, |acc, l| {
                let (Qwen35PrefixLayer::Attn(Some((a, b)))
                | Qwen35PrefixLayer::Delta(Some((a, b)))) = l
                else {
                    return acc;
                };
                acc.saturating_add(tensor_bytes(a))
                    .saturating_add(tensor_bytes(b))
            })
            .saturating_add(self.tp_rank1.as_deref().map_or(0, Self::bytes))
    }
}

impl Qwen35Cache {
    /// Copy the cache's whole state — it must hold exactly the positions a later request resumes
    /// at, because a recurrent state exists only at the position it was taken (story sc-24437).
    pub fn prefix_snapshot(&self) -> Result<Qwen35PrefixState> {
        self.prefix_snapshot_at(self.offset().max(0) as usize)
    }

    /// Ask the next prefill forward to capture every linear layer's state after `position` — a
    /// boundary strictly inside that prefill — so [`prefix_snapshot_at`](Self::prefix_snapshot_at)
    /// can copy the cache as it was there without splitting the prefill into two forwards
    /// (sc-24446).
    pub fn capture_boundary(&mut self, position: i32) {
        self.capture_boundaries(&[position]);
    }

    /// Ask the next prefill forward to capture every linear layer's state at all boundaries in
    /// `positions` strictly inside that prefill (SW-F356).
    pub fn capture_boundaries(&mut self, positions: &[i32]) {
        // A Qwen4 decoder runs its prefill in pieces, which are several forwards to its layers.
        let pieces = self.qwen4.is_some();
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) if pieces => c.capture_across(positions),
                Qwen35LayerCache::Delta(c) => c.capture_at_many(positions),
                _ => {}
            }
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.capture(positions);
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.capture_boundaries(positions);
        }
    }

    /// Drop every linear layer's pending [`capture_boundary`](Self::capture_boundary) — after a
    /// forward that failed part-way, whose later layers never consumed it.
    pub fn clear_boundary_capture(&mut self) {
        for l in &mut self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                c.clear_capture();
            }
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.clear_capture();
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.clear_boundary_capture();
        }
    }

    /// [`prefix_snapshot`](Self::prefix_snapshot) of the cache's first `len` positions: at the
    /// cache length, its live state; before it, the attention KV narrowed to `len` (causal: no
    /// later position wrote it) and the linear states the last prefill captured at `len`
    /// ([`capture_boundary`](Self::capture_boundary)) — the state a prefill that stopped at `len`
    /// would have left. A linear layer holding no state at `len` is an error.
    pub fn prefix_snapshot_at(&self, len: usize) -> Result<Qwen35PrefixState> {
        if self.paged_kv.is_some() {
            return Err(Error::Unsupported(
                "Qwen35Cache: paged continuous cache cannot snapshot prefix".into(),
            ));
        }
        let offset = self.offset().max(0) as usize;
        if len > offset {
            return Err(Error::Msg(format!(
                "Qwen35Cache: no snapshot at {len} past the cache length {offset}"
            )));
        }
        let position = len as i32;
        let copy_kv = |k: &Tensor, v: &Tensor| -> Result<(Tensor, Tensor)> {
            // Compact copies of exactly `len` positions: `Tensor::copy` would keep the view's
            // layout over a clone of the whole static buffer — the cache's full capacity, pinned
            // by an entry charged for `len` positions.
            Ok((
                k.narrow(2, 0, len)?.force_contiguous()?,
                v.narrow(2, 0, len)?.force_contiguous()?,
            ))
        };
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(match l {
                    Qwen35LayerCache::Delta(c) if len < offset => {
                        let (conv, ssm) = c.captured(position).ok_or_else(|| {
                            Error::Msg(format!(
                                "Qwen35Cache: no recurrent state captured at {len} (the cache is \
                                 at {offset})"
                            ))
                        })?;
                        // Already compact copies the cache owns: shared, never written.
                        Qwen35PrefixLayer::Delta(Some((conv.clone(), ssm.clone())))
                    }
                    Qwen35LayerCache::Delta(c) => {
                        Qwen35PrefixLayer::Delta(match (c.conv_state(), c.ssm_state()) {
                            // Compact copies: the live state may be a slot view of the
                            // checkpoint ring, which `copy` would clone whole.
                            (Some(conv), Some(ssm)) => {
                                Some((conv.force_contiguous()?, ssm.force_contiguous()?))
                            }
                            _ => None,
                        })
                    }
                    Qwen35LayerCache::Attn(a) => Qwen35PrefixLayer::Attn(
                        a.kv.as_ref().map(|(k, v)| copy_kv(k, v)).transpose()?,
                    ),
                    Qwen35LayerCache::StaticAttn(s) => {
                        let (k, v) = s.views(0)?;
                        Qwen35PrefixLayer::Attn(Some(copy_kv(&k, &v)?))
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Qwen35PrefixState {
            owner: self.owner.clone(),
            layers,
            qwen4: self
                .qwen4
                .as_ref()
                .map(|q| q.at(len).map(std::sync::Arc::new))
                .transpose()?,
            tp_rank1: self
                .tp_rank1
                .as_deref()
                .map(|r1| r1.prefix_snapshot_at(len))
                .transpose()?
                .map(Box::new),
            len,
        })
    }

    /// Seed an **empty** cache with `state`, positioning it at `state.len()`: the attention KV is
    /// written at positions `0..len` (into a static layer's buffers, or held by a growing one,
    /// which never writes in place), and each linear layer takes the stored conv tail and
    /// recurrent state as its live state at `len` — through its checkpoint ring when it keeps
    /// one, so `len` is the ring's oldest restorable position and a verify step's rollback never
    /// reaches below it. The stored tensors are never written.
    pub fn restore_prefix(&mut self, state: &Qwen35PrefixState) -> Result<()> {
        if self.paged_kv.is_some() {
            return Err(Error::Unsupported(
                "Qwen35Cache: paged continuous cache cannot restore prefix".into(),
            ));
        }
        if !std::sync::Arc::ptr_eq(&state.owner, &self.owner) {
            return Err(Error::Config(
                "Qwen35Cache: prefix state belongs to another decoder".into(),
            ));
        }
        if self.offset() != 0 {
            return Err(Error::Msg(format!(
                "Qwen35Cache: a prefix restores into an empty cache, not one at {}",
                self.offset()
            )));
        }
        if state.layers.len() != self.layers.len() {
            return Err(Error::Msg(format!(
                "Qwen35Cache: a {}-layer prefix state for a {}-layer cache",
                state.layers.len(),
                self.layers.len()
            )));
        }
        let len = i32::try_from(state.len)
            .map_err(|_| Error::Msg("Qwen35Cache: prefix length overflow".into()))?;
        let compatible =
            self.layers
                .iter()
                .zip(&state.layers)
                .all(|(slot, stored)| match (slot, stored) {
                    (Qwen35LayerCache::Delta(_), Qwen35PrefixLayer::Delta(state)) => {
                        len == 0 || state.is_some()
                    }
                    (
                        Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_),
                        Qwen35PrefixLayer::Attn(state),
                    ) => len == 0 || state.is_some(),
                    _ => false,
                })
                && self.qwen4.is_some() == state.qwen4.is_some()
                && self.tp_rank1.is_some() == state.tp_rank1.is_some();
        if !compatible {
            return Err(Error::Config(
                "Qwen35Cache: prefix layer schedule or state differs from the cache".into(),
            ));
        }
        for (slot, stored) in self.layers.iter_mut().zip(&state.layers) {
            match (slot, stored) {
                (Qwen35LayerCache::Delta(c), Qwen35PrefixLayer::Delta(Some((conv, ssm)))) => {
                    c.update(conv.clone(), ssm.clone(), len)?
                }
                (Qwen35LayerCache::Attn(a), Qwen35PrefixLayer::Attn(Some((k, v)))) => {
                    a.kv = Some((k.clone(), v.clone()))
                }
                (Qwen35LayerCache::StaticAttn(s), Qwen35PrefixLayer::Attn(Some((k, v)))) => {
                    s.update(0, k, v)?;
                }
                (Qwen35LayerCache::Delta(_), Qwen35PrefixLayer::Delta(None))
                | (
                    Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_),
                    Qwen35PrefixLayer::Attn(None),
                ) if len == 0 => {}
                _ => {
                    self.reset();
                    return Err(Error::Msg(
                        "Qwen35Cache: the prefix state's layer schedule does not match the cache"
                            .into(),
                    ));
                }
            }
        }
        if let (Some(live), Some(stored)) = (&mut self.qwen4, &state.qwen4) {
            live.restore(stored)?;
        }
        if let (Some(live), Some(stored)) = (&mut self.tp_rank1, &state.tp_rank1) {
            live.restore_prefix(stored)?;
        }
        Ok(())
    }
}

impl DecodeCache for Qwen35Cache {
    fn len(&self) -> i32 {
        self.offset()
    }

    /// Every layer kind keeps a branch: the attention KV by gather, the DeltaNet layers from the
    /// tree forward's per-row states (feature SW-F328).
    fn tree_unsupported(&self) -> Option<&'static str> {
        self.qwen4.as_ref().map(|_| QWEN4_TREE_UNSUPPORTED)
    }

    fn commit_tree(&mut self, base: i32, path: &[usize]) -> Result<()> {
        Qwen35Cache::commit_tree(self, base, path)
    }

    fn abort_tree(&mut self, base: i32) -> Result<()> {
        Qwen35Cache::abort_tree(self, base)
    }

    fn tree_bytes(&self) -> usize {
        Qwen35Cache::tree_bytes(self)
    }

    fn rollback_to(&mut self, n: i32) -> Result<()> {
        Qwen35Cache::rollback_to(self, n)
    }

    fn check_step_capacity(&self, tokens: usize) -> Result<()> {
        self.begin_forward(tokens)
    }

    fn can_take_back(&self, n: usize) -> bool {
        let recurrent = |l: &Qwen35LayerCache| matches!(l, Qwen35LayerCache::Delta(_));
        n <= self.max_checkpoints || !self.layers.iter().any(recurrent)
    }

    fn reset(&mut self) {
        Qwen35Cache::reset(self)
    }

    fn retain_checkpoints(&mut self, n: usize) -> Result<()> {
        if n > self.max_checkpoints {
            self.set_max_checkpoints(n)?;
        }
        Ok(())
    }

    fn memory(&self) -> CacheMemory {
        Qwen35Cache::memory(self)
    }

    fn kv_kind(&self) -> KvCacheKind {
        Qwen35Cache::kv_kind(self)
    }

    /// A CUDA-graph replay (stories sc-24134, sc-24441) needs every state tensor at a stable
    /// address and every per-step position on the device. The
    /// static KV buffers are, and so is a linear layer's recurrent state once it keeps the
    /// per-token checkpoint ring (sc-24131): the live state is a view of the newest preallocated
    /// ring slot, written in place, so a recorded step leaves no allocation alive past it (the
    /// census of a warmed hybrid step on the engine's cache reads `escaped=0`; the S1 cache,
    /// which replaced both states of every linear layer per step, read `escaped=96` on the 27B).
    /// A ring-less linear layer — the reference caches ([`REFERENCE_MAX_CHECKPOINTS`]) — still
    /// replaces its state per step and says `deltanet_state_unstable`; a growing `AttnKv` cache
    /// says `growing_kv`. The positions are device data only on a cache built with device
    /// positions ([`Qwen35Model::set_device_positions`], the CUDA default): the static KV write
    /// offset, the attention length, the RoPE positions and the ring slots are staged there;
    /// without them they are Rust-side scalars (`positions_host_scalar`).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        if self.paged_kv.is_some() {
            return Err("paged_kv");
        }
        for layer in &self.layers {
            match layer {
                Qwen35LayerCache::Delta(c) if c.ring_spec().is_none() => {
                    return Err("deltanet_state_unstable")
                }
                Qwen35LayerCache::Attn(_) => return Err("growing_kv"),
                Qwen35LayerCache::Delta(_) | Qwen35LayerCache::StaticAttn(_) => {}
            }
        }
        if self.positions.is_none() {
            return Err("positions_host_scalar");
        }
        if let Some(rank1) = &self.tp_rank1 {
            rank1.graph_support()?;
        }
        Ok(())
    }

    /// The cache's own address folded with every buffer a captured step reads or writes: each
    /// checkpoint ring, each static attention layer's K/V buffers and the staged
    /// [`DevicePositions`]. A ring reallocated by
    /// [`set_max_checkpoints`](Qwen35Cache::set_max_checkpoints) (a deeper retention mid-request)
    /// or a fresh cache moved into this one's place (a restored prefix) holds different buffers,
    /// so the identity changes and the runner drops its graphs instead of replaying into freed
    /// memory (sc-24441). It changes as well when a Qwen4 sequence outgrows the positions its steps
    /// choose from (`qwen4::Size::up_to`).
    fn graph_identity(&self) -> usize {
        use crate::primitives::decode_cache::fold_graph_identity;
        let mut id = self as *const Self as usize;
        if let Ok(rings) = self.recurrent_ring_addresses() {
            id = fold_graph_identity(id, rings);
        }
        if let Ok(kv) = self.static_kv_addresses() {
            id = fold_graph_identity(id, kv);
        }
        if let Some(Ok(positions)) = self.positions.as_ref().map(DevicePositions::addresses) {
            id = fold_graph_identity(id, [positions]);
        }
        if let Some(Ok(recorded)) = self.qwen4.as_ref().map(qwen4::State::recorded) {
            id = fold_graph_identity(id, recorded.into_iter().map(|part| (part, 0)));
        }
        if let Some(rank1) = &self.tp_rank1 {
            id = fold_graph_identity(id, [(DecodeCache::graph_identity(rank1.as_ref()), 0)]);
        }
        id
    }

    fn tree_graph_identity(&self) -> usize {
        use crate::primitives::decode_cache::fold_graph_identity;
        let mut id = DecodeCache::graph_identity(self);
        if let Some(ws) = &self.tree_workspace {
            if let Ok(addrs) = ws.shared.addresses() {
                id = fold_graph_identity(
                    id,
                    [(addrs[0], addrs[1]), (addrs[2], addrs[3]), (addrs[4], 0)],
                );
            }
            for dws in &ws.delta {
                if let Ok(addrs) = dws.addresses() {
                    id = fold_graph_identity(
                        id,
                        [
                            (addrs[0], addrs[1]),
                            (addrs[2], addrs[3]),
                            (addrs[4], addrs[5]),
                        ],
                    );
                }
            }
        }
        if let Some(rank1) = &self.tp_rank1 {
            id = fold_graph_identity(id, [(DecodeCache::tree_graph_identity(rank1.as_ref()), 0)]);
        }
        id
    }

    /// Stage the next step's start, RoPE positions (offset + delta) and ring slots on the device.
    fn stage_positions(&mut self) -> Result<()> {
        if let Some(p) = &self.positions {
            p.stage(self.offset(), self.rope_delta, self.ring_slots())?;
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.stage_positions()?;
        }
        Ok(())
    }

    /// A replayed `n`-token step's host side (sc-24441): the capacity check, every static
    /// attention layer's length and every linear layer's ring bookkeeping — what the forward
    /// does on the host, with the device work done by the graph.
    fn replay_advance(&mut self, n: usize) -> Result<()> {
        if self.positions.is_none() {
            return Err(Error::Unsupported(
                "Qwen35Cache::replay_advance: only a cache with device positions backs a graph \
                 replay"
                    .into(),
            ));
        }
        self.begin_forward(n)?;
        // Every layer's bookkeeping is checked before any moves: a linear layer that cannot
        // replay (no live state) refuses before an attention layer has advanced.
        for l in &self.layers {
            if let Qwen35LayerCache::Delta(c) = l {
                if c.offset() == 0 || c.ssm_state().is_none() {
                    return Err(Error::Msg(
                        "Qwen35Cache::replay_advance: no live recurrent state to replay from"
                            .into(),
                    ));
                }
            }
        }
        if let Some(qwen4) = &mut self.qwen4 {
            qwen4.advance(n)?;
        }
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.replay_advance(n)?,
                Qwen35LayerCache::StaticAttn(s) => s.advance(n)?,
                Qwen35LayerCache::Attn(_) => {
                    return Err(Error::Msg(
                        "Qwen35Cache::replay_advance: a growing KV slot cannot replay".into(),
                    ))
                }
            }
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.replay_advance(n)?;
        }
        Ok(())
    }
}

impl Qwen35Cache {
    /// Keep the tree branch `path` (rows from the anchor, `path[0] == 0`) of the tree forward that
    /// started at position `base` (feature SW-F328): every attention layer gathers the branch's
    /// rows and writes them back at `base` (in place on a static slot), every DeltaNet layer
    /// commits the branch's per-row conv tails and recurrent states as one-token steps — the
    /// cache a linear decode of the branch would have left.
    pub fn commit_tree(&mut self, base: i32, path: &[usize]) -> Result<()> {
        if self.paged_kv.is_some() {
            return Err(Error::Unsupported(
                "Qwen35Cache: paged cache does not support tree verify".into(),
            ));
        }
        // The attention layers hold every tree row (a schedule without one has no rows to check).
        let len = self
            .layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Attn(a) => Some(a.offset()),
                Qwen35LayerCache::StaticAttn(s) => Some(s.offset()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .unwrap_or(i32::MAX);
        let rows = crate::primitives::step_kv_cache::tree_branch_rows(base, path, len)?;
        let gather = |k: &Tensor, v: &Tensor| {
            crate::primitives::step_kv_cache::gather_tree_branch(k, v, base, &rows)
        };
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => c.commit_tree(path)?,
                Qwen35LayerCache::Attn(a) => {
                    let Some((k, v)) = a.kv.as_ref() else {
                        return Err(Error::Msg("Qwen35Cache::commit_tree: no tree rows".into()));
                    };
                    let (k, v) = gather(k, v)?;
                    a.truncate(base)?;
                    a.update(&k, &v)?;
                }
                Qwen35LayerCache::StaticAttn(s) => {
                    let (k, v) = s.views(0)?;
                    let (k, v) = gather(&k, &v)?;
                    s.truncate(base)?;
                    s.update(0, &k, &v)?;
                }
            }
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.commit_tree(base, path)?;
        }
        Ok(())
    }

    /// Undo a tree forward that started at position `base`, keeping nothing of it (a failed
    /// forward or decision, a cancel; feature SW-F328): the attention KV truncates back to `base`
    /// and the DeltaNet layers drop their per-row states, their live state and ring untouched.
    pub fn abort_tree(&mut self, base: i32) -> Result<()> {
        if self.paged_kv.is_some() {
            return Err(Error::Unsupported(
                "Qwen35Cache: paged cache does not support tree verify".into(),
            ));
        }
        for l in &mut self.layers {
            match l {
                Qwen35LayerCache::Delta(c) => {
                    c.abort_tree();
                    // A commit that failed part-way may have advanced this layer already.
                    if c.offset() > base {
                        c.rollback_to(base)?;
                    }
                }
                Qwen35LayerCache::Attn(a) => a.truncate(base.min(a.offset()))?,
                Qwen35LayerCache::StaticAttn(s) => s.truncate(base.min(s.offset()))?,
            }
        }
        if let Some(rank1) = &mut self.tp_rank1 {
            rank1.abort_tree(base)?;
        }
        Ok(())
    }

    /// Bytes a pending tree forward's per-row recurrent states and conv inputs hold.
    pub fn tree_bytes(&self) -> usize {
        self.layers
            .iter()
            .fold(0usize, |acc, l| match l {
                Qwen35LayerCache::Delta(c) => acc.saturating_add(c.tree_bytes()),
                Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => acc,
            })
            .saturating_add(self.tp_rank1.as_deref().map_or(0, Self::tree_bytes))
    }
}

enum StackSource {
    Resident,
    Sequential {
        source: crate::residency::StreamedWeightsSource,
        window_size: usize,
        modelopt: bool,
        prism_loader: Option<crate::prism_checkpoint::PrismMlxLayerLoader>,
    },
    Tp2 {
        group: std::sync::Arc<crate::tp::TpGroup>,
        source: Option<crate::residency::StreamedWeightsSource>,
    },
}

/// Decoder layer residency for [`Qwen35Model`]: either all layers held resident on device,
/// streamed in bounded windows from a re-openable safetensors source (`SW-7428` / `OPT-1`), or
/// sharded across two devices under TP=2 (`SW-7362`).
enum Qwen35Stack {
    Resident(Vec<DecoderLayer>),
    Sequential(Box<Qwen35SequentialStack>),
    Tp2(Box<tp::Qwen35Tp2Stack>),
}

struct Qwen35SequentialStack {
    shard_plan: crate::residency::ShardPlan,
    prefix: String,
    format: Option<ProjectionFormat>,
    modelopt: bool,
    prism: Option<crate::prism_checkpoint::PrismMlxLayerLoader>,
    dtype: DType,
    device: Device,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl Qwen35SequentialStack {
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

    fn build_layer(
        &self,
        view: &mut Weights,
        cfg: &Qwen35Config,
        physical: usize,
    ) -> Result<DecoderLayer> {
        if let Some(loader) = &self.prism {
            let owned = std::mem::replace(
                view,
                Weights::from_map(std::collections::HashMap::new(), self.device.clone()),
            );
            let (mut layer_w, registry) = loader.unpack_layer(physical, owned, &self.device)?;
            return build_decoder_layer(
                &mut WeightsAccess::Consuming(&mut layer_w),
                &self.prefix,
                cfg,
                self.format.as_ref(),
                self.modelopt,
                Some(&registry),
                self.dtype,
                &self.device,
                physical,
            );
        }
        build_decoder_layer(
            &mut WeightsAccess::Consuming(view),
            &self.prefix,
            cfg,
            self.format.as_ref(),
            self.modelopt,
            None,
            self.dtype,
            &self.device,
            physical,
        )
    }
}

impl Qwen35Stack {
    fn is_sequential(&self) -> bool {
        matches!(self, Self::Sequential(_))
    }

    fn is_tp2(&self) -> bool {
        matches!(self, Self::Tp2(_))
    }

    fn run_visits(
        &self,
        visits: &[usize],
        cfg: &Qwen35Config,
        mut body: impl FnMut(usize, usize, &DecoderLayer) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Resident(layers) => {
                for (visit_idx, &physical) in visits.iter().enumerate() {
                    body(visit_idx, physical, &layers[physical])?;
                }
                Ok(())
            }
            Self::Sequential(stream) => {
                let window = stream.window_size();
                let sync = crate::residency::PassSyncGuard::new(&stream.device);
                for (visit_idx, &physical) in visits.iter().enumerate() {
                    let flush_window =
                        (visit_idx + 1) % window == 0 || visit_idx + 1 == visits.len();
                    crate::residency::run_streamed_layer(
                        &stream.shard_plan,
                        &stream.device,
                        physical,
                        stream.observation(),
                        &sync,
                        flush_window,
                        |view| stream.build_layer(view, cfg, physical),
                        |layer| body(visit_idx, physical, layer),
                    )?;
                }
                sync.finish()?;
                stream.observation().record_pass(visits.len());
                Ok(())
            }
            Self::Tp2(_) => Err(Error::Unsupported(
                "Qwen35Stack::run_visits is single-device only; use paired TP=2 execution".into(),
            )),
        }
    }
}

/// Output of [`Qwen35Model::verify_per_seq`]: all-position batched logits `[B, S, vocab]` plus
/// optional MTP hidden rows and/or concatenated block-draft layer taps.
pub(crate) struct PerSeqVerifyOutput {
    pub logits: Tensor,
    pub mtp_hidden: Option<Tensor>,
    pub tapped_hidden: Option<Tensor>,
}

/// A loaded Qwen3.6 (`qwen3_5`) hybrid decoder.
pub struct Qwen35Model {
    /// Physical layer index for each independent cache slot.
    visits: std::sync::Arc<[usize]>,
    embed_tokens: QwenEmbedding,
    stack: Qwen35Stack,
    /// The final RMS norm; `None` for Qwen4, whose decoder pass ends in its own mix instead.
    norm: Option<Tensor>,
    qwen4: Option<qwen4::Decoder>,
    lm_head: Option<std::sync::Arc<Projection>>,
    rope: Rope,
    cfg: Qwen35Config,
    eps: f64,
    dtype: DType,
    device: Device,
    quantized: bool,
    /// Restore and verify Qwen4 release-tier states with the same row width as ordinary decode.
    exact_qwen4_rows: bool,
    /// Which KV cache [`StepModel::new_cache_for`] builds (story sc-24132): the static cache by
    /// default; [`KvCacheKind::Growing`] selects the reference `AttnKv` slots for parity runs.
    step_kv_cache: KvCacheKind,
    /// How the growing `AttnKv` slots attend (story sc-24132): [`AttnFormulation::Gqa`] by default
    /// (the same arithmetic as the static cache); [`AttnFormulation::Expanded`] is the pre-S4
    /// `repeat_kv` + `sdpa` arithmetic, selectable for comparison rows only.
    attn_formulation: AttnFormulation,
    /// [`Qwen35Model::rope`] with its inverse frequencies on the device, for the step's RoPE
    /// tables on the device-positions path (sc-24441).
    device_rope: DeviceRope,
    /// Whether a static cache stages its positions on the device (sc-24441; see
    /// [`Qwen35Model::set_device_positions`]): built from the process default
    /// ([`device_positions_default`](crate::primitives::device_positions_default)) — on CUDA, off
    /// on the CPU.
    device_positions: bool,
    /// Whether this model was built from a Prism checkpoint (any projection, embedding or head
    /// read from a Prism registry) — MLX's `is_prism`, which a DSpine draft refuses whatever the
    /// head ended up as (SW-7197).
    prism: bool,
    /// The LM head's row access for a block draft's candidate scoring (SW-7197), built on first
    /// use ([`Qwen35Model::head_rows`]).
    head_rows: std::sync::OnceLock<crate::primitives::head_rows::HeadRows>,
}

/// The FFN of the decoder or MTP predictor layer whose tensors live under `lp` (the layer prefix
/// with its trailing dot: `model.language_model.layers.3.`, `mtp.layers.0.`): a dense SwiGLU (27B)
/// or the crate's shared sparse-MoE block (35B-A3B). The body and the MTP head share it, so a
/// predictor layer takes exactly the body's FFN choice and expert layout (sc-24438). `proj_q` is
/// the loader's keyed projection reader (Prism, stored GGML blocks, or dense in `format`).
///
/// MoE experts come in two checkpoint layouts. The fused one (Qwen3.6) stacks them:
/// `experts.gate_up_proj` `[E, 2·moe_inter, hidden]` (gate rows ‖ up rows, matching the reference
/// `linear(x, gate_up_proj[e]).chunk(2, -1)`) and `experts.down_proj` `[E, hidden, moe_inter]`,
/// un-fused here into per-expert SwiGLUs. The per-expert one (the bf16 Qwen3.5 release) stores
/// each expert's `experts.{e}.{gate,up,down}_proj.weight`, read as keyed projections.
fn build_ffn(
    ctx: HorizLoadCtx<'_>,
    lp: &str,
    proj_q: &dyn Fn(String) -> Result<Projection>,
    allow_horiz_dense: bool,
) -> Result<Ffn> {
    let HorizLoadCtx {
        w,
        cfg,
        dtype,
        base_format: format,
        device,
        consumed,
        ..
    } = ctx;
    let lp = |s: &str| format!("{lp}{s}");
    // Dense experts are copied into stacks, and the experts are most of a checkpoint: their sources
    // go with their layer, or a load holds nearly the whole model twice.
    let consume = |key: String| {
        if let Some(consumed) = consumed {
            consumed.borrow_mut().push(key);
        }
    };
    let Some(moe) = &cfg.moe else {
        let gate_key = lp("mlp.gate_proj.weight");
        let up_key = lp("mlp.up_proj.weight");
        let gate_up = if allow_horiz_dense {
            let inter = cfg.intermediate_size as usize;
            HorizGroup::keyed(
                ctx,
                [
                    HorizPart {
                        key: &gate_key,
                        width: inter,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &up_key,
                        width: inter,
                        quantized_slot: true,
                    },
                ],
            )?
        } else {
            HorizGroup::from_separate([proj_q(gate_key)?, proj_q(up_key)?])
        };
        return Ok(Ffn::Dense(Mlp {
            gate_up,
            down: proj_q(lp("mlp.down_proj.weight"))?,
        }));
    };
    let mut experts = Vec::with_capacity(moe.num_experts as usize);
    if w.contains(&lp("mlp.experts.0.gate_proj.weight")) {
        let part = |p: &str| -> Result<Vec<Projection>> {
            let keys: Vec<String> = (0..moe.num_experts)
                .map(|e| lp(&format!("mlp.experts.{e}.{p}_proj.weight")))
                .collect();
            let blocks = keys
                .iter()
                .map(|key| Ok(w.plain(key)?.filter(|t| is_ggml_block_tensor(t))))
                .collect::<Result<Option<Vec<_>>>>()?;
            // Blocks of one shape are one matrix, as a fused stack is.
            if let Some(blocks) = blocks.filter(|b| b.iter().all(|t| t.dims() == b[0].dims())) {
                return Projection::load_stored_block_parts(
                    &keys[0],
                    &Tensor::cat(&blocks, 0)?,
                    keys.len(),
                    cfg.tensor_format(&keys[0], format).as_ref(),
                    device,
                );
            }
            keys.into_iter()
                .map(|key| {
                    consume(key.clone());
                    proj_q(key)
                })
                .collect()
        };
        let (gate, up, down) = (part("gate")?, part("up")?, part("down")?);
        for ((gate, up), down) in gate.into_iter().zip(up).zip(down) {
            experts.push(SwiGlu { gate, up, down });
        }
    } else {
        let ne = moe.num_experts as usize;
        let mi = moe.moe_intermediate_size as usize;
        let hidden = cfg.hidden_size as usize;
        let gate_up_key = lp("mlp.experts.gate_up_proj");
        let down_key = lp("mlp.experts.down_proj");
        debug_assert_priced(&gate_up_key, format);
        debug_assert_priced(&down_key, format);
        let gate_up = stacked_expert_projections(
            w,
            &gate_up_key,
            dtype,
            device,
            format,
            crate::primitives::projection::QuantizedMode::Matmul,
            [ne, 2 * mi, hidden],
            2,
        )?;
        let down = stacked_expert_projections(
            w,
            &down_key,
            dtype,
            device,
            format,
            crate::primitives::projection::QuantizedMode::Matmul,
            [ne, hidden, mi],
            1,
        )?;
        consume(gate_up_key);
        consume(down_key);
        experts.extend(assemble_stacked_experts(gate_up, down));
    }
    let moe = SparseMoe::from_projections(
        w.linear(&lp("mlp.gate.weight"), dtype, None)?,
        dtype,
        experts,
        SwiGlu {
            gate: proj_q(lp("mlp.shared_expert.gate_proj.weight"))?,
            up: proj_q(lp("mlp.shared_expert.up_proj.weight"))?,
            down: proj_q(lp("mlp.shared_expert.down_proj.weight"))?,
        },
        Some(w.linear(&lp("mlp.shared_expert_gate.weight"), dtype, None)?),
        MoeRouting {
            experts_per_tok: moe.experts_per_tok,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        },
    )?
    .with_round_once(cfg.round_once());
    Ok(Ffn::Moe(moe))
}

/// Slice each expert's contiguous `[out, in]` rows before materializing its projections.
///
/// Handles checkpoint-encoded native slices, stored GGML block stacks (without dequantizing),
/// MLX-affine rank-3 triples (`weight` + `.scales` + `.biases`), and dense `[experts, full_rows,
/// cols]` stacks quantized under `format`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stacked_expert_projections(
    w: &Weights,
    key: &str,
    dtype: DType,
    device: &Device,
    format: Option<&ProjectionFormat>,
    quant_mode: crate::primitives::projection::QuantizedMode,
    shape: [usize; 3],
    parts: usize,
) -> Result<Vec<Projection>> {
    use crate::primitives::projection::QuantizedMode;
    use crate::primitives::quant::is_ggml_block_tensor;

    let [experts, full_rows, cols] = shape;
    let rows = full_rows / parts;
    let mut projections = Vec::with_capacity(experts * parts);
    let encoded = w.encoded_device(key).is_some();
    if encoded {
        if w.shape(key) != Some(shape.as_slice()) {
            return Err(Error::Config(format!(
                "expert stack `{key}` has shape {:?}, expected {shape:?}",
                w.shape(key)
            )));
        }
        if let Some(first) = w.native_projection_slice(key, dtype, device, 0, rows, cols)? {
            projections.push(first);
            for index in 1..experts * parts {
                let projection = w
                    .native_projection_slice(key, dtype, device, index * rows, rows, cols)?
                    .ok_or_else(|| {
                        Error::Config(format!("inconsistent native slice in expert stack {key}"))
                    })?;
                projections.push(projection);
            }
            return Ok(projections);
        }
    }
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    let scales_key = format!("{stem}.scales");
    if w.contains(&scales_key) {
        if matches!(format, Some(ProjectionFormat::Nvfp4(_))) {
            return Err(Error::Unsupported(format!(
                "nvfp4: packed expert stack `{stem}` is an MLX affine triple; NVFP4 projections \
                 are quantized from a dense snapshot"
            )));
        }
        let weight_key = format!("{stem}.weight");
        let raw = if w.contains(&weight_key) {
            w.require(&weight_key)?
        } else {
            w.require(key)?
        };
        let scales = w.require(&scales_key)?;
        let biases = w.require(&format!("{stem}.biases"))?;
        for expert in 0..experts {
            let w_e = raw.get(expert)?;
            let s_e = scales.get(expert)?;
            let b_e = biases.get(expert)?;
            for part in 0..parts {
                let w_p = w_e.narrow(0, part * rows, rows)?.contiguous()?;
                let s_p = s_e.narrow(0, part * rows, rows)?.contiguous()?;
                let b_p = b_e.narrow(0, part * rows, rows)?.contiguous()?;
                let proj = if quant_mode == QuantizedMode::Dequant {
                    Projection::load_mlx_packed(
                        &w_p,
                        &s_p,
                        &b_p,
                        None,
                        format.and_then(ProjectionFormat::ggml),
                        Some(cols),
                        device,
                    )?
                } else {
                    let quant = match format {
                        Some(ProjectionFormat::Ggml(q)) => *q,
                        Some(ProjectionFormat::Nvfp4(_)) => unreachable!("checked above"),
                        None => {
                            return Err(Error::Config(format!(
                                "packed expert stack `{stem}` has affine sidecars but the model \
                                 config has no quantization block"
                            )));
                        }
                    };
                    Projection::load_mlx_affine_q8(&w_p, &s_p, &b_p, None, quant, device)?
                };
                projections.push(proj);
            }
        }
        return Ok(projections);
    }
    let raw = if let Some(t) = w.encoded_dense(key, dtype, Some(device))? {
        t
    } else {
        w.require(key)?.clone()
    };
    if is_ggml_block_tensor(&raw) {
        let (blocks, bytes) = (raw.dim(2)?, raw.dim(3)?);
        let matrix = raw.reshape((experts * full_rows, blocks, bytes))?;
        let mode_fmt = (quant_mode == QuantizedMode::Dequant)
            .then(|| format.and_then(ProjectionFormat::ggml))
            .flatten()
            .map(|q| ProjectionFormat::Ggml(q.with_dequantized_forward()));
        return Projection::load_stored_block_parts(
            key,
            &matrix,
            experts * parts,
            mode_fmt.as_ref().or(format),
            device,
        );
    }
    let stack = raw.to_device(device)?.to_dtype(dtype)?;
    if stack.dims() != [experts, full_rows, cols] {
        return Err(Error::Config(format!(
            "expert stack `{key}` has shape {:?}, expected [{experts}, {full_rows}, {cols}]",
            stack.dims()
        )));
    }
    let deq_fmt = (quant_mode == QuantizedMode::Dequant && !encoded)
        .then(|| format.and_then(ProjectionFormat::ggml))
        .flatten()
        .map(|q| ProjectionFormat::Ggml(q.with_dequantized_forward()));
    let eff_format = if encoded {
        None
    } else {
        deq_fmt.as_ref().or(format)
    };
    for expert in 0..experts {
        let block = stack.narrow(0, expert, 1)?.squeeze(0)?;
        for part in 0..parts {
            let slice = block.narrow(0, part * rows, rows)?;
            projections.push(Projection::load_eligible(
                slice.contiguous()?,
                None,
                eff_format,
            )?);
        }
    }
    Ok(projections)
}

/// Assemble paired `gate_up` (`2 * experts` interleaved `[gate_0, up_0, ...]`) and `down`
/// (`experts`) projections into [`SwiGlu`](crate::primitives::moe::SwiGlu) blocks.
pub(crate) fn assemble_stacked_experts(
    gate_up: Vec<Projection>,
    down: Vec<Projection>,
) -> Vec<SwiGlu> {
    let mut gate_up = gate_up.into_iter();
    let mut experts = Vec::with_capacity(down.len());
    for down in down {
        experts.push(SwiGlu {
            gate: gate_up.next().expect("two projections per expert"),
            up: gate_up.next().expect("two projections per expert"),
            down,
        });
    }
    experts
}

/// The checkpoint-native Qwen3.8 multi-token predictor.
///
/// This is an auxiliary draft model only: the target decoder never consults it during ordinary
/// autoregressive inference. Qwen3.8 shares the target token embedding and LM head, then applies
/// `fc([RMS(embed(next_token)), RMS(previous_hidden)])`, one full-attention decoder layer, a final
/// RMS norm, and the shared head. vLLM cycles the published layer when more drafts are requested
/// than the checkpoint's layer count, so `step_idx` selects `layers[step_idx % layers.len()]`.
pub struct Qwen35Mtp {
    embed_tokens: QwenEmbedding,
    lm_head: std::sync::Arc<Projection>,
    fusion: MtpFusion,
    layers: Vec<DecoderLayer>,
    rope: Rope,
    mrope_section: [usize; 3],
    eps: f64,
    dtype: DType,
    device: Device,
    vocab_size: usize,
    /// The predictor layers' attention formulation (copied from the target at construction; see
    /// [`Qwen35Model::set_attn_formulation`]).
    attn_formulation: AttnFormulation,
}

/// What an MTP head does in front of its layer and after it.
enum MtpFusion {
    Joined {
        pre_fc_norm_embedding: Tensor,
        pre_fc_norm_hidden: Tensor,
        fc: Projection,
        norm: Tensor,
    },
    /// A Qwen4 head, over the target's residual streams.
    Streams(Box<qwen4::Head>),
}

/// Persistent full-attention state for each published MTP layer.
#[derive(Clone, Debug)]
pub struct Qwen35MtpCache {
    layers: Vec<AttnKv>,
    /// The index of a Qwen4 head's layer.
    qwen4: Option<Box<qwen4::HeadState>>,
}

impl Qwen35MtpCache {
    /// Empty MTP cache for non-inference prefix-checkpoint unit tests.
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            layers: Vec::new(),
            qwen4: None,
        }
    }

    /// Clear every MTP layer's speculative attention state.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.kv = None;
        }
        if let Some(qwen4) = &mut self.qwen4 {
            **qwen4 = qwen4::HeadState::default();
        }
    }

    /// Bytes the predictor's state holds (story sc-24437).
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(AttnKv::bytes)
            .chain(self.qwen4.as_deref().map(qwen4::HeadState::bytes))
            .fold(0, usize::saturating_add)
    }

    /// Every layer's keys then values, flattened to f32 (test comparison of two warm-ups).
    #[cfg(test)]
    pub(crate) fn flat_keys(&self) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for (k, v) in self.layers.iter().filter_map(|l| l.kv.as_ref()) {
            for t in [k, v] {
                out.extend(t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?);
            }
        }
        Ok(out)
    }
}

impl Qwen35Mtp {
    /// Bytes of MTP full-attention KV cache per token per sequence slot (`None` on overflow).
    pub(crate) fn kv_per_token_bytes(&self, cfg: &Qwen35Config) -> Option<u64> {
        let layers = u64::try_from(self.layers.len()).ok()?;
        let kv_heads = u64::try_from(cfg.num_kv_heads.max(0)).ok()?;
        let head_dim = u64::try_from(cfg.head_dim.max(0)).ok()?;
        let elem = self.dtype.size_in_bytes() as u64;
        layers
            .checked_mul(2)?
            .checked_mul(kv_heads)?
            .checked_mul(head_dim)?
            .checked_mul(elem)
    }

    /// All tensors the configured MTP head requires: the frozen Qwen3.8 layout (or Qwen4's), whose predictor
    /// layer FFN is the body's — the dense MLP, or for a sparse-MoE config (35B-A3B) the router,
    /// shared expert and routed experts in the snapshot's layout (fused `gate_up_proj` /
    /// `down_proj`, or per-expert `experts.{e}.*` when `per_expert`). A checkpoint is advertised as
    /// MTP capable only when every key is present; a partial auxiliary head is never used.
    pub fn required_keys(cfg: &Qwen35Config, per_expert: bool) -> Vec<String> {
        let num_layers = cfg.mtp_num_hidden_layers;
        let (fusion, residual): (&[&str], &[&str]) = match &cfg.qwen4 {
            None => (
                &[
                    "mtp.fc.weight",
                    "mtp.norm.weight",
                    "mtp.pre_fc_norm_embedding.weight",
                    "mtp.pre_fc_norm_hidden.weight",
                ],
                &["input_layernorm.weight", "post_attention_layernorm.weight"],
            ),
            Some(_) => (&qwen4::Head::KEYS, &qwen4::Head::LAYER_KEYS),
        };
        let mut keys: Vec<String> = fusion.iter().map(|key| key.to_string()).collect();
        for i in 0..num_layers {
            for suffix in residual.iter().chain(&[
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ]) {
                keys.push(format!("mtp.layers.{i}.{suffix}"));
            }
            let mut ffn: Vec<String> = match &cfg.moe {
                None => ["gate_proj", "up_proj", "down_proj"]
                    .map(|p| format!("mlp.{p}.weight"))
                    .into(),
                Some(moe) => {
                    let mut ffn: Vec<String> = [
                        "mlp.gate.weight",
                        "mlp.shared_expert.gate_proj.weight",
                        "mlp.shared_expert.up_proj.weight",
                        "mlp.shared_expert.down_proj.weight",
                        "mlp.shared_expert_gate.weight",
                    ]
                    .map(String::from)
                    .into();
                    if per_expert {
                        for e in 0..moe.num_experts {
                            for p in ["gate_proj", "up_proj", "down_proj"] {
                                ffn.push(format!("mlp.experts.{e}.{p}.weight"));
                            }
                        }
                    } else {
                        ffn.push("mlp.experts.gate_up_proj".into());
                        ffn.push("mlp.experts.down_proj".into());
                    }
                    ffn
                }
            };
            keys.extend(ffn.drain(..).map(|k| format!("mtp.layers.{i}.{k}")));
        }
        keys
    }

    /// Whether the snapshot `w` stores the MTP predictor layer's routed experts per expert
    /// (`experts.{e}.*`, the bf16 Qwen3.5 release) rather than fused.
    fn per_expert_in(w: &Weights) -> bool {
        w.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight")
    }

    /// Whether the complete configured MTP tensor set is present.
    pub fn complete_in(w: &Weights, cfg: &Qwen35Config) -> bool {
        cfg.mtp_num_hidden_layers == 1
            && !cfg.mtp_use_dedicated_embeddings
            && Self::required_keys(cfg, Self::per_expert_in(w))
                .iter()
                .all(|key| w.contains(key))
    }

    /// Load the native MTP predictor, sharing the already loaded target embedding and LM head.
    pub fn from_weights_with(
        w: &Weights,
        target: &Qwen35Model,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_format(w, target, format.as_ref())
    }

    /// The predictor's own resident weights (its `fc`, layers and norms). The token embedding and
    /// LM head are the target's, shared by `Arc`, and are counted by
    /// [`Qwen35Model::weight_census`] only.
    pub fn weight_census(&self) -> WeightCensus {
        let mut census = WeightCensus::default();
        match &self.fusion {
            MtpFusion::Joined {
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                fc,
                norm,
            } => {
                census.projections.record(fc);
                for t in [pre_fc_norm_embedding, pre_fc_norm_hidden, norm] {
                    census.record_tensor(t);
                }
            }
            MtpFusion::Streams(head) => head.record(&mut census),
        }
        for layer in &self.layers {
            layer.record(&mut census);
        }
        census
    }

    /// [`Self::from_weights_with`] for any [`ProjectionFormat`] (NVFP4 included, sc-24135): the
    /// predictor's projections are stored exactly like the target's.
    pub fn from_weights_format(
        w: &Weights,
        target: &Qwen35Model,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        Self::native(w, target, format, None)
    }

    /// Consuming variant of [`Self::from_weights_format`] that drops fused source tensors from `w`
    /// once copied into horizontal groups (SW-7358 load-memory discipline).
    pub(crate) fn from_weights_format_consuming(
        w: &mut Weights,
        target: &Qwen35Model,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        let consumed = std::cell::RefCell::new(Vec::new());
        let out = Self::native(w, target, format, Some(&consumed))?;
        for key in consumed.into_inner() {
            w.remove_tensor(&key);
        }
        w.release_blocks();
        Ok(out)
    }

    /// The target snapshot's own head, whose tensor set must be complete.
    fn native(
        w: &Weights,
        target: &Qwen35Model,
        format: Option<&ProjectionFormat>,
        consumed: Option<&std::cell::RefCell<Vec<String>>>,
    ) -> Result<Self> {
        let cfg = &target.cfg;
        if cfg.mtp_num_hidden_layers != 1 {
            return Err(Error::Config(
                "the native Qwen3.8 MTP layout requires exactly one stored predictor layer".into(),
            ));
        }
        if cfg.mtp_use_dedicated_embeddings {
            return Err(Error::Config(
                "qwen3_5 dedicated MTP embeddings are not represented by the frozen Qwen3.8 layout"
                    .into(),
            ));
        }
        let missing: Vec<String> = Self::required_keys(cfg, Self::per_expert_in(w))
            .into_iter()
            .filter(|key| !w.contains(key))
            .collect();
        if !missing.is_empty() {
            return Err(Error::Msg(format!(
                "qwen3_5 MTP tensor set is incomplete; missing {}",
                missing.join(", ")
            )));
        }

        let modelopt = crate::modelopt::is_modelopt_checkpoint(w);
        let proj_q = |key: &str| -> Result<Projection> {
            debug_assert_priced(key, format);
            let format = cfg.tensor_format(key, format);
            keyed_projection(
                w,
                key,
                target.dtype,
                format.as_ref(),
                modelopt,
                &target.device,
            )
        };
        Self::assemble(w, target, format, modelopt, true, consumed, &proj_q)
    }

    /// Build the one-layer predictor from `mtp.`-prefixed tensors in `w`, reading each projection
    /// with `proj_q`, sharing the target's embedding and LM head. The geometry is the target's:
    /// the predictor runs inside its residual stream, RoPE and vocabulary. Every RMSNorm vector is
    /// zero-centred (`1 + w`) — the Qwen3.8 checkpoint convention of the native and the published
    /// companion heads alike, whatever convention the target's own norms follow.
    fn assemble(
        w: &Weights,
        target: &Qwen35Model,
        format: Option<&ProjectionFormat>,
        modelopt: bool,
        allow_horiz: bool,
        consumed: Option<&std::cell::RefCell<Vec<String>>>,
        proj_q: &dyn Fn(&str) -> Result<Projection>,
    ) -> Result<Self> {
        let cfg = &target.cfg;
        let dtype = target.dtype;
        let eps = cfg.rms_norm_eps as f64;
        let req = |key: &str| -> Result<Tensor> { dense_weight(w, key, dtype) };
        // Qwen3.5/Qwen3.8 RMSNorm parameters are zero-centered (`1 + weight`).
        let norm_w = |key: &str| -> Result<Tensor> { Ok(req(key)?.affine(1.0, 1.0)?) };
        let groups = (cfg.num_heads / cfg.num_kv_heads) as usize;
        let lp = |suffix: &str| format!("mtp.layers.0.{suffix}");
        let nh = cfg.num_heads as usize;
        let nkv = cfg.num_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let q_key = lp("self_attn.q_proj.weight");
        let k_key = lp("self_attn.k_proj.weight");
        let v_key = lp("self_attn.v_proj.weight");
        let horiz_ctx = HorizLoadCtx {
            w,
            cfg,
            dtype,
            base_format: format,
            modelopt,
            prism: None,
            device: &target.device,
            consumed,
        };
        let qkv = if allow_horiz {
            HorizGroup::keyed(
                horiz_ctx,
                [
                    HorizPart {
                        key: &q_key,
                        width: nh * hd * 2,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &k_key,
                        width: nkv * hd,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &v_key,
                        width: nkv * hd,
                        quantized_slot: true,
                    },
                ],
            )?
        } else {
            HorizGroup::from_separate([proj_q(&q_key)?, proj_q(&k_key)?, proj_q(&v_key)?])
        };
        let layer = DecoderLayer {
            residual: match &cfg.qwen4 {
                // The head's layer reads no table, whichever decoder layers do.
                Some(qwen4) => Residual::Streams(Box::new(qwen4::LayerStreams::load(
                    w,
                    "mtp.layers.0",
                    false,
                    true,
                    cfg,
                    qwen4,
                    dtype,
                )?)),
                None => Residual::Norms(Norms {
                    routers: None,
                    input_ln: norm_w(&lp("input_layernorm.weight"))?,
                    post_ln: norm_w(&lp("post_attention_layernorm.weight"))?,
                }),
            },
            mixer: Mixer::Attn(Qwen35Attention {
                adapters: Default::default(),
                qkv,
                o_proj: proj_q(&lp("self_attn.o_proj.weight"))?,
                q_norm: norm_w(&lp("self_attn.q_norm.weight"))?,
                k_norm: norm_w(&lp("self_attn.k_norm.weight"))?,
                num_heads: nh,
                num_kv_heads: nkv,
                head_dim: hd,
                groups,
                scale: (cfg.head_dim as f32).powf(-0.5),
                eps,
                round_once: cfg.round_once(),
            }),
            // The predictor layer carries the body's FFN choice: the dense MLP (27B) or the
            // sparse-MoE block (35B-A3B), in either expert layout (vLLM `qwen3_5_mtp.py`).
            ffn: build_ffn(horiz_ctx, &lp(""), &|key: String| proj_q(&key), allow_horiz)?,
            eps,
        };

        Ok(Self {
            embed_tokens: target.embed_tokens.clone(),
            lm_head: target
                .lm_head
                .clone()
                .ok_or_else(|| Error::Config("MTP requires a target language head".into()))?,
            fusion: match &cfg.qwen4 {
                Some(qwen4) => {
                    MtpFusion::Streams(Box::new(qwen4::Head::load(w, cfg, qwen4, dtype, proj_q)?))
                }
                None => MtpFusion::Joined {
                    pre_fc_norm_embedding: norm_w("mtp.pre_fc_norm_embedding.weight")?,
                    pre_fc_norm_hidden: norm_w("mtp.pre_fc_norm_hidden.weight")?,
                    fc: proj_q("mtp.fc.weight")?,
                    norm: norm_w("mtp.norm.weight")?,
                },
            },
            layers: vec![layer],
            rope: target.rope.clone(),
            mrope_section: cfg.mrope_section_resolved(),
            attn_formulation: target.attn_formulation,
            eps,
            dtype,
            device: target.device.clone(),
            vocab_size: cfg.vocab_size as usize,
        })
    }

    /// Load a standalone Qwen3.8 MTP proposal head (a directory holding its `config.json` and
    /// `*.safetensors`, `model_type` [`core_llm::COMPANION_MTP_MODEL_TYPE`]) for a target that has
    /// none of its own — the Prism/Bonsai path, whose packed artifact ships no `mtp.*` tensors
    /// (sc-24444, the Candle twin of mlx-llm's `attach_companion_mtp`).
    ///
    /// The head owns only its predictor layer; it reads token embeddings and projects logits
    /// through the target's own embedding and `lm_head` (for Prism, the packed ones). Its geometry
    /// is checked against the target's by the shared [`core_llm::CompanionMtpGeometry`] contract
    /// and every stored tensor's `[out, in]` / width against the target's before anything is
    /// built; a mismatch is an [`Error::Config`] naming each disagreement. Tensor names may be bare
    /// (`fc.weight`, the published layout) or `mtp.`-prefixed; bare names are remapped to `mtp.`.
    /// Projections are read in the head's own stored MLX affine quantization (its `quantization`
    /// block: 4- or 8-bit, re-packed to Q8_0 like every MLX affine triple Candle loads) or dense;
    /// RMSNorm vectors are `1 + w`. Every tensor in the head must be consumed.
    pub fn from_companion_dir(dir: &std::path::Path, target: &Qwen35Model) -> Result<Self> {
        if target.cfg.moe.is_some() {
            return Err(Error::Config(core_llm::COMPANION_MTP_MOE_REFUSAL.into()));
        }
        let value =
            core_llm::read_companion_mtp_config(dir).map_err(|e| Error::Config(e.to_string()))?;
        let head_cfg = Qwen35Config::from_json(&value)?;
        if head_cfg.sensenova_loop.is_some() != target.cfg.sensenova_loop.is_some() {
            return Err(Error::Config(
                "companion MTP head and target model families differ".into(),
            ));
        }
        let geometry = head_cfg.companion_mtp_geometry();
        geometry
            .check_against(&target.cfg.companion_mtp_geometry())
            .map_err(Error::Config)?;
        let quant = value
            .get("text_config")
            .and_then(|t| t.get("quantization"))
            .or_else(|| value.get("quantization"))
            .map(|q| -> Result<(usize, usize)> {
                let field = |k: &str| q.get(k).and_then(serde_json::Value::as_u64);
                match (field("bits"), field("group_size"), q.get("mode")) {
                    (Some(bits @ (4 | 8)), Some(group), mode)
                        if group > 0 && mode.is_none_or(|m| m.as_str() == Some("affine")) =>
                    {
                        Ok((bits as usize, group as usize))
                    }
                    _ => Err(Error::Config(format!(
                        "companion MTP head quantization {q} is not MLX affine 4- or 8-bit"
                    ))),
                }
            })
            .transpose()?;
        let source = core_llm::companion_head_weight_source(dir);
        let mut raw = if source.is_file() {
            Weights::from_shards(vec![source], &target.device)?
        } else {
            Weights::from_dir(&source, &target.device)?
        };
        let prefix = core_llm::companion_mtp_prefix(|key| raw.contains(key))
            .map_err(|e| Error::Config(e.to_string()))?;

        for (name, shape) in geometry.matrices() {
            raw.bind_matrix_shape(&format!("{prefix}{name}.weight"), shape)?;
        }
        let logical = |key: &str| -> Option<[usize; 2]> {
            let &[rows, cols] = raw.shape(key)? else {
                return None;
            };
            match quant {
                Some((_, group)) => {
                    let stem = key.strip_suffix(".weight").unwrap_or(key);
                    let (_, groups) = raw.get(&format!("{stem}.scales"))?.dims2().ok()?;
                    Some([rows, groups.checked_mul(group)?])
                }
                None => Some([rows, cols]),
            }
        };
        // The shared stored-tensor check (E8: MLX refuses exactly the same heads).
        geometry
            .check_tensors(prefix, logical, |key| raw.shape(key).map(<[usize]>::to_vec))
            .map_err(Error::Config)?;
        let mut expected_keys = std::collections::BTreeSet::new();
        for (name, _) in geometry.matrices() {
            expected_keys.insert(format!("{prefix}{name}.weight"));
            if quant.is_some() {
                expected_keys.insert(format!("{prefix}{name}.scales"));
                expected_keys.insert(format!("{prefix}{name}.biases"));
            }
        }
        for (name, _) in geometry.norms() {
            expected_keys.insert(format!("{prefix}{name}.weight"));
        }
        core_llm::check_companion_unused(
            raw.keys()
                .filter(|key| !expected_keys.contains(*key))
                .map(str::to_string)
                .collect(),
        )
        .map_err(Error::Config)?;

        // The predictor reads the native `mtp.` layout.
        let mut w = raw;
        if prefix.is_empty() {
            w.add_key_prefix("mtp.");
        }
        let proj_q = |key: &str| -> Result<Projection> {
            match quant {
                Some((bits, group)) => {
                    let stem = key.strip_suffix(".weight").unwrap_or(key);
                    Projection::load_mlx_affine(
                        w.require(key)?,
                        w.require(&format!("{stem}.scales"))?,
                        w.require(&format!("{stem}.biases"))?,
                        bits,
                        group,
                        &target.device,
                    )
                }
                None => keyed_projection(&w, key, target.dtype, None, false, &target.device),
            }
        };
        Self::assemble(&w, target, None, false, quant.is_none(), None, &proj_q)
    }

    /// The predictor's decoder layers (one for every head this runtime loads).
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Select how the predictor layers attend (see [`Qwen35Model::set_attn_formulation`]); the
    /// head copies the target's selection when it is built.
    pub fn set_attn_formulation(&mut self, formulation: AttnFormulation) {
        self.attn_formulation = formulation.selector();
    }

    /// How the predictor layers attend.
    pub fn attn_formulation(&self) -> AttnFormulation {
        self.attn_formulation
    }

    /// A fresh cache for the auxiliary full-attention layers.
    pub fn new_cache(&self) -> Qwen35MtpCache {
        Qwen35MtpCache {
            layers: (0..self.layers.len()).map(|_| AttnKv::default()).collect(),
            qwen4: matches!(self.fusion, MtpFusion::Streams(_)).then(Default::default),
        }
    }

    /// Run one autoregressive draft step.
    ///
    /// `input_id` is the token one position to the right of `previous_hidden`; `position` is that
    /// token's absolute text position. The returned hidden state is fed into the next speculative
    /// step, while the logits define the proposal distribution `q` used by exact sampling
    /// acceptance.
    pub fn step(
        &self,
        input_id: i32,
        previous_hidden: &Tensor,
        step_idx: usize,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        let embeddings = self.embed(&[input_id])?;
        self.step_from_embeddings(&embeddings, previous_hidden, step_idx, position, cache)
    }

    /// [`step`](Self::step) over a `[1, 1]` id tensor already on the device — how the greedy
    /// proposer feeds each draft's device argmax straight into the next draft step (sc-24130). That
    /// needs no host transfer, unless the embedding is in system memory
    /// (`Qwen35Config::embedding_device`): the step then waits for the id, one host sync.
    pub fn step_ids(
        &self,
        ids: &Tensor,
        previous_hidden: &Tensor,
        step_idx: usize,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        let embeddings = self.embed_tokens.forward(ids)?.to_dtype(self.dtype)?;
        self.step_from_embeddings(&embeddings, previous_hidden, step_idx, position, cache)
    }

    /// The embeddings `[1, S, hidden]` of `ids`.
    fn embed(&self, ids: &[i32]) -> Result<Tensor> {
        let ids = crate::primitives::input_ids(ids, &Device::Cpu)?;
        Ok(self
            .embed_tokens
            .rows(&ids, &self.device)?
            .to_dtype(self.dtype)?)
    }

    /// Embedding-input twin of [`Self::step`], used when the shifted MTP input row is a fused visual
    /// embedding rather than the image/video placeholder token embedding.
    pub fn step_from_embeddings(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        step_idx: usize,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        if self.layers.is_empty() {
            return Err(Error::Msg("qwen3_5 MTP has no predictor layers".into()));
        }
        let (logits, hidden) = self.forward_sequence_from_embeddings(
            embeddings,
            previous_hidden,
            step_idx,
            position,
            cache,
        )?;
        Ok((
            logits
                .narrow(1, logits.dim(1)? - 1, 1)?
                .reshape((1, self.vocab_size))?,
            hidden.narrow(1, hidden.dim(1)? - 1, 1)?,
        ))
    }

    /// Process a contiguous sequence of target-validated token/hidden pairs. This is used both for
    /// prompt prefill and to replace speculative MTP state with target-confirmed state after
    /// acceptance. The frozen Qwen3.8 checkpoint has one MTP layer, so the whole sequence advances
    /// that layer in one causal forward.
    pub fn forward_sequence(
        &self,
        input_ids: &[i32],
        previous_hidden: &Tensor,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        if input_ids.is_empty() {
            return Err(Error::Msg(
                "qwen3_5 MTP sequence input must not be empty".into(),
            ));
        }
        let embeddings = self.embed(input_ids)?;
        self.forward_sequence_from_embeddings(&embeddings, previous_hidden, 0, position, cache)
    }

    /// Advance the predictor cache over validated prompt/replay pairs without projecting unused
    /// all-position vocabulary logits.
    pub fn warm_sequence(
        &self,
        input_ids: &[i32],
        previous_hidden: &Tensor,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<()> {
        if input_ids.is_empty() {
            return Err(Error::Msg(
                "qwen3_5 MTP sequence input must not be empty".into(),
            ));
        }
        let embeddings = self.embed(input_ids)?;
        let (cos, sin) =
            self.rope
                .cos_sin(input_ids.len() as i32, position, self.dtype, &self.device)?;
        self.warm_with_rope(&embeddings, previous_hidden, &cos, &sin, cache)
    }

    /// Advance the predictor cache and drop the layer's outputs. A Qwen4 head runs a long prompt in
    /// pieces, as its decoder does.
    fn warm_with_rope(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35MtpCache,
    ) -> Result<()> {
        let rows = embeddings.dim(1)?;
        Self::check_rows(embeddings, previous_hidden)?;
        let piece = match &self.fusion {
            MtpFusion::Joined { .. } => rows,
            MtpFusion::Streams(_) => qwen4::prefill_chunk(),
        };
        for at in (0..rows).step_by(piece) {
            if at > 0 {
                check_canceled()?;
            }
            let n = piece.min(rows - at);
            let part = |t: &Tensor| t.narrow(1, at, n);
            self.sequence_hidden_with_rope(
                &part(embeddings)?,
                &part(previous_hidden)?,
                0,
                &part(cos)?,
                &part(sin)?,
                cache,
            )?;
        }
        Ok(())
    }

    fn check_rows(embeddings: &Tensor, previous_hidden: &Tensor) -> Result<()> {
        let (rows, hidden) = (embeddings.dim(1)?, previous_hidden.dim(1)?);
        if rows != hidden {
            return Err(Error::Msg(format!(
                "qwen3_5 MTP embedding/hidden sequence mismatch: {rows} != {hidden}"
            )));
        }
        Ok(())
    }

    /// Process target-validated fused prompt embeddings with the prompt's explicit interleaved
    /// M-RoPE positions. Qwen3.8 is multimodal, so shifted vision rows must remain vision features
    /// rather than being re-embedded from their placeholder token ids.
    pub fn forward_embeddings_mrope(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.mrope_section,
            self.dtype,
            &self.device,
        )?;
        self.forward_sequence_with_rope(embeddings, previous_hidden, 0, &cos, &sin, cache)
    }

    /// Visual-prompt cache warmup with the same M-RoPE positions and fused embeddings.
    pub fn warm_embeddings_mrope(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35MtpCache,
    ) -> Result<()> {
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.mrope_section,
            self.dtype,
            &self.device,
        )?;
        self.warm_with_rope(embeddings, previous_hidden, &cos, &sin, cache)
    }

    fn forward_sequence_from_embeddings(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        step_idx: usize,
        position: i32,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        Self::check_rows(embeddings, previous_hidden)?;
        let seq = embeddings.dim(1)?;
        let (cos, sin) = self
            .rope
            .cos_sin(seq as i32, position, self.dtype, &self.device)?;
        self.forward_sequence_with_rope(embeddings, previous_hidden, step_idx, &cos, &sin, cache)
    }

    fn forward_sequence_with_rope(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        step_idx: usize,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        let (normed, hidden) =
            self.sequence_hidden_with_rope(embeddings, previous_hidden, step_idx, cos, sin, cache)?;
        Ok((self.lm_head.forward(&normed)?, hidden))
    }

    /// The rows the LM head reads, and the hidden rows the next draft step continues: one tensor,
    /// except that a Qwen4 head continues its layer's residual streams rather than their mix.
    fn sequence_hidden_with_rope(
        &self,
        embeddings: &Tensor,
        previous_hidden: &Tensor,
        step_idx: usize,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35MtpCache,
    ) -> Result<(Tensor, Tensor)> {
        let layer_idx = step_idx % self.layers.len();
        let mut slot = Qwen35LayerCache::Attn(cache.layers[layer_idx].clone());
        let layer = &self.layers[layer_idx];
        let out = match &self.fusion {
            MtpFusion::Joined {
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                fc,
                norm,
            } => {
                let en = rms_norm(embeddings, pre_fc_norm_embedding, self.eps)?;
                let hn = rms_norm(previous_hidden, pre_fc_norm_hidden, self.eps)?;
                let fused = fc.forward(&Tensor::cat(&[&en, &hn], 2)?)?;
                let hidden = layer.forward(&fused, cos, sin, &mut slot, self.attn_formulation)?;
                let hidden = rms_norm(&hidden, norm, self.eps)?;
                (hidden.clone(), hidden)
            }
            MtpFusion::Streams(head) => {
                let state = cache.qwen4.as_mut().ok_or_else(DecoderLayer::mismatch)?;
                let streams = head.fuse(embeddings, previous_hidden)?;
                let streams = layer.forward_streams_one(
                    &streams,
                    cos,
                    sin,
                    &mut slot,
                    None,
                    &mut state.step(),
                    &mut |_| Ok(()),
                )?;
                (head.mixer.mix(&streams)?, streams)
            }
        };
        let Qwen35LayerCache::Attn(updated) = slot else {
            unreachable!("MTP layers are always full attention")
        };
        cache.layers[layer_idx] = updated;
        Ok(out)
    }
}

impl DecoderLayer {
    fn projection_ref(&self, layer_idx: usize, proj: QwenLoraProjection) -> Option<&Projection> {
        match (&self.mixer, &self.ffn, proj) {
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnQProj) => a.qkv.part_ref(0),
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnKProj) => a.qkv.part_ref(1),
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnVProj) => a.qkv.part_ref(2),
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnOProj) => Some(&a.o_proj),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjQkv) => d.in_proj.part_ref(0),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjZ) => d.in_proj.part_ref(1),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjA) => d.in_proj.part_ref(2),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjB) => d.in_proj.part_ref(3),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnOutProj) => Some(&d.out_proj),
            (_, Ffn::Dense(m), QwenLoraProjection::MlpGateProj) => m.gate_up.part_ref(0),
            (_, Ffn::Dense(m), QwenLoraProjection::MlpUpProj) => m.gate_up.part_ref(1),
            (_, Ffn::Dense(m), QwenLoraProjection::MlpDownProj) => Some(&m.down),
            _ => {
                let _ = layer_idx;
                None
            }
        }
    }

    fn validate_adapter_target(
        &self,
        layer_idx: usize,
        proj: QwenLoraProjection,
    ) -> Result<(usize, usize)> {
        let (is_adapted, kind_label, is_dense, dims) = match (&self.mixer, &self.ffn, proj) {
            (_, Ffn::Moe(_), _) => {
                return Err(Error::Unsupported(
                    "LoRA adapter cannot target sparse MoE layers".into(),
                ))
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnQProj) => {
                let (k, dense) = a.qkv.part_is_dense(0).expect("valid qkv index");
                (a.qkv.part_is_adapted(0), k, dense, a.qkv.part_dims(0))
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnKProj) => {
                let (k, dense) = a.qkv.part_is_dense(1).expect("valid qkv index");
                (a.qkv.part_is_adapted(1), k, dense, a.qkv.part_dims(1))
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnVProj) => {
                let (k, dense) = a.qkv.part_is_dense(2).expect("valid qkv index");
                (a.qkv.part_is_adapted(2), k, dense, a.qkv.part_dims(2))
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnOProj) => (
                matches!(a.o_proj, Projection::Adapted(_)),
                a.o_proj.kind().label(),
                matches!(a.o_proj, Projection::Dense(_)),
                Some(a.o_proj.dims()),
            ),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjQkv) => {
                let (k, dense) = d.in_proj.part_is_dense(0).expect("valid in_proj index");
                (
                    d.in_proj.part_is_adapted(0),
                    k,
                    dense,
                    d.in_proj.part_dims(0),
                )
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjZ) => {
                let (k, dense) = d.in_proj.part_is_dense(1).expect("valid in_proj index");
                (
                    d.in_proj.part_is_adapted(1),
                    k,
                    dense,
                    d.in_proj.part_dims(1),
                )
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjA) => {
                let (k, dense) = d.in_proj.part_is_dense(2).expect("valid in_proj index");
                (
                    d.in_proj.part_is_adapted(2),
                    k,
                    dense,
                    d.in_proj.part_dims(2),
                )
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjB) => {
                let (k, dense) = d.in_proj.part_is_dense(3).expect("valid in_proj index");
                (
                    d.in_proj.part_is_adapted(3),
                    k,
                    dense,
                    d.in_proj.part_dims(3),
                )
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnOutProj) => (
                matches!(d.out_proj, Projection::Adapted(_)),
                d.out_proj.kind().label(),
                matches!(d.out_proj, Projection::Dense(_)),
                Some(d.out_proj.dims()),
            ),
            (_, Ffn::Dense(m), QwenLoraProjection::MlpGateProj) => {
                let (k, dense) = m.gate_up.part_is_dense(0).expect("valid gate_up index");
                (
                    m.gate_up.part_is_adapted(0),
                    k,
                    dense,
                    m.gate_up.part_dims(0),
                )
            }
            (_, Ffn::Dense(m), QwenLoraProjection::MlpUpProj) => {
                let (k, dense) = m.gate_up.part_is_dense(1).expect("valid gate_up index");
                (
                    m.gate_up.part_is_adapted(1),
                    k,
                    dense,
                    m.gate_up.part_dims(1),
                )
            }
            (_, Ffn::Dense(m), QwenLoraProjection::MlpDownProj) => (
                matches!(m.down, Projection::Adapted(_)),
                m.down.kind().label(),
                matches!(m.down, Projection::Dense(_)),
                Some(m.down.dims()),
            ),
            (Mixer::Attn(_), _, proj) | (Mixer::Delta(_), _, proj) => {
                return Err(Error::Config(format!(
                    "LoRA adapter layer {} mixer type does not match projection `{}`",
                    layer_idx,
                    proj.peft_suffix()
                )));
            }
        };
        if is_adapted {
            return Err(Error::Config(format!(
                "LoRA adapter targets layer {} `{}` more than once",
                layer_idx,
                proj.peft_suffix()
            )));
        }
        if !is_dense {
            return Err(Error::Unsupported(format!(
                "LoRA adapter layer {} `{}` base projection is not dense ({kind_label})",
                layer_idx,
                proj.peft_suffix(),
            )));
        }
        dims.ok_or_else(|| {
            Error::Config(format!(
                "LoRA adapter layer {} `{}` shape unavailable",
                layer_idx,
                proj.peft_suffix()
            ))
        })
    }

    fn projection_mut(
        &mut self,
        layer_idx: usize,
        proj: QwenLoraProjection,
    ) -> Result<&mut Projection> {
        match (&mut self.mixer, &mut self.ffn, proj) {
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnQProj) => {
                Ok(&mut a.qkv.ensure_separate()?[0])
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnKProj) => {
                Ok(&mut a.qkv.ensure_separate()?[1])
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnVProj) => {
                Ok(&mut a.qkv.ensure_separate()?[2])
            }
            (Mixer::Attn(a), _, QwenLoraProjection::SelfAttnOProj) => Ok(&mut a.o_proj),
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjQkv) => {
                d.in_proj.ensure_separate_mut(0)
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjZ) => {
                d.in_proj.ensure_separate_mut(1)
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjA) => {
                d.in_proj.ensure_separate_mut(2)
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnInProjB) => {
                d.in_proj.ensure_separate_mut(3)
            }
            (Mixer::Delta(d), _, QwenLoraProjection::LinearAttnOutProj) => Ok(&mut d.out_proj),
            (_, Ffn::Dense(m), QwenLoraProjection::MlpGateProj) => {
                Ok(&mut m.gate_up.ensure_separate()?[0])
            }
            (_, Ffn::Dense(m), QwenLoraProjection::MlpUpProj) => {
                Ok(&mut m.gate_up.ensure_separate()?[1])
            }
            (_, Ffn::Dense(m), QwenLoraProjection::MlpDownProj) => Ok(&mut m.down),
            (_, Ffn::Moe(_), _) => Err(Error::Unsupported(
                "LoRA adapter cannot target sparse MoE layers".into(),
            )),
            (Mixer::Attn(_), _, proj) | (Mixer::Delta(_), _, proj) => Err(Error::Config(format!(
                "LoRA adapter layer {} mixer type does not match projection `{}`",
                layer_idx,
                proj.peft_suffix()
            ))),
        }
    }

    fn clear_adapters_and_refuse(&mut self) -> Result<()> {
        match &mut self.mixer {
            Mixer::Attn(a) => {
                a.qkv.clear_adapters_and_refuse()?;
                clear_projection_adapter(&mut a.o_proj)?;
            }
            Mixer::Delta(d) => {
                d.in_proj.clear_adapters_and_refuse()?;
                clear_projection_adapter(&mut d.out_proj)?;
            }
        }
        if let Ffn::Dense(m) = &mut self.ffn {
            m.gate_up.clear_adapters_and_refuse()?;
            clear_projection_adapter(&mut m.down)?;
        }
        Ok(())
    }
}

impl Qwen35Model {
    /// The parsed config.
    pub fn config(&self) -> &Qwen35Config {
        &self.cfg
    }

    /// The resident weight set by projection kind (sc-24135 load telemetry): every projection the
    /// decoder holds — including the ones a format leaves dense (`in_proj_a/b`, the MoE router is a
    /// plain tensor) — plus embeddings, norms and recurrent parameters under `other`.
    pub fn weight_census(&self) -> WeightCensus {
        let mut census = WeightCensus::default();
        // A dense tied head *is* the embedding tensor; count the storage once.
        let head_is_embedding = self.cfg.tie_word_embeddings
            && self
                .lm_head
                .as_deref()
                .is_some_and(|head| matches!(head, Projection::Dense(_)));
        match &self.embed_tokens {
            QwenEmbedding::Dense(t) if !head_is_embedding => census.record_tensor(t),
            QwenEmbedding::Dense(_) => {}
            QwenEmbedding::Q8(table) => {
                let (rows, cols) = table.dims().unwrap_or((0, 0));
                census.record_packed((rows * cols) as u64, table.resident_bytes())
            }
            QwenEmbedding::Prism(p) => {
                census.record_unmeasured((p.rows() * p.input_width()) as u64)
            }
        }
        if let Some(head) = &self.lm_head {
            census.projections.record(head);
        }
        if let Some(norm) = &self.norm {
            census.record_tensor(norm);
        }
        if let Some(qwen4) = &self.qwen4 {
            qwen4.mixer.record(&mut census);
        }
        match &self.stack {
            Qwen35Stack::Resident(layers) => {
                for layer in layers {
                    layer.record(&mut census);
                }
            }
            Qwen35Stack::Sequential(_) => {}
            Qwen35Stack::Tp2(tp) => tp.record(&mut census),
        }
        census
    }

    /// Tensor-parallel world size (`1` for single-device, `2` for TP=2).
    pub fn tp_size(&self) -> usize {
        if self.stack.is_tp2() {
            2
        } else {
            1
        }
    }

    /// Active collective transport when running under TP=2, or `None` for single-device.
    pub fn tp_transport(&self) -> Option<crate::tp::TpTransport> {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => Some(tp.group.transport()),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => None,
        }
    }

    /// All devices backing this decoder (`[dev0]` for TP=1, `[dev0, dev1]` for TP=2).
    pub fn devices(&self) -> Vec<Device> {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.devices().to_vec(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => vec![self.device.clone()],
        }
    }

    /// Whether Qwen4 CUDA prefill and speculative verification must serialize token rows one at a
    /// time. Shared by [`Self::streams_hidden`] (`exact_prefill`) and [`StepModel::single_row_target`]
    /// so unadapted Qwen4 never regresses to single-row verification on TP=1 or TP=2.
    pub(crate) fn should_serialize_qwen4_rows(
        exact_qwen4_rows: bool,
        has_qwen4_adapter: bool,
    ) -> bool {
        exact_qwen4_rows && has_qwen4_adapter
    }

    /// Whether any resident decoder layer currently carries an installed Qwen4 LoRA adapter.
    pub(crate) fn has_qwen4_adapter(&self) -> bool {
        match &self.stack {
            Qwen35Stack::Resident(layers) => layers.iter().any(DecoderLayer::has_qwen4_adapter),
            Qwen35Stack::Sequential(_) | Qwen35Stack::Tp2(_) => false,
        }
    }

    /// The streaming loader's observation record, or `None` when decoder layers are held resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.stack {
            Qwen35Stack::Resident(_) | Qwen35Stack::Tp2(_) => None,
            Qwen35Stack::Sequential(s) => Some(s.observation()),
        }
    }

    /// Whether this decoder streams its layers sequentially from disk.
    pub fn is_sequential(&self) -> bool {
        self.stack.is_sequential()
    }

    /// The streaming window size when loaded under sequential residency, or `None` when resident.
    pub fn stream_window_size(&self) -> Option<usize> {
        match &self.stack {
            Qwen35Stack::Resident(_) | Qwen35Stack::Tp2(_) => None,
            Qwen35Stack::Sequential(s) => Some(s.window_size()),
        }
    }

    /// Update the layer streaming window size when loaded under sequential residency. No-op when
    /// resident.
    pub fn set_stream_window_size(&self, window: usize) {
        if let Qwen35Stack::Sequential(s) = &self.stack {
            s.set_window_size(window);
        }
    }

    #[cfg(test)]
    fn resident_layers(&self) -> &[DecoderLayer] {
        match &self.stack {
            Qwen35Stack::Resident(layers) => layers,
            Qwen35Stack::Sequential(_) | Qwen35Stack::Tp2(_) => {
                panic!("resident_layers called on non-single-device-resident Qwen35Model")
            }
        }
    }

    #[cfg(test)]
    fn resident_layers_mut(&mut self) -> &mut [DecoderLayer] {
        match &mut self.stack {
            Qwen35Stack::Resident(layers) => layers,
            Qwen35Stack::Sequential(_) | Qwen35Stack::Tp2(_) => {
                panic!("resident_layers_mut called on non-single-device-resident Qwen35Model")
            }
        }
    }

    /// What the decoder's projections hold, which is what `auto` looks a block draft up by (SW-7200).
    /// The LM head of a Qwen4 tier has 8 bits at either width
    /// ([`Qwen35Config::is_qwen4_vocabulary_matrix`]), so it does not count there.
    pub(crate) fn resident_quantization(&self) -> core_llm::ResidentQuantization {
        if let Qwen35Stack::Sequential(stream) = &self.stack {
            if self.prism {
                return core_llm::ResidentQuantization::Unknown;
            }
            return match &stream.format {
                Some(ProjectionFormat::Ggml(q)) => core_llm::ResidentQuantization::Bits(q.bits()),
                Some(ProjectionFormat::Nvfp4(_)) => core_llm::ResidentQuantization::Nvfp4,
                None if self.quantized => core_llm::ResidentQuantization::Unknown,
                None => core_llm::ResidentQuantization::Dense,
            };
        }
        let mut projections = self.weight_census().projections;
        if let Some(head) = &self.lm_head {
            if self.cfg.is_qwen4_vocabulary_matrix("lm_head.weight") {
                let mut own = WeightCensus::default();
                own.projections.record(head);
                projections.ggml.count -= own.projections.ggml.count;
                projections.ggml_8bit -= own.projections.ggml_8bit;
            }
        }
        projections.resident_quantization()
    }

    /// Shallow handles to the actual loaded dense headless tensors for development-only
    /// frozen-encoder audits. No payload clones or device probes; packed/MoE paths refuse.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn frozen_training_tensors(&self) -> Result<Vec<Tensor>> {
        fn projection(p: &Projection, values: &mut Vec<Tensor>) -> Result<()> {
            match p {
                Projection::Dense(linear) => {
                    values.push(linear.weight().clone());
                    values.extend(linear.bias().cloned());
                    Ok(())
                }
                _ => Err(Error::Msg(
                    "frozen dense encoder audit cannot inspect a packed projection".into(),
                )),
            }
        }
        let mut values = Vec::from_iter(self.norm.clone());
        match &self.embed_tokens {
            QwenEmbedding::Dense(t) => values.push(t.clone()),
            _ => {
                return Err(Error::Msg(
                    "frozen encoder audit requires dense embeddings".into(),
                ))
            }
        }
        if let Some(head) = &self.lm_head {
            projection(head, &mut values)?;
        }
        let Qwen35Stack::Resident(layers) = &self.stack else {
            return Err(Error::Msg(
                "frozen encoder audit requires a resident decoder stack".into(),
            ));
        };
        for layer in layers {
            let norms = layer.norms()?;
            values.extend([norms.input_ln.clone(), norms.post_ln.clone()]);
            if let Some(r) = &norms.routers {
                values.extend(r.tensors().into_iter().cloned());
            }
            match &layer.mixer {
                Mixer::Attn(a) => {
                    a.qkv.push_frozen_tensors(&mut values)?;
                    projection(&a.o_proj, &mut values)?;
                    values.extend([a.q_norm.clone(), a.k_norm.clone()]);
                }
                Mixer::Delta(d) => {
                    d.in_proj.push_frozen_tensors(&mut values)?;
                    projection(&d.out_proj, &mut values)?;
                    values.extend([
                        d.conv_weight.clone(),
                        d.a_log.clone(),
                        d.dt_bias.clone(),
                        d.norm_weight.clone(),
                    ]);
                }
            }
            match &layer.ffn {
                Ffn::Dense(m) => {
                    m.gate_up.push_frozen_tensors(&mut values)?;
                    projection(&m.down, &mut values)?;
                }
                _ => {
                    return Err(Error::Msg(
                        "frozen MOSS encoder audit requires dense FFN".into(),
                    ))
                }
            }
        }
        Ok(values)
    }

    /// Whether the large projections were quantized on load.
    pub fn is_quantized(&self) -> bool {
        self.quantized
    }

    /// The compute dtype (bf16 on GPU, f32 on CPU).
    pub fn compute_dtype(&self) -> DType {
        self.dtype
    }

    /// Look up one projection slot inside this decoder (`layer`, `projection`) without mutating
    /// base or adapter state, for inspection or per-projection verification.
    pub fn lora_projection(
        &self,
        layer_idx: usize,
        projection: QwenLoraProjection,
    ) -> Option<&Projection> {
        match &self.stack {
            Qwen35Stack::Resident(layers) => {
                layers.get(layer_idx)?.projection_ref(layer_idx, projection)
            }
            Qwen35Stack::Sequential(_) | Qwen35Stack::Tp2(_) => None,
        }
    }

    /// Apply every validated PEFT LoRA projection in `validated` onto this dense Qwen3.5/3.8
    /// decoder via the shared [`Projection::with_lora`] / [`AdaptLinear`](crate::candle_layers::AdaptLinear)
    /// seam without mutating base weights, pre-transposing factors contiguously on `&self.device`
    /// in their native compute precision (never downcasting `F32` factors to `BF16`).
    pub fn apply_qwen_lora_adapter(
        &mut self,
        validated: &ValidatedLlmAdapter,
        adapter_weights: &Weights,
    ) -> Result<()> {
        if self.stack.is_tp2() {
            return Err(Error::Unsupported(
                "LoRA adapters are unsupported under tensor_parallel=2".into(),
            ));
        }
        if self.cfg.qwen4.is_some() {
            return self.apply_qwen4_adapter(validated, adapter_weights);
        }
        if self.prism
            || self.quantized
            || self.cfg.moe.is_some()
            || self.cfg.sensenova_loop.is_some()
        {
            return Err(Error::Unsupported(
                "LoRA adapter requires a dense unquantized Qwen3.5/3.8 decoder".into(),
            ));
        }
        if validated.projections.is_empty() {
            return Err(Error::Config(
                "LoRA adapter resolved zero target projections".into(),
            ));
        }
        let Qwen35Stack::Resident(layers) = &mut self.stack else {
            return Err(Error::Unsupported(
                "LoRA adapters require a resident decoder stack; layer_residency=Sequential is unsupported"
                    .into(),
            ));
        };
        if layers.len() != validated.geometry.num_hidden_layers {
            return Err(Error::Config(format!(
                "LoRA adapter geometry mismatch: model has {} layers, validated adapter expects {}",
                layers.len(),
                validated.geometry.num_hidden_layers
            )));
        }
        let num_layers = layers.len();
        let mut seen = BTreeSet::new();
        let mut prepared = Vec::with_capacity(validated.projections.len());
        for item in &validated.projections {
            if !seen.insert((item.layer, item.projection)) {
                return Err(Error::Config(format!(
                    "LoRA adapter targets layer {} `{}` more than once",
                    item.layer,
                    item.projection.peft_suffix()
                )));
            }
            let layer = layers.get(item.layer).ok_or_else(|| {
                Error::Config(format!(
                    "LoRA adapter references layer {} out of {num_layers} layers",
                    item.layer,
                ))
            })?;
            let actual_dims = layer.validate_adapter_target(item.layer, item.projection)?;
            let expected_dims = (item.out_features, item.in_features);
            if actual_dims != expected_dims {
                return Err(Error::Config(format!(
                    "LoRA adapter layer {} `{}` base dims {:?} differ from validated {:?}",
                    item.layer,
                    item.projection.peft_suffix(),
                    actual_dims,
                    expected_dims
                )));
            }
            let raw_a = adapter_weights.require(&item.lora_a_key)?;
            let raw_b = adapter_weights.require(&item.lora_b_key)?;
            let a_dims = raw_a.dims2()?;
            let b_dims = raw_b.dims2()?;
            let rank = item.rank as usize;
            if a_dims != (rank, item.in_features) || b_dims != (item.out_features, rank) {
                return Err(Error::Config(format!(
                    "LoRA adapter factor shapes for layer {} `{}`: expected A [{}, {}] B [{}, {}], got A {a_dims:?} B {b_dims:?}",
                    item.layer,
                    item.projection.peft_suffix(),
                    rank,
                    item.in_features,
                    item.out_features,
                    rank,
                )));
            }
            let factor_dtype = crate::candle_layers::adapt::effective_lora_dtype(
                self.dtype,
                raw_a.dtype(),
                raw_b.dtype(),
            );
            let a_t = raw_a
                .t()?
                .to_device(&self.device)?
                .to_dtype(factor_dtype)?
                .contiguous()?;
            let b_t = raw_b
                .t()?
                .to_device(&self.device)?
                .to_dtype(factor_dtype)?
                .contiguous()?;
            prepared.push((item.layer, item.projection, a_t, b_t, item.scale));
        }
        if prepared.len() != validated.projections.len() {
            return Err(Error::Config(format!(
                "LoRA adapter application mismatch: prepared {} of {} validated projections",
                prepared.len(),
                validated.projections.len()
            )));
        }
        for (layer_idx, proj, a_t, b_t, scale) in prepared {
            let proj_slot = layers[layer_idx].projection_mut(layer_idx, proj)?;
            *proj_slot = proj_slot.with_lora(a_t, b_t, scale, self.dtype)?;
        }
        Ok(())
    }

    /// Clear every installed LoRA adapter and coalesce eligible horizontal projection groups
    /// back into single fused base weights (`SW-7358`).
    pub fn clear_qwen_lora_adapter(&mut self) -> Result<()> {
        if let Qwen35Stack::Resident(layers) = &mut self.stack {
            if self.cfg.qwen4.is_some() && layers.iter().any(DecoderLayer::has_qwen4_adapter) {
                self.visits = std::sync::Arc::from(&*self.visits);
            }
            for layer in layers {
                if self.cfg.qwen4.is_some() {
                    match &mut layer.mixer {
                        Mixer::Delta(d) => d.adapters = Default::default(),
                        Mixer::Attn(a) => a.adapters = Default::default(),
                    }
                    if let Ffn::Moe(moe) = &mut layer.ffn {
                        moe.adapters = Default::default();
                    }
                } else {
                    layer.clear_adapters_and_refuse()?;
                }
            }
        }
        Ok(())
    }

    /// A fresh per-layer cache (linear vs full-attn slot per the schedule) for the reference and MTP
    /// paths: it keeps [`REFERENCE_MAX_CHECKPOINTS`] (no) checkpoint ring.
    pub fn new_cache(&self) -> Qwen35Cache {
        self.new_cache_with_checkpoints(REFERENCE_MAX_CHECKPOINTS)
    }

    /// The shape of one linear layer's recurrent state (batch 1) in this model's compute dtype on
    /// `device` (halved per rank under TP=2).
    fn recurrent_shape_on(&self, device: &Device) -> RecurrentShape {
        let c = &self.cfg;
        let tp = self.tp_size();
        let num_k_heads = (c.linear_num_key_heads.max(0) as usize) / tp;
        let num_v_heads = (c.linear_num_value_heads.max(0) as usize) / tp;
        let key_dim = (c.linear_key_head_dim.max(0) as usize) * num_k_heads;
        let value_dim = (c.linear_value_head_dim.max(0) as usize) * num_v_heads;
        let conv_dim = key_dim * 2 + value_dim;
        RecurrentShape {
            conv_dims: (1, c.linear_conv_kernel_dim.max(1) as usize - 1, conv_dim),
            conv_dtype: self.dtype,
            ssm_dims: (
                1,
                num_v_heads,
                c.linear_value_head_dim.max(0) as usize,
                c.linear_key_head_dim.max(0) as usize,
            ),
            device: device.clone(),
        }
    }

    /// The shape of one linear layer's recurrent state (batch 1) on rank 0 (`&self.device`).
    fn recurrent_shape(&self) -> RecurrentShape {
        self.recurrent_shape_on(&self.device)
    }

    /// Per-device bytes of recurrent (Gated DeltaNet) state for `states` states per linear layer.
    pub fn per_rank_recurrent_state_bytes(&self, states: usize) -> usize {
        let linear_layers = self
            .visits
            .iter()
            .copied()
            .filter(|&i| self.cfg.is_linear(i))
            .count();
        self.recurrent_shape()
            .ring_spec(states.max(1) - 1)
            .bytes()
            .saturating_mul(linear_layers)
    }

    /// Bytes of recurrent (Gated DeltaNet) state a cache holding `states` states per linear layer
    /// occupies across all ranks: the live state alone for a ring-less cache (`1`), a ring of
    /// `depth + 1` slots for a cache that can roll back `depth` positions — exactly what
    /// [`Qwen35Cache::recurrent_bytes`] reports for such a cache, and the term admission prices
    /// (E6). Saturating.
    pub fn recurrent_state_bytes(&self, states: usize) -> usize {
        self.per_rank_recurrent_state_bytes(states)
            .saturating_mul(self.tp_size())
    }

    /// Bytes held by compact rank-1 tree replay metadata across all linear layers for `tree_rows`
    /// total tree nodes (anchor + candidates).
    pub fn tree_replay_bytes(&self, tree_rows: usize) -> usize {
        let c = &self.cfg;
        let conv_kernel = c.linear_conv_kernel_dim.max(1) as usize;
        let num_k_heads = c.linear_num_key_heads.max(0) as usize;
        let head_k_dim = c.linear_key_head_dim.max(0) as usize;
        let num_v_heads = c.linear_num_value_heads.max(0) as usize;
        let head_v_dim = c.linear_value_head_dim.max(0) as usize;
        let conv_dim = num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim;
        let per_layer = DeltaTreeWorkspace::compact_tree_replay_bytes(
            conv_kernel.saturating_sub(1),
            conv_dim,
            self.dtype,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            tree_rows,
        );
        let linear_layers = self
            .visits
            .iter()
            .copied()
            .filter(|&physical| self.cfg.is_linear(physical))
            .count();
        per_layer.saturating_mul(linear_layers)
    }

    /// Resident bytes allocated by `TreeGraphWorkspace` (fixed `max_rows = 1 + max(TREE_GRAPH_BUCKETS)`)
    /// across all linear layers (including `conv_out`) plus `BucketWorkspace::attn_mask` and staging
    /// tensors for `kv_capacity`.
    pub fn tree_graph_workspace_estimate_bytes(&self, kv_capacity: usize) -> usize {
        let max_rows = 1 + *TREE_GRAPH_BUCKETS.last().unwrap_or(&16);
        let conv_elem = self.dtype.size_in_bytes();
        let c = &self.cfg;
        let conv_kernel = c.linear_conv_kernel_dim.max(1) as usize;
        let num_k_heads = c.linear_num_key_heads.max(0) as usize;
        let head_k_dim = c.linear_key_head_dim.max(0) as usize;
        let num_v_heads = c.linear_num_value_heads.max(0) as usize;
        let head_v_dim = c.linear_value_head_dim.max(0) as usize;
        let conv_dim = num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim;
        let replay = DeltaTreeWorkspace::compact_tree_replay_bytes(
            conv_kernel.saturating_sub(1),
            conv_dim,
            self.dtype,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            max_rows,
        );
        let conv_out = max_rows.saturating_mul(conv_dim).saturating_mul(conv_elem);
        let linear_layers = self
            .visits
            .iter()
            .copied()
            .filter(|&physical| self.cfg.is_linear(physical))
            .count();
        let delta_bytes = replay
            .saturating_add(conv_out)
            .saturating_mul(linear_layers);
        let attn_mask_bytes = max_rows
            .saturating_mul(kv_capacity)
            .saturating_mul(conv_elem);
        let u32_bytes = DType::U32.size_in_bytes();
        // BucketWorkspace staging tensors: ids [1, P], rope_pos [3, 1, P], parents [P], vis [P*P], meta [4].
        let staging_bytes = max_rows
            .saturating_mul(5usize.saturating_add(max_rows))
            .saturating_add(4)
            .saturating_mul(u32_bytes);
        delta_bytes
            .saturating_add(attn_mask_bytes)
            .saturating_add(staging_bytes)
    }

    /// Number of full-attention decoder visits per pass.
    pub fn full_attention_layers(&self) -> usize {
        self.visits
            .iter()
            .copied()
            .filter(|&i| !self.cfg.is_linear(i))
            .count()
    }

    /// Number of linear (Gated DeltaNet) decoder visits per pass.
    pub fn linear_layers(&self) -> usize {
        self.visits
            .iter()
            .copied()
            .filter(|&i| self.cfg.is_linear(i))
            .count()
    }

    /// Whether this hybrid decoder supports continuous batched decoding across `B >= 1` slots.
    pub fn is_continuous_capable(&self) -> bool {
        self.cfg.sensenova_loop.is_none() && self.lm_head.is_some() && !self.stack.is_tp2()
    }

    /// A fresh cache for continuous batching whose linear layers keep no checkpoint ring and
    /// whose full-attention layers draw pooled KV blocks from `pool`.
    pub fn new_paged_cache(&self, pool: Rc<RefCell<BlockPool>>) -> Qwen35Cache {
        self.new_paged_cache_with_checkpoints(pool, REFERENCE_MAX_CHECKPOINTS)
    }

    /// A fresh cache for continuous batched speculative decoding (SW-7432) whose linear layers
    /// keep a checkpoint ring of `max_checkpoints` positions (`0` = no ring) and whose
    /// full-attention layers draw pooled KV blocks from `pool`.
    pub fn new_paged_cache_with_checkpoints(
        &self,
        pool: Rc<RefCell<BlockPool>>,
        max_checkpoints: usize,
    ) -> Qwen35Cache {
        let shape = self.recurrent_shape();
        let full_layers = self.full_attention_layers();
        let layers = self
            .visits
            .iter()
            .copied()
            .map(|i| {
                if self.cfg.is_linear(i) {
                    Qwen35LayerCache::Delta(Box::new(Self::delta_slot(&shape, max_checkpoints)))
                } else {
                    Qwen35LayerCache::Attn(AttnKv::default())
                }
            })
            .collect();
        Qwen35Cache {
            owner: self.visits.clone(),
            layers,
            max_checkpoints,
            recurrent_shape: shape,
            rope_delta: 0,
            positions: None,
            paged_kv: Some(PagedKvCache::with_pool(pool, full_layers)),
            tree_workspace: None,
            qwen4: self.qwen4_state(),
            tp_rank1: None,
        }
    }

    fn build_growing_rank_cache(&self, device: &Device, max_checkpoints: usize) -> Qwen35Cache {
        let shape = self.recurrent_shape_on(device);
        let layers = self
            .visits
            .iter()
            .copied()
            .map(|i| {
                if self.cfg.is_linear(i) {
                    Qwen35LayerCache::Delta(Box::new(Self::delta_slot(&shape, max_checkpoints)))
                } else {
                    Qwen35LayerCache::Attn(AttnKv::default())
                }
            })
            .collect();
        Qwen35Cache {
            owner: self.visits.clone(),
            layers,
            max_checkpoints,
            recurrent_shape: shape,
            rope_delta: 0,
            positions: None,
            paged_kv: None,
            tree_workspace: None,
            qwen4: self.qwen4_state(),
            tp_rank1: None,
        }
    }

    /// A fresh cache whose linear layers can roll back `max_checkpoints` positions (see
    /// [`Qwen35Cache::rollback_to`]): each keeps a ring of `max_checkpoints + 1` recurrent states
    /// (`0`: no ring). The rings are allocated by the first forward, or eagerly by
    /// [`Qwen35Cache::preallocate_recurrent`] (which [`StepModel::new_cache_for`] calls).
    pub fn new_cache_with_checkpoints(&self, max_checkpoints: usize) -> Qwen35Cache {
        let mut cache = self.build_growing_rank_cache(&self.device, max_checkpoints);
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let dev1 = &tp.group.devices()[1];
            cache.tp_rank1 = Some(Box::new(
                self.build_growing_rank_cache(dev1, max_checkpoints),
            ));
        }
        cache
    }

    /// An upper bound of the bytes a Qwen4 cache keeps for `tokens` positions beside its KV and
    /// recurrent states when it can roll back `max_checkpoints` of them: the index keys, the rows
    /// the next group's key and convolution read, and the tie-break buffer. `0` for the others.
    pub(crate) fn qwen4_state_bytes(&self, tokens: usize, max_checkpoints: usize) -> u64 {
        self.cfg.qwen4.as_ref().map_or(0, |qwen4| {
            qwen4::state_bytes(
                qwen4,
                &self.cfg,
                self.dtype,
                self.full_attention_layers(),
                tokens,
                max_checkpoints,
            )
        })
    }

    /// Bytes of the buffers a Qwen4 static cache of `tokens` positions steps in after the prompt,
    /// when it can roll back `max_checkpoints` of them. `0` for the others.
    pub(crate) fn qwen4_fixed_bytes(&self, tokens: usize, max_checkpoints: usize) -> u64 {
        self.qwen4_size(tokens, max_checkpoints)
            .map_or(0, |size| size.bytes())
    }

    /// Bytes of one hidden row an MTP head continues ([`StepRequest::want_hidden`]): the residual
    /// streams of a Qwen4 decoder.
    pub(crate) fn mtp_row_bytes(&self) -> u64 {
        let streams = self.qwen4.as_ref().map_or(1, |q| q.streams);
        (streams * self.cfg.hidden_size.max(0) as usize * self.dtype.size_in_bytes()) as u64
    }

    /// An upper bound of what a Qwen4 MTP head's index holds for `tokens` positions; `0` for the
    /// others.
    pub(crate) fn mtp_index_bytes(&self, tokens: usize) -> u64 {
        self.cfg.qwen4.as_ref().map_or(0, |qwen4| {
            qwen4::index_bytes(qwen4, &self.cfg, self.dtype, tokens, 0)
        })
    }

    /// What a token row of a Qwen4 step copies out of the KV cache of a sequence of up to `tokens`
    /// positions ([`qwen4::read_bytes`]); `0` for the others.
    pub(crate) fn qwen4_read_bytes(&self, tokens: usize) -> u64 {
        self.cfg.qwen4.as_ref().map_or(0, |qwen4| {
            qwen4::read_bytes(&self.cfg, qwen4, self.dtype, tokens)
        })
    }

    /// The size of the buffers a Qwen4 static cache for `capacity` positions steps in, when static
    /// caches stage device positions.
    fn qwen4_size(&self, capacity: usize, max_checkpoints: usize) -> Option<qwen4::Size> {
        let qwen4 = self.cfg.qwen4.as_ref()?;
        self.device_positions_active().then(|| {
            let attentions = self.full_attention_layers();
            qwen4::Size::new(
                qwen4,
                &self.cfg,
                self.dtype,
                attentions,
                capacity,
                max_checkpoints,
            )
        })
    }

    fn qwen4_state(&self) -> Option<qwen4::State> {
        let qwen4 = self.cfg.qwen4.as_ref()?;
        Some(qwen4::State::new(qwen4, self.full_attention_layers()))
    }

    fn delta_slot(shape: &RecurrentShape, max_checkpoints: usize) -> DeltaNetCache {
        if max_checkpoints == 0 {
            DeltaNetCache::new()
        } else {
            // `slots >= 2` always holds here, the only refusal `with_ring` has.
            DeltaNetCache::with_ring(shape.ring_spec(max_checkpoints))
                .expect("a ring of at least two slots")
        }
    }

    /// A fresh cache whose full-attention layers are **preallocated** [`StaticKvCache`]s holding
    /// `capacity` positions (story sc-24132), whose linear layers can roll back `max_checkpoints`
    /// positions (their rings are allocated by [`Qwen35Cache::preallocate_recurrent`] or the
    /// first forward). The buffers — [`Qwen35Model::static_kv_bytes`] of device memory — are
    /// allocated here, once; every step then writes in place. A `capacity` of zero is
    /// [`Error::Msg`] (nothing could ever be written); one past the model's
    /// `max_position_embeddings` is [`Error::KvCapacityExceeded`]. Both are refused before
    /// anything is allocated.
    fn build_static_rank_cache(
        &self,
        device: &Device,
        capacity: usize,
        max_checkpoints: usize,
    ) -> Result<Qwen35Cache> {
        let tp = self.tp_size();
        let (kv_heads, head_dim) = (
            (self.cfg.num_kv_heads.max(0) as usize) / tp,
            self.cfg.head_dim.max(0) as usize,
        );
        let shape = self.recurrent_shape_on(device);
        let mut layers = Vec::with_capacity(self.visits.len());
        for &i in self.visits.iter() {
            layers.push(if self.cfg.is_linear(i) {
                Qwen35LayerCache::Delta(Box::new(Self::delta_slot(&shape, max_checkpoints)))
            } else {
                Qwen35LayerCache::StaticAttn(StaticKvCache::new(
                    1, 1, kv_heads, head_dim, capacity, self.dtype, device,
                )?)
            });
        }
        let positions = self
            .device_positions_active()
            .then(|| DevicePositions::new(device))
            .transpose()?;
        let qwen4 = match (
            self.qwen4_state(),
            self.qwen4_size(capacity, max_checkpoints),
        ) {
            (Some(state), Some(size)) => Some(state.with_fixed(size, device)?),
            (state, _) => state,
        };
        Ok(Qwen35Cache {
            owner: self.visits.clone(),
            layers,
            max_checkpoints,
            recurrent_shape: shape,
            rope_delta: 0,
            positions,
            paged_kv: None,
            tree_workspace: None,
            qwen4,
            tp_rank1: None,
        })
    }

    pub fn new_static_cache(&self, capacity: usize, max_checkpoints: usize) -> Result<Qwen35Cache> {
        if capacity == 0 {
            return Err(Error::Msg(
                "qwen3_5: a static KV cache needs a capacity of at least one position".into(),
            ));
        }
        let max_positions = usize::try_from(self.cfg.max_position_embeddings).unwrap_or(0);
        if max_positions > 0 && capacity > max_positions {
            return Err(Error::KvCapacityExceeded {
                requested: capacity,
                capacity: max_positions,
            });
        }
        let mut cache = self.build_static_rank_cache(&self.device, capacity, max_checkpoints)?;
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let dev1 = &tp.group.devices()[1];
            cache.tp_rank1 = Some(Box::new(self.build_static_rank_cache(
                dev1,
                capacity,
                max_checkpoints,
            )?));
        }
        Ok(cache)
    }

    /// Peak scratch across layers and their sequential mixer and expert phases (per rank under TP=2).
    pub(crate) fn moe_workspace(&self) -> MoeWorkspace {
        let scan = |layers: &[DecoderLayer]| {
            let mut peak = MoeWorkspace::default();
            for layer in layers {
                let Ffn::Moe(moe) = &layer.ffn else { continue };
                let mixer = match &layer.mixer {
                    Mixer::Delta(d) => d.adapters.workspace_per_row(),
                    Mixer::Attn(a) => a.adapters.workspace_per_row(),
                };
                let expert = moe.workspace();
                peak.routed_per_row = peak.routed_per_row.max(mixer).max(expert.routed_per_row);
                peak.gathered_per_row = peak.gathered_per_row.max(expert.gathered_per_row);
            }
            peak
        };
        match &self.stack {
            Qwen35Stack::Resident(layers) => scan(layers),
            Qwen35Stack::Tp2(tp) => scan(&tp.ranks[0]),
            Qwen35Stack::Sequential(_) => match self.cfg.moe {
                Some(moe) => {
                    let hidden = self.cfg.hidden_size.max(0) as u64;
                    let inter = moe.moe_intermediate_size.max(0) as u64;
                    let top_k = moe.experts_per_tok.max(1) as u64;
                    let elem = self.dtype.size_in_bytes() as u64;
                    let routed_per_row = top_k
                        .saturating_mul(inter.saturating_mul(2).saturating_add(hidden))
                        .saturating_mul(elem);
                    MoeWorkspace {
                        routed_per_row,
                        gathered_per_row: 0,
                    }
                }
                None => MoeWorkspace::default(),
            },
        }
    }

    pub(crate) fn moe_forward_bytes(&self, rows: usize) -> u64 {
        self.moe_workspace().for_rows(rows)
    }

    /// What a request of `prompt` tokens that reaches `positions` positions, with the MTP head or
    /// without (`head`), keeps on this Qwen4 decoder and works with ([`qwen4::request_bytes`]);
    /// `None` for the others, or on overflow.
    pub(crate) fn qwen4_request_bytes(
        &self,
        prompt: usize,
        positions: usize,
        keep: usize,
        head: bool,
    ) -> Option<[u64; 2]> {
        qwen4::request_bytes(
            &self.cfg,
            self.cfg.qwen4.as_ref()?,
            self.dtype,
            [prompt, positions, keep],
            u64::try_from(self.per_rank_recurrent_state_bytes(1 + keep)).ok()?,
            head,
            |rows| self.moe_forward_bytes(rows),
        )
    }

    /// Per-device bytes [`new_static_cache`](Self::new_static_cache) preallocates for `capacity`
    /// positions on one rank (`1 / tp_size` of total KV heads).
    pub fn per_rank_static_kv_bytes(&self, capacity: usize) -> usize {
        let attention_layers = self
            .visits
            .iter()
            .copied()
            .filter(|&i| !self.cfg.is_linear(i))
            .count();
        StaticKvCache::buffer_bytes(
            attention_layers,
            1,
            (self.cfg.num_kv_heads.max(0) as usize) / self.tp_size(),
            self.cfg.head_dim.max(0) as usize,
            capacity,
            self.dtype,
        )
    }

    /// Bytes [`new_static_cache`](Self::new_static_cache) preallocates for `capacity` positions:
    /// K and V for every full-attention layer in the compute dtype across all ranks — the term
    /// admission charges for the preallocation (E6). Saturating.
    pub fn static_kv_bytes(&self, capacity: usize) -> usize {
        self.per_rank_static_kv_bytes(capacity)
            .saturating_mul(self.tp_size())
    }

    /// Per-device resident bytes allocated by `TreeGraphWorkspace` on one rank.
    pub fn per_rank_tree_graph_workspace_estimate_bytes(&self, kv_capacity: usize) -> usize {
        let max_rows = 1 + *TREE_GRAPH_BUCKETS.last().unwrap_or(&16);
        let conv_elem = self.dtype.size_in_bytes();
        let c = &self.cfg;
        let tp = self.tp_size();
        let conv_kernel = c.linear_conv_kernel_dim.max(1) as usize;
        let num_k_heads = (c.linear_num_key_heads.max(0) as usize) / tp;
        let head_k_dim = c.linear_key_head_dim.max(0) as usize;
        let num_v_heads = (c.linear_num_value_heads.max(0) as usize) / tp;
        let head_v_dim = c.linear_value_head_dim.max(0) as usize;
        let conv_dim = num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim;
        let replay = DeltaTreeWorkspace::compact_tree_replay_bytes(
            conv_kernel.saturating_sub(1),
            conv_dim,
            self.dtype,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            max_rows,
        );
        let conv_out = max_rows.saturating_mul(conv_dim).saturating_mul(conv_elem);
        let linear_layers = self
            .visits
            .iter()
            .copied()
            .filter(|&physical| self.cfg.is_linear(physical))
            .count();
        let delta_bytes = replay
            .saturating_add(conv_out)
            .saturating_mul(linear_layers);
        let attn_mask_bytes = max_rows
            .saturating_mul(kv_capacity)
            .saturating_mul(conv_elem);
        let u32_bytes = DType::U32.size_in_bytes();
        let staging_bytes = max_rows
            .saturating_mul(5usize.saturating_add(max_rows))
            .saturating_add(4)
            .saturating_mul(u32_bytes);
        delta_bytes
            .saturating_add(attn_mask_bytes)
            .saturating_add(staging_bytes)
    }

    /// Select which KV cache [`StepModel::new_cache_for`] builds: [`KvCacheKind::Static`] (the
    /// default) or [`KvCacheKind::Growing`] — the reference `AttnKv` path, kept selectable as the
    /// parity oracle.
    pub fn set_step_kv_cache(&mut self, kind: KvCacheKind) {
        self.step_kv_cache = kind;
    }

    /// Which KV cache [`StepModel::new_cache_for`] builds.
    pub fn step_kv_cache(&self) -> KvCacheKind {
        self.step_kv_cache
    }

    /// Select how the growing `AttnKv` slots attend (story sc-24132): [`AttnFormulation::Gqa`]
    /// (the default — [`sdpa_gqa_causal`], the static cache's arithmetic, so the reference paths
    /// and the static cache are token-identical by construction) or [`AttnFormulation::Expanded`]
    /// (the pre-S4 `repeat_kv` + `sdpa` arithmetic, which reproduces the sealed pre-epic baseline's
    /// bits; a labelled comparison row, never the fast path). Applies to every growing-slot path —
    /// the reference `Decode` loop, the step driver with the growing cache selected, and the MTP
    /// loop's target verify. The static cache always attends un-expanded. An MTP head copies the
    /// target's formulation when it is built ([`Qwen35Mtp::set_attn_formulation`] changes it
    /// afterwards).
    pub fn set_attn_formulation(&mut self, formulation: AttnFormulation) {
        self.attn_formulation = formulation.selector();
    }

    /// How the growing `AttnKv` slots attend.
    pub fn attn_formulation(&self) -> AttnFormulation {
        self.attn_formulation
    }

    /// Select whether a static cache stages its positions on the device (sc-24441): RoPE tables
    /// from device positions, the full-attention K/V written at a device-held index and attended
    /// by the length-aware [`candle_quant_kernels::decode_attention()`], the DeltaNet checkpoint
    /// ring indexed on the device — the path a CUDA graph can replay, and the one the eager static
    /// path runs too, so graphs on and off are the same arithmetic. The process default
    /// ([`crate::primitives::DEVICE_POSITIONS_DEFAULT`]) turns it on on CUDA; off by
    /// default on the CPU (the host path serves), where it can be switched on to exercise the same
    /// logic. Applies to caches built afterwards, and only when the model supports it
    /// ([`Qwen35Model::device_positions_support`]).
    pub fn set_device_positions(&mut self, on: bool) {
        self.device_positions = on;
    }

    /// Whether static caches are asked to stage device positions (the setting).
    pub fn device_positions(&self) -> bool {
        self.device_positions
    }

    /// Why this decoder's step cannot run on device positions (`Ok` when it can): the
    /// length-aware attention takes F32/BF16 heads no wider than
    /// [`candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM`] and must compile on the device
    /// (`decode_attention_dtype`, `decode_attention_head_dim`, `decode_attention_unavailable`).
    pub fn device_positions_support(&self) -> std::result::Result<(), &'static str> {
        if self.stack.is_sequential() {
            return Err("sequential_layer_residency");
        }
        if !candle_quant_kernels::decode_attention::served_dtype(self.dtype) {
            return Err("decode_attention_dtype");
        }
        if self.cfg.head_dim.max(0) as usize > candle_quant_kernels::DECODE_ATTN_MAX_HEAD_DIM {
            return Err("decode_attention_head_dim");
        }
        if candle_quant_kernels::decode_attention::available(&self.device).is_err() {
            return Err("decode_attention_unavailable");
        }
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            if candle_quant_kernels::decode_attention::available(&tp.group.devices()[1]).is_err() {
                return Err("decode_attention_unavailable");
            }
        }
        Ok(())
    }

    /// What a request asking for `requested` reports (sc-24441):
    /// [`AttnFormulation::DecodeAttention`] when its cached decode / verify steps attend with the
    /// length-aware decode attention — the model's device positions are active and `requested`
    /// is un-expanded, the condition the model's `decode_start` takes it on under (the prompt
    /// prefill still attends [`AttnFormulation::Gqa`]); else `requested`. The reference loop's
    /// report reads this with the model's selector.
    pub fn decode_attention_formulation(&self, requested: AttnFormulation) -> AttnFormulation {
        if requested.selector() == AttnFormulation::Gqa && self.device_positions_active() {
            AttnFormulation::DecodeAttention
        } else {
            requested
        }
    }

    /// Whether a static cache built now stages device positions (the setting, and the model
    /// supports it).
    pub fn device_positions_active(&self) -> bool {
        self.device_positions && self.device_positions_support().is_ok()
    }

    /// The device the model's tensors live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The device the token embedding is held on, which may be the host beside a decoder on CUDA.
    pub fn token_embedding_device(&self) -> &Device {
        self.embed_tokens.device(&self.device)
    }

    fn run_tp2_scoped<T>(
        group: &crate::tp::TpGroup,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        group.fork_from_rank0()?;
        let out = body();
        let join = group.join_to_rank0();
        let watchdog = group.check_collective_error();
        match (out, join, watchdog) {
            (Ok(v), Ok(()), Ok(())) => Ok(v),
            (Err(e), _, _) => Err(e),
            (Ok(_), Err(e), _) => Err(e),
            (Ok(_), Ok(()), Err(e)) => Err(e),
        }
    }

    fn validate_cache_rank(&self, cache: &Qwen35Cache) -> Result<()> {
        if !std::sync::Arc::ptr_eq(&self.visits, &cache.owner)
            || cache.layers.len() != self.visits.len()
        {
            return Err(Error::Config(
                "Qwen35Cache: cache belongs to another decoder or has the wrong visit count".into(),
            ));
        }
        if let Some(paged) = &cache.paged_kv {
            if paged.num_layers() != self.full_attention_layers() {
                return Err(Error::Config(
                    "Qwen35Cache: paged KV layer count differs from the decoder schedule".into(),
                ));
            }
        }
        if self
            .visits
            .iter()
            .zip(&cache.layers)
            .any(|(&physical, slot)| {
                self.cfg.is_linear(physical) != matches!(slot, Qwen35LayerCache::Delta(_))
            })
        {
            return Err(Error::Config(
                "Qwen35Cache: attention kind differs from the physical layer at a cache visit"
                    .into(),
            ));
        }
        Ok(())
    }

    fn validate_cache(&self, cache: &Qwen35Cache) -> Result<()> {
        self.validate_cache_rank(cache)?;
        match (&self.stack, &cache.tp_rank1) {
            (Qwen35Stack::Tp2(_), Some(rank1)) => self.validate_cache_rank(rank1),
            (Qwen35Stack::Tp2(_), None) => Err(Error::Config(
                "Qwen35Cache: TP=2 decoder requires a TP=2 cache with rank-1 state".into(),
            )),
            (_, Some(_)) => Err(Error::Config(
                "Qwen35Cache: TP=2 cache cannot be used with a single-device decoder".into(),
            )),
            (_, None) => Ok(()),
        }
    }

    /// Run the decoder stack over `input_ids` `[B, S]` at sequence `offset`, returning the final
    /// hidden states `[B, S, hidden]` (before the final norm / lm_head).
    ///
    /// A cached decode / verify step (at most [`MAX_DEVICE_STEP_TOKENS`] tokens, past position
    /// zero) on a cache that stages device positions, at the cache's own position, runs the
    /// device-positions path (sc-24441): every position the step's kernels read — RoPE, KV
    /// write, attention length, ring slots — is device data, so the step replays as a CUDA
    /// graph. Anything else runs the host path, where a short cached step of a model with device
    /// positions still attends with the same length-aware attention (so the growing reference
    /// cache and the static path stay one arithmetic); both keep the cache's host-side state
    /// identical.
    fn hidden(&self, input_ids: &Tensor, cache: &mut Qwen35Cache, offset: i32) -> Result<Tensor> {
        self.hidden_checked(
            input_ids,
            cache,
            offset,
            &mut |_| Ok(()),
            &mut |_, _| Ok(()),
        )
    }

    /// [`Self::hidden`] with `check` before and after every decoder block and `tap` handed each
    /// decoder layer's output with its index (a block draft's target taps, SW-F360).
    fn hidden_checked(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
        tap: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.validate_cache(cache)?;
        check(input_ids)?;
        if let Some(qwen4) = &self.qwen4 {
            return Ok(self
                .streams_hidden_from_ids(qwen4, input_ids, cache, offset, check, KeptRows::None)?
                .0);
        }
        let s = input_ids.dim(1)?;
        if let Some(chunk) = qwen4::small_prefill_chunk() {
            if s > chunk && !cache.steps_on_device(s, offset) {
                self.validate_cache(cache)?;
                cache.begin_forward(s)?;
                let mut pieces = Vec::with_capacity(s.div_ceil(chunk));
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let ids_piece = input_ids.narrow(1, start, len)?;
                    let h = self
                        .embed_tokens
                        .forward(&ids_piece)?
                        .to_dtype(self.dtype)?;
                    let (cos, sin) = self.rope.cos_sin(
                        len as i32,
                        offset + start as i32,
                        self.dtype,
                        &self.device,
                    )?;
                    pieces
                        .push(self.hidden_from_embeds_checked(&h, &cos, &sin, cache, check, tap)?);
                }
                return Ok(Tensor::cat(&pieces, 1)?);
            }
        }
        let h = self.embed_tokens.forward(input_ids)?.to_dtype(self.dtype)?;
        let s = h.dim(1)?;
        if cache.steps_on_device(s, offset) {
            cache.stage_positions()?;
            cache.begin_forward(s)?;
            if let Qwen35Stack::Tp2(tp) = &self.stack {
                let Qwen35Cache {
                    layers: layers0,
                    positions: pos0,
                    tp_rank1,
                    ..
                } = cache;
                let pos0 = pos0.as_ref().expect("checked above");
                let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
                let pos1 = rank1
                    .positions
                    .as_ref()
                    .expect("TP=2 rank1 device positions");
                let (cos0, sin0) = self
                    .device_rope
                    .cos_sin(&pos0.rope_positions(s)?, self.dtype)?;
                return Self::run_tp2_scoped(&tp.group, || {
                    let (cos1, sin1) = tp
                        .rank1_device_rope
                        .cos_sin(&pos1.rope_positions(s)?, self.dtype)?;
                    let mut h0 = h;
                    let mut h1 = tp.group.broadcast_from_rank0(&h0)?;
                    for (i, &physical) in self.visits.iter().enumerate() {
                        check(&h0)?;
                        (h0, h1) = tp::forward_tp2_norms_layer(
                            &tp.group,
                            &tp.ranks[0][physical],
                            &tp.ranks[1][physical],
                            &h0,
                            &h1,
                            &cos0,
                            &sin0,
                            &cos1,
                            &sin1,
                            &mut layers0[i],
                            &mut rank1.layers[i],
                            self.attn_formulation,
                            Some(pos0),
                            Some(pos1),
                            None,
                            None,
                        )?;
                        check(&h0)?;
                        tap(i, &h0)?;
                    }
                    Ok(h0)
                });
            }
            let Qwen35Cache {
                layers, positions, ..
            } = cache;
            let positions = positions.as_ref().expect("checked above");
            let (cos, sin) = self
                .device_rope
                .cos_sin(&positions.rope_positions(s)?, self.dtype)?;
            let mut h = h;
            self.stack
                .run_visits(&self.visits, &self.cfg, |i, _physical, layer| {
                    check(&h)?;
                    h = layer.forward_with(
                        &h,
                        &cos,
                        &sin,
                        &mut layers[i],
                        self.attn_formulation,
                        Some(positions),
                        None,
                    )?;
                    check(&h)?;
                    tap(i, &h)?;
                    Ok(())
                })?;
            return Ok(h);
        }
        let (cos, sin) = self
            .rope
            .cos_sin(s as i32, offset, self.dtype, &self.device)?;
        self.hidden_from_embeds_checked(&h, &cos, &sin, cache, check, tap)
    }

    /// The decoder pass of a Qwen4 model over the tokens `ids`, whose embeddings and RoPE tables
    /// `input` makes for `(at, n)` of them. Returns the final mix `[1, S, hidden]`, which the LM
    /// head reads where the other decoders' passes return hidden states still to be normalized,
    /// and the rows `kept` asks for.
    ///
    /// A long prompt runs in pieces of [`qwen4::prefill_chunk`] tokens, so the attention masks and
    /// every layer's streams are never held for all of it. Between them a canceled request stops
    /// with [`Error::Canceled`], and its cache is of no further use.
    fn streams_hidden(
        &self,
        qwen4: &qwen4::Decoder,
        ids: &[u32],
        cache: &mut Qwen35Cache,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
        input: &dyn Fn(usize, usize) -> Result<(Tensor, Tensor, Tensor)>,
        kept: KeptRows<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.validate_cache(cache)?;
        // Continuous text/vision prefill enters here directly, outside a StepRequest.
        let exact_prefill =
            Self::should_serialize_qwen4_rows(self.exact_qwen4_rows, self.has_qwen4_adapter());
        let _prefill =
            (exact_prefill && cache.offset() == 0).then(|| crate::primitives::prefill_scope(true));
        cache.begin_forward(ids.len())?;
        let keep = cache.max_checkpoints;
        let Qwen35Cache {
            layers,
            paged_kv,
            qwen4: state,
            tp_rank1,
            ..
        } = cache;
        let state = state.as_mut().ok_or_else(DecoderLayer::mismatch)?;
        state.settle()?;
        if let Some(rank1) = tp_rank1.as_deref_mut() {
            if let Some(state1) = rank1.qwen4.as_mut() {
                state1.settle()?;
            }
        }
        let (mut mixed, mut rows) = (None, None);
        let (total, mut at) = (ids.len(), 0);
        let keep_rows = match kept {
            KeptRows::Taps(_, Some(keep)) => keep.min(total),
            _ => total,
        };
        // A prefix may have been saved at any token. A CUDA release-tier target must
        // produce the same state at that token on cold, restored, and continuous requests.
        let tile_size = qwen4::prefill_chunk();
        for tile in ids.chunks(tile_size) {
            check_canceled()?;
            let timed = part("embedding and RoPE tables", &self.device);
            let (embeds, cos, sin) = input(at, tile.len())?;
            drop(timed);
            let tables = qwen4.table_rows(&[&*state], &[tile], self.dtype, &self.device)?;
            // Embeddings, trig tables and n-gram rows depend only on absolute positions
            // and token history. Keep their batched host reads/uploads in either mode.
            let width = if exact_prefill { 1 } else { tile.len() };
            for (i, ids) in tile.chunks(width).enumerate() {
                check_canceled()?;
                let slice = |t: &Tensor| t.narrow(1, i * width, ids.len());
                let (embeds, cos, sin) = (slice(&embeds)?, slice(&cos)?, slice(&sin)?);
                let rows_in = tables
                    .iter()
                    .map(slice)
                    .collect::<candle_core::Result<Vec<_>>>()?;
                let mut taps = match kept {
                    KeptRows::Taps(layers, keep) => {
                        let from = total - keep.map_or(total, |k| k.min(total));
                        let n = (at + ids.len()).saturating_sub(from).min(ids.len());
                        (n > 0).then(|| Taps::new(layers, Some(n)))
                    }
                    _ => None,
                };
                let h = if let Qwen35Stack::Tp2(tp) = &self.stack {
                    let dev1 = &tp.group.devices()[1];
                    let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
                    let state1 = rank1.qwen4.as_mut().ok_or_else(DecoderLayer::mismatch)?;
                    let embeds1 = embeds.to_device(dev1)?;
                    let cos1 = cos.to_device(dev1)?;
                    let sin1 = sin.to_device(dev1)?;
                    let rows_in1 = rows_in
                        .iter()
                        .map(|t| t.to_device(dev1))
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    let mut step0 =
                        qwen4::Decoder::step_from_rows(vec![&mut *state], &[ids], keep, rows_in);
                    let mut step1 =
                        qwen4::Decoder::step_from_rows(vec![&mut *state1], &[ids], keep, rows_in1);
                    Self::run_tp2_scoped(&tp.group, || {
                        let mut h0 = qwen4::widen(&embeds, qwen4.streams)?;
                        let mut h1 = qwen4::widen(&embeds1, qwen4.streams)?;
                        for (i, &physical) in self.visits.iter().enumerate() {
                            let mut tap = |x: &Tensor| take_input(&mut taps, i, x);
                            check(&h0)?;
                            (h0, h1) = tp::forward_tp2_streams_one_layer(
                                &tp.group,
                                &tp.ranks[0][physical],
                                &tp.ranks[1][physical],
                                &h0,
                                &h1,
                                &cos,
                                &sin,
                                &cos1,
                                &sin1,
                                &mut layers[i],
                                &mut rank1.layers[i],
                                &mut step0,
                                &mut step1,
                                &mut tap,
                            )?;
                            check(&h0)?;
                        }
                        Ok(h0)
                    })?
                } else {
                    let mut step =
                        qwen4::Decoder::step_from_rows(vec![&mut *state], &[ids], keep, rows_in);
                    let mut h = qwen4::widen(&embeds, qwen4.streams)?;
                    let mut attn_idx = 0;
                    self.stack
                        .run_visits(&self.visits, &self.cfg, |i, physical, layer| {
                            let mut paged = None;
                            if !self.cfg.is_linear(physical) {
                                paged = paged_kv.as_mut().map(|kv| (kv, attn_idx));
                                attn_idx += 1;
                            }
                            let mut tap = |x: &Tensor| take_input(&mut taps, i, x);
                            check(&h)?;
                            h = layer.forward_streams_one(
                                &h,
                                &cos,
                                &sin,
                                &mut layers[i],
                                paged,
                                &mut step,
                                &mut tap,
                            )?;
                            check(&h)?;
                            Ok(())
                        })?;
                    h
                };
                store_prefill_rows(&mut mixed, qwen4.mixer.mix(&h)?, total, at)?;
                let retained = match (kept, taps) {
                    (KeptRows::Streams, _) => Some(h),
                    (_, Some(taps)) => Some(taps.finish(self.cfg.num_layers)?),
                    _ => None,
                };
                if let Some(retained) = retained {
                    store_prefill_rows(
                        &mut rows,
                        retained,
                        keep_rows,
                        at.saturating_sub(total - keep_rows),
                    )?;
                }
                at += ids.len();
            }
        }
        Ok((mixed.ok_or_else(DecoderLayer::mismatch)?, rows))
    }

    /// Prepare `cache` for a step of the tokens `ids` after its own ([`qwen4::Decoder::stage`]).
    fn stage_streams(
        &self,
        qwen4: &qwen4::Decoder,
        cache: &mut Qwen35Cache,
        ids: &[u32],
    ) -> Result<()> {
        cache.stage_positions()?;
        let embed = |ids: &[u32]| {
            let _timed = part("token embeddings", &self.device);
            self.embed_host_ids(ids, 1)
        };
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let Qwen35Cache {
                qwen4: state0,
                tp_rank1,
                ..
            } = cache;
            let state0 = state0.as_mut().ok_or_else(DecoderLayer::mismatch)?;
            let state1 = tp_rank1
                .as_deref_mut()
                .and_then(|r| r.qwen4.as_mut())
                .ok_or_else(DecoderLayer::mismatch)?;
            return qwen4.stage_pair(state0, state1, ids, embed, self.dtype, &tp.group);
        }
        let state = cache.qwen4.as_mut().ok_or_else(DecoderLayer::mismatch)?;
        qwen4.stage(state, ids, embed, self.dtype, &self.device)
    }

    /// [`streams_hidden`](Self::streams_hidden) of a step [`stage_streams`](Self::stage_streams)
    /// prepared: it reads nothing of the host and keeps no tensor it makes.
    fn streams_hidden_staged(
        &self,
        qwen4: &qwen4::Decoder,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
        kept: KeptRows<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let s = input_ids.dim(1)?;
        cache.begin_forward(s)?;
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let Qwen35Cache {
                layers: layers0,
                positions: Some(pos0),
                qwen4: Some(state0),
                tp_rank1: Some(rank1),
                ..
            } = cache
            else {
                return Err(DecoderLayer::mismatch());
            };
            let Qwen35Cache {
                layers: layers1,
                positions: Some(pos1),
                qwen4: Some(state1),
                ..
            } = rank1.as_mut()
            else {
                return Err(DecoderLayer::mismatch());
            };
            let fixed0 = state0.staged(s).ok_or_else(|| state0.not_staged(s))?;
            let fixed1 = state1.staged(s).ok_or_else(|| state1.not_staged(s))?;
            let mut taps = match kept {
                KeptRows::Taps(layers, keep) => Some(Taps::new(layers, keep)),
                _ => None,
            };
            let h0 = Self::run_tp2_scoped(&tp.group, || {
                let timed = part("RoPE tables", &self.device);
                let (cos0, sin0) = self
                    .device_rope
                    .cos_sin(&pos0.rope_positions(s)?, self.dtype)?;
                let (cos1, sin1) = tp
                    .rank1_device_rope
                    .cos_sin(&pos1.rope_positions(s)?, self.dtype)?;
                let mut h0 = qwen4::widen(&fixed0.embeds(s)?, qwen4.streams)?;
                let mut h1 = qwen4::widen(&fixed1.embeds(s)?, qwen4.streams)?;
                drop(timed);
                let vis0 = fixed0.visible(s)?;
                let vis1 = fixed1.visible(s)?;
                let mut at = [0, 0];
                for (i, &physical) in self.visits.iter().enumerate() {
                    let mut tap = |x: &Tensor| take_input(&mut taps, i, x);
                    check(&h0)?;
                    (h0, h1) = tp::forward_tp2_streams_at_layer(
                        &tp.group,
                        &tp.ranks[0][physical],
                        &tp.ranks[1][physical],
                        &h0,
                        &h1,
                        &cos0,
                        &sin0,
                        &cos1,
                        &sin1,
                        &mut layers0[i],
                        &mut layers1[i],
                        pos0,
                        pos1,
                        fixed0,
                        fixed1,
                        vis0.as_ref(),
                        vis1.as_ref(),
                        &mut at,
                        &mut tap,
                    )?;
                    check(&h0)?;
                }
                Ok(h0)
            })?;
            let mixed = qwen4.mixer.mix(&h0)?;
            state0.advance(s)?;
            state1.advance(s)?;
            let rows = match (kept, taps) {
                (KeptRows::Streams, _) => Some(h0),
                (_, taps) => taps.map(|t| t.finish(self.cfg.num_layers)).transpose()?,
            };
            return Ok((mixed, rows));
        }
        let Qwen35Cache {
            layers,
            positions: Some(positions),
            qwen4: Some(state),
            ..
        } = cache
        else {
            return Err(DecoderLayer::mismatch());
        };
        let fixed = state.staged(s).ok_or_else(|| state.not_staged(s))?;
        let timed = part("RoPE tables", &self.device);
        let (cos, sin) = self
            .device_rope
            .cos_sin(&positions.rope_positions(s)?, self.dtype)?;
        let mut h = qwen4::widen(&fixed.embeds(s)?, qwen4.streams)?;
        drop(timed);
        let visible = fixed.visible(s)?;
        let mut at = [0, 0];
        let mut taps = match kept {
            KeptRows::Taps(layers, keep) => Some(Taps::new(layers, keep)),
            _ => None,
        };
        self.stack
            .run_visits(&self.visits, &self.cfg, |i, _physical, layer| {
                let mut tap = |x: &Tensor| take_input(&mut taps, i, x);
                check(&h)?;
                h = layer.forward_streams_at(
                    &h,
                    &cos,
                    &sin,
                    &mut layers[i],
                    positions,
                    fixed,
                    visible.as_ref(),
                    &mut at,
                    &mut tap,
                )?;
                check(&h)?;
                Ok(())
            })?;
        let mixed = qwen4.mixer.mix(&h)?;
        state.advance(s)?;
        let rows = match (kept, taps) {
            (KeptRows::Streams, _) => Some(h),
            (_, taps) => taps.map(|t| t.finish(self.cfg.num_layers)).transpose()?,
        };
        Ok((mixed, rows))
    }

    /// The decoder pass over token ids `[1, S]`. The lookup table is read on the host: a caller that
    /// has the ids there stages them ([`Qwen35Cache::set_prompt_ids`]), and a step that sampled on
    /// the device waits for its tokens here, unless the step was prepared already
    /// ([`StepModel::stage_step`]).
    fn streams_hidden_from_ids(
        &self,
        qwen4: &qwen4::Decoder,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
        kept: KeptRows<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, s) = input_ids.dims2()?;
        if b != 1 {
            return Err(qwen4::unsupported(
                "a batch of several sequences in one cache",
            ));
        }
        let staged = cache.qwen4.as_mut().and_then(|q| q.take_staged_ids(s));
        let on_device = cache.steps_on_device(s, offset);
        let prepared = cache.qwen4.as_ref().is_some_and(|q| q.staged(s).is_some());
        if on_device && staged.is_none() && prepared {
            return self.streams_hidden_staged(qwen4, input_ids, cache, check, kept);
        }
        let ids = match staged {
            Some(ids) => ids,
            None => {
                let _timed = part("read of the sampled id", &self.device);
                host_ids(input_ids)?
            }
        };
        if on_device {
            self.stage_streams(qwen4, cache, &ids)?;
            return self.streams_hidden_staged(qwen4, input_ids, cache, check, kept);
        }
        let input = |at: usize, n: usize| {
            let (cos, sin) =
                self.rope
                    .cos_sin(n as i32, offset + at as i32, self.dtype, &self.device)?;
            Ok((self.embed_host_ids(&ids[at..at + n], 1)?, cos, sin))
        };
        self.streams_hidden(qwen4, &ids, cache, check, &input, kept)
    }

    /// [`streams_hidden`](Self::streams_hidden) over a multimodal prompt's embeddings, whose token
    /// ids the caller staged ([`Qwen35Cache::set_prompt_ids`]).
    fn streams_hidden_from_embeds(
        &self,
        qwen4: &qwen4::Decoder,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        kept: KeptRows<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.validate_cache(cache)?;
        let n = embeds.dim(1)?;
        if positions.iter().any(|axis| axis.len() != n) {
            return Err(Error::Msg(format!(
                "Qwen4: {n} prompt embeddings under {:?} M-RoPE positions",
                positions.map(<[i32]>::len)
            )));
        }
        let staged = cache.qwen4.as_mut().and_then(|q| q.take_staged_ids(n));
        let ids = staged.ok_or_else(|| {
            Error::Msg(format!(
                "Qwen4: the token ids of {n} prompt embeddings were not given \
                 (Qwen35Cache::set_prompt_ids)"
            ))
        })?;
        let embeds = embeds.to_dtype(self.dtype)?;
        let input = |at: usize, n: usize| {
            let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
                positions.map(|axis| &axis[at..at + n]),
                self.cfg.mrope_section_resolved(),
                self.dtype,
                &self.device,
            )?;
            Ok((embeds.narrow(1, at, n)?, cos, sin))
        };
        self.streams_hidden(qwen4, &ids, cache, &mut |_| Ok(()), &input, kept)
    }

    /// The step start a short cached step attends from with the length-aware decode attention
    /// on an ordinary (growing, or static without device positions) cache — `Some` exactly when
    /// this model's static caches stage device positions, the growing slots attend un-expanded
    /// ([`AttnFormulation::Gqa`]) and the step is a cached decode / verify step (sc-24441).
    fn decode_start(&self, cache: &Qwen35Cache, s: usize) -> Result<Option<Tensor>> {
        if cache.paged_kv.is_some()
            || s > MAX_DEVICE_STEP_TOKENS
            || cache.offset() <= 0
            || crate::primitives::in_prefill()
            || self.attn_formulation != AttnFormulation::Gqa
            || !self.device_positions_active()
        {
            return Ok(None);
        }
        Ok(Some(Tensor::new(&[cache.offset() as u32], &self.device)?))
    }

    /// Run the decoder stack over precomputed input `embeds` `[B, S, hidden]` with the given RoPE
    /// tables, returning the final hidden states `[B, S, hidden]`. The token-id path ([`Self::hidden`])
    /// and the multimodal embeds path ([`Self::decode_logits_from_embeds`]) share this.
    fn hidden_from_embeds(
        &self,
        embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35Cache,
    ) -> Result<Tensor> {
        self.hidden_from_embeds_checked(
            embeds,
            cos,
            sin,
            cache,
            &mut |_| Ok(()),
            &mut |_, _| Ok(()),
        )
    }

    fn hidden_from_embeds_checked(
        &self,
        embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35Cache,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
        tap: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.validate_cache(cache)?;
        check(embeds)?;
        let decode_start = self.decode_start(cache, embeds.dim(1)?)?;
        cache.begin_forward(embeds.dim(1)?)?;
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let dev1 = &tp.group.devices()[1];
            let cos1 = cos.to_device(dev1)?;
            let sin1 = sin.to_device(dev1)?;
            let start1 = decode_start
                .as_ref()
                .map(|s| s.to_device(dev1))
                .transpose()?;
            let Qwen35Cache {
                layers: layers0,
                tp_rank1,
                ..
            } = cache;
            let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
            return Self::run_tp2_scoped(&tp.group, || {
                let mut h0 = embeds.clone();
                let mut h1 = tp.group.broadcast_from_rank0(&h0)?;
                for (i, &physical) in self.visits.iter().enumerate() {
                    check(&h0)?;
                    (h0, h1) = tp::forward_tp2_norms_layer(
                        &tp.group,
                        &tp.ranks[0][physical],
                        &tp.ranks[1][physical],
                        &h0,
                        &h1,
                        cos,
                        sin,
                        &cos1,
                        &sin1,
                        &mut layers0[i],
                        &mut rank1.layers[i],
                        self.attn_formulation,
                        None,
                        None,
                        decode_start.as_ref(),
                        start1.as_ref(),
                    )?;
                    check(&h0)?;
                    tap(i, &h0)?;
                }
                Ok(h0)
            });
        }
        let mut h = embeds.clone();
        let Qwen35Cache {
            layers, paged_kv, ..
        } = cache;
        let mut attn_idx = 0usize;
        self.stack
            .run_visits(&self.visits, &self.cfg, |i, physical, layer| {
                let paged = if !self.cfg.is_linear(physical) {
                    let idx = attn_idx;
                    attn_idx += 1;
                    paged_kv.as_mut().map(|p| (p, idx))
                } else {
                    None
                };
                check(&h)?;
                h = layer.forward_with_paged(
                    &h,
                    cos,
                    sin,
                    &mut layers[i],
                    self.attn_formulation,
                    None,
                    decode_start.as_ref(),
                    paged,
                )?;
                check(&h)?;
                tap(i, &h)?;
                Ok(())
            })?;
        Ok(h)
    }

    /// Final target RMSNorm. Its output is both the LM-head input and the target hidden state paired
    /// with the next token embedding by Qwen3.8's MTP predictor.
    fn normalize(&self, h: &Tensor) -> Result<Tensor> {
        match &self.norm {
            Some(norm) => rms_norm(h, norm, self.eps),
            None => Ok(h.clone()),
        }
    }

    /// Shared `lm_head` projection over already normalized hidden states.
    fn project_normalized(&self, h: &Tensor) -> Result<Tensor> {
        let _timed = part("LM head", &self.device);
        self.lm_head
            .as_ref()
            .ok_or_else(|| {
                Error::Config(
                    "Qwen35Model was loaded headless; vocabulary logits are unavailable".into(),
                )
            })?
            .forward(h)
    }

    /// Final RMSNorm + `lm_head` over hidden states `[B, n, hidden]` → logits `[B, n, vocab]`.
    fn project(&self, h: &Tensor) -> Result<Tensor> {
        self.project_normalized(&self.normalize(h)?)
    }

    /// Project the **last** position of `h` `[B, S, hidden]` → logits `[B, vocab]`.
    fn project_last(&self, h: &Tensor) -> Result<Tensor> {
        let (b, s, _) = h.dims3()?;
        let last = h.narrow(1, s - 1, 1)?.contiguous()?; // [b,1,hidden]
        let logits = self.project(&last)?; // [b,1,vocab]
        Ok(logits.reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// Run the decoder over `input_ids` `[B, S]` at sequence `offset`, returning logits for **every**
    /// position `[B, S, vocab]`.
    pub fn forward(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Tensor> {
        let h = self.hidden(input_ids, cache, offset)?;
        self.project(&h)
    }

    /// Final RMS-normalized decoder states `[B, S, hidden]`, without a vocabulary projection.
    /// Use an individual unpadded prompt with a fresh cache for text-encoder inference.
    pub fn forward_hidden(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Tensor> {
        self.forward_hidden_checked(input_ids, cache, offset, &mut |_| Ok(()))
    }

    /// Final-normalized headless states with cooperative checks before/after every decoder block
    /// and final norm. Any error resets KV/recurrent state, allowing clean prompt reentry.
    /// The callback uses engine errors and may return [`Error::Canceled`].
    pub fn forward_hidden_checked(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
        check: &mut dyn FnMut(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        // A caller can supply another decoder's cache. Preserve it even though
        // a canceled or failed forward on our own cache must reset its state.
        self.validate_cache(cache)?;
        let result = (|| {
            let h = self.hidden_checked(input_ids, cache, offset, check, &mut |_, _| Ok(()))?;
            check(&h)?;
            let hidden = self.normalize(&h)?;
            check(&hidden)?;
            Ok(hidden)
        })();
        if result.is_err() {
            cache.reset();
        }
        result
    }

    /// Target verification output for Qwen3.8 MTP: logits and final-normalized target hidden states
    /// for every input position. Both tensors retain the `[B, S, ...]` sequence axis.
    pub fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<(Tensor, Tensor)> {
        let (normed, hidden) = self.mtp_hidden(input_ids, cache, offset)?;
        Ok((self.project_normalized(&normed)?, hidden))
    }

    /// The rows the LM head reads and the rows an MTP head continues: one tensor, except that a
    /// Qwen4 head continues the residual streams rather than their mix.
    fn mtp_hidden(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<(Tensor, Tensor)> {
        let out = match &self.qwen4 {
            Some(qwen4) => {
                self.validate_cache(cache)?;
                let (check, kept) = (&mut |_: &Tensor| Ok(()), KeptRows::Streams);
                self.streams_hidden_from_ids(qwen4, input_ids, cache, offset, check, kept)?
            }
            None => (
                self.normalize(&self.hidden(input_ids, cache, offset)?)?,
                None,
            ),
        };
        Ok(Self::with_mtp_rows(out))
    }

    fn with_mtp_rows((normed, streams): (Tensor, Option<Tensor>)) -> (Tensor, Tensor) {
        let hidden = streams.unwrap_or_else(|| normed.clone());
        (normed, hidden)
    }

    /// The LM head over the last of the already normalized rows `[B, S, hidden]`: `[B, vocab]`.
    fn project_normalized_last(&self, normed: &Tensor) -> Result<Tensor> {
        let (b, s, _) = normed.dims3()?;
        let last = normed.narrow(1, s - 1, 1)?.contiguous()?;
        Ok(self
            .project_normalized(&last)?
            .reshape((b, self.cfg.vocab_size as usize))?)
    }

    /// MTP prompt prefill keeps every normalized hidden row for predictor alignment, while only
    /// the final row needs target logits for the first sample.
    pub fn prefill_with_hidden(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<(Tensor, Tensor)> {
        let (normed, hidden) = self.mtp_hidden(input_ids, cache, offset)?;
        Ok((self.project_normalized_last(&normed)?, hidden))
    }

    /// Run the decoder and return logits for the **last** position only, `[B, vocab]` — the decode
    /// contract (prefill + single-token decode).
    pub fn decode_logits(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
    ) -> Result<Tensor> {
        if self.qwen4.is_none() {
            let s = input_ids.dim(1)?;
            if let Some(chunk) = qwen4::small_prefill_chunk() {
                if s > chunk && !cache.steps_on_device(s, offset) {
                    self.validate_cache(cache)?;
                    cache.begin_forward(s)?;
                    let mut last_h = None;
                    for start in (0..s).step_by(chunk) {
                        if start > 0 {
                            check_canceled()?;
                        }
                        let len = (s - start).min(chunk);
                        let ids_piece = input_ids.narrow(1, start, len)?;
                        let h = self
                            .embed_tokens
                            .forward(&ids_piece)?
                            .to_dtype(self.dtype)?;
                        let (cos, sin) = self.rope.cos_sin(
                            len as i32,
                            offset + start as i32,
                            self.dtype,
                            &self.device,
                        )?;
                        last_h = Some(self.hidden_from_embeds(&h, &cos, &sin, cache)?);
                    }
                    let last_h = last_h
                        .ok_or_else(|| Error::Msg("qwen3_5 decode_logits: empty prompt".into()))?;
                    return self.project_last(&last_h);
                }
            }
        }
        let h = self.hidden(input_ids, cache, offset)?;
        self.project_last(&h)
    }

    /// Batched forward for continuous batching (`Throughput` mode): embeddings, layer projections,
    /// MLPs, Gated DeltaNet conv/recurrences, and `lm_head` run batched over `input_ids` `[b, s]`
    /// while each sequence keeps its own `DeltaNetCache` and `PagedKvCache` inside `caches`.
    pub fn decode_logits_per_seq(
        &self,
        input_ids: &Tensor,
        caches: &mut [&mut Qwen35Cache],
        positions: &[i32],
    ) -> Result<Tensor> {
        if !self.is_continuous_capable() {
            return Err(Error::Unsupported(
                "Qwen35Model::decode_logits_per_seq requires a continuous-capable decoder".into(),
            ));
        }
        let (b, s) = input_ids.dims2()?;
        if b == 0 || s == 0 {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: expected non-empty [b, s], got [{b}, {s}]"
            )));
        }
        if caches.len() != b {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != b * s {
            return Err(Error::Msg(format!(
                "decode_logits_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        for c in caches.iter() {
            self.validate_cache(c)?;
            if self.full_attention_layers() > 0 && c.paged_kv.is_none() {
                return Err(Error::Config(
                    "Qwen35Model::decode_logits_per_seq requires paged caches built with \
                     new_paged_cache"
                        .into(),
                ));
            }
        }
        let plan = {
            let mut paged: Vec<&mut PagedKvCache> = caches
                .iter_mut()
                .filter_map(|c| c.paged_kv.as_mut())
                .collect();
            if !paged.is_empty() {
                if !paged
                    .windows(2)
                    .all(|w| Rc::ptr_eq(w[0].pool(), w[1].pool()))
                {
                    return Err(Error::Config(
                        "Qwen35Model::decode_logits_per_seq requires all paged caches to share \
                         one BlockPool"
                            .into(),
                    ));
                }
                let nkv = self.cfg.num_kv_heads.max(0) as usize;
                let hd = self.cfg.head_dim.max(0) as usize;
                paged[0].ensure_pool_store(nkv, hd, self.dtype, &self.device)?;
                for p in paged.iter_mut() {
                    p.reserve_step(s)?;
                }
                Some(ThroughputGather::build(&paged, nkv, hd, &self.device)?)
            } else {
                None
            }
        };

        let (cos, sin) = self.rope.cos_sin_at(positions, self.dtype, &self.device)?;
        let rd = self.rope.dim();
        let cos = cos.reshape((b, s, rd))?;
        let sin = sin.reshape((b, s, rd))?;
        let keep = caches.iter().map(|c| c.max_checkpoints).max().unwrap_or(0);
        let (mut slots, mut paged, mut states) = (Vec::new(), Vec::new(), Vec::new());
        for cache in caches.iter_mut() {
            slots.push(&mut cache.layers);
            paged.extend(&mut cache.paged_kv);
            states.extend(&mut cache.qwen4);
        }
        let (mut h, mut step) = match &self.qwen4 {
            Some(qwen4) => {
                // Every slot gives its ids up, also when another has none: kept ones would be taken
                // for those of its next forward.
                let staged = states.iter_mut().map(|state| state.take_staged_ids(s));
                let staged: Vec<_> = staged.collect();
                let ids = match staged.into_iter().collect::<Option<Vec<_>>>() {
                    Some(ids) => ids.concat(),
                    None => host_ids(input_ids)?,
                };
                let h = qwen4::widen(&self.embed_host_ids(&ids, b)?, qwen4.streams)?;
                let ids = ids.chunks(s).collect::<Vec<_>>();
                let step = qwen4.step(states, &ids, keep, self.dtype, &self.device)?;
                (h, Some(step))
            }
            None => (self.embed_input_ids(input_ids)?, None),
        };
        let mut attn_idx = 0usize;
        self.stack
            .run_visits(&self.visits, &self.cfg, |i, physical, layer| {
                if self.cfg.is_linear(physical) {
                    let mut deltas: Vec<&mut DeltaNetCache> = slots
                        .iter_mut()
                        .map(|layers| match &mut layers[i] {
                            Qwen35LayerCache::Delta(dc) => Ok(&mut **dc),
                            _ => Err(Error::Msg("qwen3_5: expected DeltaNetCache slot".into())),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    h = layer.forward_per_seq_delta(
                        &h,
                        &cos,
                        &sin,
                        &mut deltas,
                        step.as_mut(),
                        &mut |_| Ok(()),
                    )?;
                } else {
                    let idx = attn_idx;
                    attn_idx += 1;
                    let gather = plan
                        .as_ref()
                        .ok_or_else(|| Error::Msg("qwen3_5: missing ThroughputGather".into()))?;
                    h = layer.forward_per_seq_attn(
                        &h,
                        &cos,
                        &sin,
                        &paged,
                        gather,
                        idx,
                        step.as_mut(),
                        &mut |_| Ok(()),
                    )?;
                }
                Ok(())
            })?;
        if let Some(qwen4) = &self.qwen4 {
            h = qwen4.mixer.mix(&h.narrow(1, s - 1, 1)?)?;
        }
        self.project_last(&h)
    }

    /// Batched speculative verification forward over `[B, S]` token ids with independent
    /// per-sequence paged [`Qwen35Cache`]s and explicit RoPE positions `[B * S]` (SW-7432).
    ///
    /// Returns all-position logits `[B, S, vocab]` plus optional MTP hidden rows (`[B, S, hidden]`
    /// or Qwen4 residual streams) and/or concatenated layer taps (`[B, S, layers.len() * hidden]`).
    pub(crate) fn verify_per_seq(
        &self,
        input_ids: &Tensor,
        caches: &mut [&mut Qwen35Cache],
        positions: &[i32],
        want_mtp_hidden: bool,
        tap_layers: Option<&[usize]>,
    ) -> Result<PerSeqVerifyOutput> {
        if !self.is_continuous_capable() {
            return Err(Error::Unsupported(
                "Qwen35Model::verify_per_seq requires a continuous-capable decoder".into(),
            ));
        }
        let (b, s) = input_ids.dims2()?;
        if b == 0 || s == 0 {
            return Err(Error::Msg(format!(
                "verify_per_seq: expected non-empty [b, s], got [{b}, {s}]"
            )));
        }
        if caches.len() != b {
            return Err(Error::Msg(format!(
                "verify_per_seq: {} caches for a batch of {b}",
                caches.len()
            )));
        }
        if positions.len() != b * s {
            return Err(Error::Msg(format!(
                "verify_per_seq: {} positions for a {b}x{s} step",
                positions.len()
            )));
        }
        for c in caches.iter() {
            self.validate_cache(c)?;
            if self.full_attention_layers() > 0 && c.paged_kv.is_none() {
                return Err(Error::Config(
                    "Qwen35Model::verify_per_seq requires paged caches built with \
                     new_paged_cache_with_checkpoints"
                        .into(),
                ));
            }
        }
        let plan = {
            let mut paged: Vec<&mut PagedKvCache> = caches
                .iter_mut()
                .filter_map(|c| c.paged_kv.as_mut())
                .collect();
            if !paged.is_empty() {
                if !paged
                    .windows(2)
                    .all(|w| Rc::ptr_eq(w[0].pool(), w[1].pool()))
                {
                    return Err(Error::Config(
                        "Qwen35Model::verify_per_seq requires all paged caches to share \
                         one BlockPool"
                            .into(),
                    ));
                }
                let nkv = self.cfg.num_kv_heads.max(0) as usize;
                let hd = self.cfg.head_dim.max(0) as usize;
                paged[0].ensure_pool_store(nkv, hd, self.dtype, &self.device)?;
                for p in paged.iter_mut() {
                    p.reserve_step(s)?;
                }
                Some(ThroughputGather::build(&paged, nkv, hd, &self.device)?)
            } else {
                None
            }
        };

        let (cos, sin) = self.rope.cos_sin_at(positions, self.dtype, &self.device)?;
        let rd = self.rope.dim();
        let cos = cos.reshape((b, s, rd))?;
        let sin = sin.reshape((b, s, rd))?;
        let keep = caches.iter().map(|c| c.max_checkpoints).max().unwrap_or(0);
        let (mut slots, mut paged, mut states) = (Vec::new(), Vec::new(), Vec::new());
        for cache in caches.iter_mut() {
            slots.push(&mut cache.layers);
            paged.extend(&mut cache.paged_kv);
            states.extend(&mut cache.qwen4);
        }
        let (mut h, mut step) = match &self.qwen4 {
            Some(qwen4) => {
                let staged = states.iter_mut().map(|state| state.take_staged_ids(s));
                let staged: Vec<_> = staged.collect();
                let ids = match staged.into_iter().collect::<Option<Vec<_>>>() {
                    Some(ids) => ids.concat(),
                    None => host_ids(input_ids)?,
                };
                let h = qwen4::widen(&self.embed_host_ids(&ids, b)?, qwen4.streams)?;
                let ids = ids.chunks(s).collect::<Vec<_>>();
                let step = qwen4.step(states, &ids, keep, self.dtype, &self.device)?;
                (h, Some(step))
            }
            None => (self.embed_input_ids(input_ids)?, None),
        };
        let mut taps = tap_layers.map(|layers| Taps::new(layers, None));
        let is_qwen4 = self.qwen4.is_some();
        let mut attn_idx = 0usize;
        self.stack
            .run_visits(&self.visits, &self.cfg, |i, physical, layer| {
                let mut stream_tap = |x: &Tensor| {
                    if is_qwen4 {
                        take_input(&mut taps, i, x)?;
                    }
                    Ok(())
                };
                if self.cfg.is_linear(physical) {
                    let mut deltas: Vec<&mut DeltaNetCache> = slots
                        .iter_mut()
                        .map(|layers| match &mut layers[i] {
                            Qwen35LayerCache::Delta(dc) => Ok(&mut **dc),
                            _ => Err(Error::Msg("qwen3_5: expected DeltaNetCache slot".into())),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    h = layer.forward_per_seq_delta(
                        &h,
                        &cos,
                        &sin,
                        &mut deltas,
                        step.as_mut(),
                        &mut stream_tap,
                    )?;
                } else {
                    let idx = attn_idx;
                    attn_idx += 1;
                    let gather = plan
                        .as_ref()
                        .ok_or_else(|| Error::Msg("qwen3_5: missing ThroughputGather".into()))?;
                    h = layer.forward_per_seq_attn(
                        &h,
                        &cos,
                        &sin,
                        &paged,
                        gather,
                        idx,
                        step.as_mut(),
                        &mut stream_tap,
                    )?;
                }
                if !is_qwen4 {
                    if let Some(t) = taps.as_mut() {
                        t.take(i, &h)?;
                    }
                }
                Ok(())
            })?;
        let tapped_hidden = taps.map(|t| t.finish(self.cfg.num_layers)).transpose()?;
        let (logits, mtp_hidden) = match &self.qwen4 {
            Some(qwen4) => {
                let mixed = qwen4.mixer.mix(&h)?;
                let normed = self.normalize(&mixed)?;
                let logits = self.project_normalized(&normed)?;
                (logits, want_mtp_hidden.then_some(h))
            }
            None => {
                let normed = self.normalize(&h)?;
                let logits = self.project_normalized(&normed)?;
                (logits, want_mtp_hidden.then_some(normed))
            }
        };
        Ok(PerSeqVerifyOutput {
            logits,
            mtp_hidden,
            tapped_hidden,
        })
    }

    /// A block draft's target forward (SW-F360): the logits of `scope` and the rows of decoder
    /// `layers` (0-based, in that order) that the draft reads ([`core_llm::BlockDraftFamily`]),
    /// concatenated `[B, n, layers × hidden]`, at most the last
    /// `keep` rows of them (the draft's context window — a long prefill never holds every prompt
    /// row's taps). The cache advances exactly as [`Self::forward`]'s.
    pub fn forward_tapped(
        &self,
        input_ids: &Tensor,
        cache: &mut Qwen35Cache,
        offset: i32,
        layers: &[usize],
        keep: Option<usize>,
        scope: LogitsScope,
    ) -> Result<(Tensor, Tensor)> {
        let check = &mut |_: &Tensor| Ok(());
        let (h, taps) = match &self.qwen4 {
            Some(qwen4) => {
                self.validate_cache(cache)?;
                let kept = KeptRows::Taps(layers, keep);
                let (h, taps) =
                    self.streams_hidden_from_ids(qwen4, input_ids, cache, offset, check, kept)?;
                (h, taps.ok_or_else(DecoderLayer::mismatch)?)
            }
            None => {
                let s = input_ids.dim(1)?;
                if let Some(chunk) = qwen4::small_prefill_chunk() {
                    if s > chunk && !cache.steps_on_device(s, offset) {
                        self.validate_cache(cache)?;
                        cache.begin_forward(s)?;
                        let from = s - keep.map_or(s, |k| k.min(s));
                        let mut hidden_pieces = Vec::new();
                        let mut tap_pieces = Vec::new();
                        for start in (0..s).step_by(chunk) {
                            if start > 0 {
                                check_canceled()?;
                            }
                            let len = (s - start).min(chunk);
                            let ids_piece = input_ids.narrow(1, start, len)?;
                            let h0 = self
                                .embed_tokens
                                .forward(&ids_piece)?
                                .to_dtype(self.dtype)?;
                            let (cos, sin) = self.rope.cos_sin(
                                len as i32,
                                offset + start as i32,
                                self.dtype,
                                &self.device,
                            )?;
                            let n = (start + len).saturating_sub(from).min(len);
                            let mut piece_taps = (n > 0).then(|| Taps::new(layers, Some(n)));
                            let h_piece = self.hidden_from_embeds_checked(
                                &h0,
                                &cos,
                                &sin,
                                cache,
                                check,
                                &mut |i, h| {
                                    if let Some(t) = piece_taps.as_mut() {
                                        t.take(i, h)?;
                                    }
                                    Ok(())
                                },
                            )?;
                            if let Some(t) = piece_taps {
                                tap_pieces.push(t.finish(self.cfg.num_layers)?);
                            }
                            if scope == LogitsScope::All || start + len == s {
                                hidden_pieces.push(h_piece);
                            }
                        }
                        let h = if hidden_pieces.len() == 1 {
                            hidden_pieces.remove(0)
                        } else {
                            Tensor::cat(&hidden_pieces, 1)?
                        };
                        let taps = if tap_pieces.len() == 1 {
                            tap_pieces.remove(0)
                        } else {
                            Tensor::cat(&tap_pieces, 1)?
                        };
                        (h, taps)
                    } else {
                        let mut taps = Taps::new(layers, keep);
                        let h =
                            self.hidden_checked(input_ids, cache, offset, check, &mut |i, h| {
                                taps.take(i, h)
                            })?;
                        (h, taps.finish(self.cfg.num_layers)?)
                    }
                } else {
                    let mut taps = Taps::new(layers, keep);
                    let h = self.hidden_checked(input_ids, cache, offset, check, &mut |i, h| {
                        taps.take(i, h)
                    })?;
                    (h, taps.finish(self.cfg.num_layers)?)
                }
            }
        };
        let logits = match scope {
            LogitsScope::Last => self.project_last(&h)?,
            LogitsScope::All => self.project(&h)?,
        };
        Ok((logits, taps))
    }

    /// The tapped decoder over a fused multimodal prompt (SW-7198, E7): the prompt's decoder input
    /// `embeds` `[1, S, hidden]` — the vision encoder's rows already spliced in — run under their
    /// explicit three-axis M-RoPE `positions` with the DeepStack features added after the first
    /// layers, exactly as [`Self::prefill_from_embeds_deepstack_with_hidden`] (the MTP multimodal
    /// prefill) runs them. Returns the last position's logits `[1, vocab]` and the tapped rows of
    /// [`Self::forward_tapped`] — image positions included, the last `keep` of them. A layer's tap
    /// is the residual stream the next layer reads, so a DeepStack layer's tap carries its fused
    /// features (MLX's `prefill_tapped_from_embeds_with_deepstack`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tapped_from_embeds_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
        layers: &[usize],
        keep: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        if self.qwen4.is_some() {
            let kept = KeptRows::Taps(layers, keep);
            let (h, taps) = self.hidden_from_embeds_deepstack(
                embeds,
                positions,
                cache,
                visual_pos_mask,
                deepstack,
                kept,
            )?;
            let taps = taps.ok_or_else(DecoderLayer::mismatch)?;
            return Ok((self.project_last(&h)?, taps));
        }
        self.validate_cache(cache)?;
        // A prompt prefill (sc-24446): the linear layers ring only its final state.
        let _prefill = crate::primitives::prefill_scope(true);
        let h0 = embeds.to_dtype(self.dtype)?;
        let s = h0.dim(1)?;
        if let Some(chunk) = qwen4::small_prefill_chunk() {
            if s > chunk {
                cache.begin_forward(s)?;
                let from = s - keep.map_or(s, |k| k.min(s));
                let mut vis_offset = 0usize;
                let mut last_h = None;
                let mut tap_pieces = Vec::new();
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let end = start + len;
                    let pos_piece = [
                        &positions[0][start..end],
                        &positions[1][start..end],
                        &positions[2][start..end],
                    ];
                    let mask_piece = &visual_pos_mask[start..end];
                    let vis_count = mask_piece.iter().filter(|&&m| m).count();
                    let deepstack_piece: Vec<Tensor> = if vis_count == 0 {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| f.narrow(0, vis_offset, vis_count))
                            .collect::<candle_core::Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
                        pos_piece,
                        self.cfg.mrope_section_resolved(),
                        self.dtype,
                        &self.device,
                    )?;
                    let h_in = h0.narrow(1, start, len)?;
                    let n = end.saturating_sub(from).min(len);
                    let mut piece_taps = (n > 0).then(|| Taps::new(layers, Some(n)));
                    let h = self.run_norms_deepstack_pass(
                        &h_in,
                        &cos,
                        &sin,
                        cache,
                        mask_piece,
                        &deepstack_piece,
                        &mut |i, x| {
                            if let Some(t) = piece_taps.as_mut() {
                                t.take(i, x)?;
                            }
                            Ok(())
                        },
                    )?;
                    if let Some(t) = piece_taps {
                        tap_pieces.push(t.finish(self.cfg.num_layers)?);
                    }
                    if end == s {
                        last_h = Some(h);
                    }
                }
                let h = last_h
                    .ok_or_else(|| Error::Msg("qwen3_5 tapped prefill: empty prompt".into()))?;
                let taps = if tap_pieces.len() == 1 {
                    tap_pieces.remove(0)
                } else {
                    Tensor::cat(&tap_pieces, 1)?
                };
                return Ok((self.project_last(&h)?, taps));
            }
        }
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.dtype,
            &self.device,
        )?;
        cache.begin_forward(h0.dim(1)?)?;
        let mut taps = Taps::new(layers, keep);
        let h = self.run_norms_deepstack_pass(
            &h0,
            &cos,
            &sin,
            cache,
            visual_pos_mask,
            deepstack,
            &mut |i, x| taps.take(i, x),
        )?;
        Ok((self.project_last(&h)?, taps.finish(self.cfg.num_layers)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_norms_deepstack_pass(
        &self,
        embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
        tap: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        if let Qwen35Stack::Tp2(tp) = &self.stack {
            let dev1 = &tp.group.devices()[1];
            let cos1 = cos.to_device(dev1)?;
            let sin1 = sin.to_device(dev1)?;
            let deepstack1: Vec<Tensor> = deepstack
                .iter()
                .map(|f| f.to_device(dev1))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let Qwen35Cache {
                layers: layers0,
                tp_rank1,
                ..
            } = cache;
            let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
            return Self::run_tp2_scoped(&tp.group, || {
                let mut h0 = embeds.clone();
                let mut h1 = tp.group.broadcast_from_rank0(&h0)?;
                for (i, &physical) in self.visits.iter().enumerate() {
                    (h0, h1) = tp::forward_tp2_norms_layer(
                        &tp.group,
                        &tp.ranks[0][physical],
                        &tp.ranks[1][physical],
                        &h0,
                        &h1,
                        cos,
                        sin,
                        &cos1,
                        &sin1,
                        &mut layers0[i],
                        &mut rank1.layers[i],
                        self.attn_formulation,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    if let Some(feature) = deepstack.get(i) {
                        h0 = deepstack::add_visual_features(&h0, visual_pos_mask, feature)?;
                        h1 = deepstack::add_visual_features(&h1, visual_pos_mask, &deepstack1[i])?;
                    }
                    tap(i, &h0)?;
                }
                Ok(h0)
            });
        }
        let Qwen35Cache {
            layers, paged_kv, ..
        } = cache;
        let mut attn_idx = 0usize;
        let mut h = embeds.clone();
        self.stack
            .run_visits(&self.visits, &self.cfg, |i, physical, layer| {
                let paged = if !self.cfg.is_linear(physical) {
                    let idx = attn_idx;
                    attn_idx += 1;
                    paged_kv.as_mut().map(|p| (p, idx))
                } else {
                    None
                };
                h = layer.forward_with_paged(
                    &h,
                    cos,
                    sin,
                    &mut layers[i],
                    self.attn_formulation,
                    None,
                    None,
                    paged,
                )?;
                if let Some(feature) = deepstack.get(i) {
                    h = deepstack::add_visual_features(&h, visual_pos_mask, feature)?;
                }
                tap(i, &h)?;
                Ok(())
            })?;
        Ok(h)
    }

    /// [`StepModel::forward_tree`] with **hidden-state taps** (SW-7198): every row's logits and
    /// the outputs of decoder `layers` for every tree row, concatenated `[1, rows, layers ×
    /// hidden]` as [`Self::forward_tapped`] returns them. Row `r`'s taps see only the cached
    /// prefix and `r`'s ancestors, so the accepted branch's rows are the taps a linear forward of
    /// that branch returns — the rows a block draft's context reads.
    pub fn forward_tree_tapped(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        layers: &[usize],
    ) -> Result<TreeOutput> {
        self.tree_forward(cache, tree, Some(layers))
    }

    /// The tree forward ([`StepModel::forward_tree`]); with `layers`, the hidden rows are those
    /// layers' taps for every row, else (when asked) the final-normalized rows.
    fn tree_forward(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        layers: Option<&[usize]>,
    ) -> Result<TreeOutput> {
        self.validate_cache(cache)?;
        let base = cache.offset();
        let rows = tree.tree.rows();
        cache.begin_forward(rows)?;
        let plan = TreePlan::new(tree.tree);
        let mask = tree.mask(base as usize, self.dtype, &self.device)?;
        let mask_bytes = tensor_bytes(&mask);
        let positions = tree.positions(base + cache.rope_delta());
        let (cos, sin) = self.rope.cos_sin_at(&positions, self.dtype, &self.device)?;
        let h_embed = self
            .embed_tokens
            .forward(&tree.ids(&self.device)?)?
            .to_dtype(self.dtype)?;
        let mut taps = layers.map(|layers| Taps::new(layers, None));
        let h = if let Qwen35Stack::Tp2(tp) = &self.stack {
            let dev1 = &tp.group.devices()[1];
            let cos1 = cos.to_device(dev1)?;
            let sin1 = sin.to_device(dev1)?;
            let mask1 = mask.to_device(dev1)?;
            let Qwen35Cache {
                layers: layers0,
                tp_rank1,
                ..
            } = cache;
            let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
            Self::run_tp2_scoped(&tp.group, || {
                let mut h0 = h_embed;
                let mut h1 = tp.group.broadcast_from_rank0(&h0)?;
                for (i, &physical) in self.visits.iter().enumerate() {
                    (h0, h1) = tp::forward_tp2_tree_layer(
                        &tp.group,
                        &tp.ranks[0][physical],
                        &tp.ranks[1][physical],
                        &h0,
                        &h1,
                        &cos,
                        &sin,
                        &cos1,
                        &sin1,
                        &mut layers0[i],
                        &mut rank1.layers[i],
                        &plan,
                        &mask,
                        &mask1,
                    )?;
                    if let Some(taps) = taps.as_mut() {
                        taps.take(i, &h0)?;
                    }
                }
                Ok(h0)
            })?
        } else {
            let mut h = h_embed;
            self.stack
                .run_visits(&self.visits, &self.cfg, |i, _physical, layer| {
                    h = layer.forward_tree(&h, &cos, &sin, &mut cache.layers[i], &plan, &mask)?;
                    if let Some(taps) = taps.as_mut() {
                        taps.take(i, &h)?;
                    }
                    Ok(())
                })?;
            h
        };
        let normalized = self.normalize(&h)?;
        let logits = self.project_normalized(&normalized)?;
        let hidden = match taps {
            Some(taps) => Some(taps.finish(self.cfg.num_layers)?),
            None => tree.want_hidden.then_some(normalized),
        };
        Ok(TreeOutput {
            step: StepOutput { logits, hidden },
            mask_bytes,
        })
    }

    /// Bucketed tree verify forward with **hidden-state taps** (`SW-F391` / `SW-7198`).
    pub fn forward_tree_bucket_tapped(
        &self,
        cache: &mut Qwen35Cache,
        bucket: usize,
        layers: &[usize],
    ) -> Result<TreeOutput> {
        self.forward_tree_bucket_internal(cache, bucket, true, Some(layers))
    }

    fn tree_graph_bucket_check_rank(
        &self,
        model_layers: &[DecoderLayer],
        cache_layers: &[Qwen35LayerCache],
        device: &Device,
        padded_rows: usize,
    ) -> Result<bool> {
        for (&physical, slot) in self.visits.iter().zip(cache_layers.iter()) {
            let layer = &model_layers[physical];
            if layer.norms()?.routers.is_some() {
                return Ok(false);
            }
            match (&layer.mixer, slot) {
                (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => {
                    if d.f32_gate.is_some()
                        || c.ring_spec().is_none()
                        || !tree_verify_serves_layer(
                            device,
                            d.conv_kernel,
                            d.head_k_dim,
                            padded_rows,
                        )
                    {
                        return Ok(false);
                    }
                }
                (Mixer::Attn(_), Qwen35LayerCache::StaticAttn(_)) => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn tree_graph_bucket_impl(
        &self,
        cache: &Qwen35Cache,
        tree: &TreeVerify<'_>,
    ) -> Result<Option<usize>> {
        if self.cfg.tree_unsupported().is_some()
            || self.lm_head.is_none()
            || cache.kv_kind() != KvCacheKind::Static
            || cache.positions.is_none()
            || cache.paged_kv.is_some()
        {
            return Ok(None);
        }
        let base = cache.offset();
        if base <= 0 {
            return Ok(None);
        }
        let Some(bucket) = tree_graph_bucket_for_candidates(tree.tree.len()) else {
            return Ok(None);
        };
        let padded_rows = bucket + 1;
        let Some(kv_cap) = cache.kv_capacity() else {
            return Ok(None);
        };
        if (base as usize).saturating_add(padded_rows) > kv_cap {
            return Ok(None);
        }
        match &self.stack {
            Qwen35Stack::Resident(model_layers) => {
                if !self.tree_graph_bucket_check_rank(
                    model_layers,
                    &cache.layers,
                    &self.device,
                    padded_rows,
                )? {
                    return Ok(None);
                }
            }
            Qwen35Stack::Tp2(tp) => {
                let Some(rank1) = cache.tp_rank1.as_deref() else {
                    return Ok(None);
                };
                if rank1.positions.is_none()
                    || !self.tree_graph_bucket_check_rank(
                        &tp.ranks[0],
                        &cache.layers,
                        &tp.group.devices()[0],
                        padded_rows,
                    )?
                    || !self.tree_graph_bucket_check_rank(
                        &tp.ranks[1],
                        &rank1.layers,
                        &tp.group.devices()[1],
                        padded_rows,
                    )?
                {
                    return Ok(None);
                }
            }
            Qwen35Stack::Sequential(_) => return Ok(None),
        }
        Ok(Some(bucket))
    }

    fn prepare_tree_workspace_rank(
        &self,
        model_layers: &[DecoderLayer],
        cache: &mut Qwen35Cache,
        device: &Device,
    ) -> Result<()> {
        if cache.tree_workspace.is_some() {
            return Ok(());
        }
        let max_rows = 1 + TREE_GRAPH_BUCKETS[TREE_GRAPH_BUCKETS.len() - 1];
        let kv_capacity = cache.kv_capacity().ok_or_else(|| {
            Error::Unsupported(
                "Qwen35Model::prepare_tree_workspace: requires static KV cache".into(),
            )
        })?;
        let shared = BucketWorkspace::new(max_rows, kv_capacity, self.dtype, device)?;
        let mut delta = Vec::new();
        for &physical in self.visits.iter() {
            if let Mixer::Delta(d) = &model_layers[physical].mixer {
                delta.push(DeltaTreeWorkspace::new(
                    d.conv_kernel,
                    d.conv_dim,
                    self.dtype,
                    d.num_k_heads,
                    d.head_k_dim,
                    d.num_v_heads,
                    d.head_v_dim,
                    max_rows,
                    device,
                )?);
            }
        }
        cache.tree_workspace = Some(TreeGraphWorkspace { shared, delta });
        Ok(())
    }

    fn prepare_tree_workspace_impl(&self, cache: &mut Qwen35Cache) -> Result<()> {
        self.validate_cache(cache)?;
        match &self.stack {
            Qwen35Stack::Resident(model_layers) => {
                self.prepare_tree_workspace_rank(model_layers, cache, &self.device)
            }
            Qwen35Stack::Tp2(tp) => {
                self.prepare_tree_workspace_rank(&tp.ranks[0], cache, &tp.group.devices()[0])?;
                let rank1 = cache.tp_rank1.as_deref_mut().expect("validated TP=2 cache");
                self.prepare_tree_workspace_rank(&tp.ranks[1], rank1, &tp.group.devices()[1])
            }
            Qwen35Stack::Sequential(_) => Err(Error::Unsupported(
                "Qwen35Model::prepare_tree_workspace: requires resident layer stack".into(),
            )),
        }
    }

    fn stage_tree_verify_impl(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
    ) -> Result<()> {
        self.validate_cache(cache)?;
        if !TREE_GRAPH_BUCKETS.contains(&bucket) {
            return Err(Error::Msg(format!(
                "Qwen35Model::stage_tree_verify: unsupported bucket {bucket}"
            )));
        }
        cache.stage_positions()?;
        let base = cache.offset();
        let rope_delta = cache.rope_delta();
        let ws = cache.tree_workspace.as_ref().ok_or_else(|| {
            Error::Msg("Qwen35Model::stage_tree_verify: tree workspace not prepared".into())
        })?;
        ws.shared.stage(base, rope_delta, tree, bucket + 1)?;
        if let Some(rank1) = cache.tp_rank1.as_deref() {
            let ws1 = rank1.tree_workspace.as_ref().ok_or_else(|| {
                Error::Msg(
                    "Qwen35Model::stage_tree_verify: rank1 tree workspace not prepared".into(),
                )
            })?;
            ws1.shared.stage(base, rope_delta, tree, bucket + 1)?;
        }
        Ok(())
    }

    fn forward_tree_bucket_internal(
        &self,
        cache: &mut Qwen35Cache,
        bucket: usize,
        want_hidden: bool,
        layers: Option<&[usize]>,
    ) -> Result<TreeOutput> {
        self.validate_cache(cache)?;
        if !TREE_GRAPH_BUCKETS.contains(&bucket) {
            return Err(Error::Msg(format!(
                "Qwen35Model::forward_tree_bucket: unsupported bucket {bucket}"
            )));
        }
        let padded_rows = bucket + 1;
        cache.begin_forward(padded_rows)?;
        let Qwen35Cache {
            layers: cache_layers,
            positions,
            tree_workspace,
            tp_rank1,
            ..
        } = cache;
        let positions = positions.as_ref().ok_or_else(|| {
            Error::Unsupported("Qwen35Model::forward_tree_bucket: requires device positions".into())
        })?;
        let ws = tree_workspace.as_ref().ok_or_else(|| {
            Error::Msg("Qwen35Model::forward_tree_bucket: tree workspace not prepared".into())
        })?;
        let (ids, rope_pos, parents, vis, mask_view) = ws.shared.views(padded_rows)?;
        let mask_bytes = tensor_bytes(&mask_view);
        let start = positions.start()?;
        let h_embed = self.embed_tokens.forward(&ids)?.to_dtype(self.dtype)?;
        let mut taps = layers.map(|l| Taps::new(l, None));
        let h = match &self.stack {
            Qwen35Stack::Resident(model_layers) => {
                candle_quant_kernels::gdn_tree_attn_mask(&vis, &start, &mask_view)?;
                let (cos, sin) = self.device_rope.cos_sin(&rope_pos, self.dtype)?;
                let mut h = h_embed;
                let mut delta_idx = 0usize;
                for (i, (&physical, slot)) in
                    self.visits.iter().zip(cache_layers.iter_mut()).enumerate()
                {
                    let layer = &model_layers[physical];
                    let norms = layer.norms()?;
                    if norms.routers.is_some() {
                        return Err(Error::Unsupported(SENSENOVA_TREE_UNSUPPORTED.into()));
                    }
                    let normed = rms_norm(&h, &norms.input_ln, layer.eps)?;
                    let r = match (&layer.mixer, slot) {
                        (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => {
                            let dws = ws.delta.get(delta_idx).ok_or_else(|| {
                                Error::Msg(
                                    "Qwen35Model::forward_tree_bucket: delta workspace index mismatch"
                                        .into(),
                                )
                            })?;
                            delta_idx += 1;
                            d.forward_tree_bucket(&normed, c, positions, &parents, dws, padded_rows)?
                        }
                        (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(s)) => a.forward(
                            &normed,
                            &cos,
                            &sin,
                            KvSlot::IndexedTree(s, &start, &mask_view),
                            AttnFormulation::Gqa,
                        )?,
                        _ => {
                            return Err(Error::Msg(
                                "Qwen35Model::forward_tree_bucket: requires static KV and DeltaNet slots"
                                    .into(),
                            ))
                        }
                    };
                    h = layer.finish(&h, &r)?;
                    if let Some(taps) = taps.as_mut() {
                        taps.take(i, &h)?;
                    }
                }
                h
            }
            Qwen35Stack::Tp2(tp) => {
                let rank1 = tp_rank1.as_deref_mut().expect("validated TP=2 cache");
                let pos1 = rank1.positions.as_ref().ok_or_else(|| {
                    Error::Unsupported(
                        "Qwen35Model::forward_tree_bucket: rank1 requires device positions".into(),
                    )
                })?;
                let ws1 = rank1.tree_workspace.as_ref().ok_or_else(|| {
                    Error::Msg(
                        "Qwen35Model::forward_tree_bucket: rank1 tree workspace not prepared"
                            .into(),
                    )
                })?;
                let (_ids1, rope_pos1, parents1, vis1, mask_view1) =
                    ws1.shared.views(padded_rows)?;
                let start1 = pos1.start()?;
                Self::run_tp2_scoped(&tp.group, || {
                    candle_quant_kernels::gdn_tree_attn_mask(&vis, &start, &mask_view)?;
                    candle_quant_kernels::gdn_tree_attn_mask(&vis1, &start1, &mask_view1)?;
                    let (cos0, sin0) = self.device_rope.cos_sin(&rope_pos, self.dtype)?;
                    let (cos1, sin1) = tp.rank1_device_rope.cos_sin(&rope_pos1, self.dtype)?;
                    let mut h0 = h_embed;
                    let mut h1 = tp.group.broadcast_from_rank0(&h0)?;
                    let mut delta_idx = 0usize;
                    for (i, &physical) in self.visits.iter().enumerate() {
                        let layer0 = &tp.ranks[0][physical];
                        let layer1 = &tp.ranks[1][physical];
                        if layer0.norms()?.routers.is_some() {
                            return Err(Error::Unsupported(SENSENOVA_TREE_UNSUPPORTED.into()));
                        }
                        let (dws0, dws1) = if matches!(layer0.mixer, Mixer::Delta(_)) {
                            let idx = delta_idx;
                            delta_idx += 1;
                            (ws.delta.get(idx), ws1.delta.get(idx))
                        } else {
                            (None, None)
                        };
                        (h0, h1) = tp::forward_tp2_tree_bucket_layer(
                            &tp.group,
                            layer0,
                            layer1,
                            &h0,
                            &h1,
                            &cos0,
                            &sin0,
                            &cos1,
                            &sin1,
                            &mut cache_layers[i],
                            &mut rank1.layers[i],
                            positions,
                            pos1,
                            &start,
                            &start1,
                            &parents,
                            &parents1,
                            &mask_view,
                            &mask_view1,
                            dws0,
                            dws1,
                            padded_rows,
                        )?;
                        if let Some(taps) = taps.as_mut() {
                            taps.take(i, &h0)?;
                        }
                    }
                    Ok(h0)
                })?
            }
            Qwen35Stack::Sequential(_) => {
                return Err(Error::Unsupported(
                    "Qwen35Model::forward_tree_bucket: requires resident layer stack".into(),
                ))
            }
        };
        let normalized = self.normalize(&h)?;
        let logits = self.project_normalized(&normalized)?;
        let hidden = match taps {
            Some(taps) => Some(taps.finish(self.cfg.num_layers)?),
            None => want_hidden.then_some(normalized),
        };
        Ok(TreeOutput {
            step: StepOutput { logits, hidden },
            mask_bytes,
        })
    }

    fn attach_tree_replay_rank(
        cache: &mut Qwen35Cache,
        plan: &TreePlan,
        padded_rows: usize,
        is_graph_replay: bool,
    ) -> Result<()> {
        let Qwen35Cache {
            layers,
            tree_workspace,
            ..
        } = cache;
        let ws = tree_workspace.as_ref().ok_or_else(|| {
            Error::Msg("Qwen35Model::attach_tree_replay: tree workspace not prepared".into())
        })?;
        let mut delta_idx = 0usize;
        for slot in layers.iter_mut() {
            match slot {
                Qwen35LayerCache::Delta(c) => {
                    let dws = ws.delta.get(delta_idx).ok_or_else(|| {
                        Error::Msg(
                            "Qwen35Model::attach_tree_replay: delta workspace index mismatch"
                                .into(),
                        )
                    })?;
                    delta_idx += 1;
                    let windows = tree_conv_windows(plan, dws.conv_kernel());
                    c.attach_tree_replay(dws, windows)?;
                }
                Qwen35LayerCache::StaticAttn(s) => {
                    if is_graph_replay {
                        s.advance(padded_rows)?;
                    }
                }
                Qwen35LayerCache::Attn(_) => {
                    return Err(Error::Msg(
                        "Qwen35Model::attach_tree_replay: growing KV cannot back tree graph replay"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn attach_tree_replay_impl(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
        is_graph_replay: bool,
    ) -> Result<()> {
        let padded_rows = bucket + 1;
        let plan = TreePlan::new(tree.tree);
        Self::attach_tree_replay_rank(cache, &plan, padded_rows, is_graph_replay)?;
        if let Some(rank1) = cache.tp_rank1.as_deref_mut() {
            Self::attach_tree_replay_rank(rank1, &plan, padded_rows, is_graph_replay)?;
        }
        Ok(())
    }

    /// The decoder layer count.
    pub fn num_layers(&self) -> usize {
        self.cfg.num_layers
    }

    /// Whether this model was loaded from a Prism checkpoint — whatever its LM head is (a Prism
    /// snapshot may keep a dense or tied head). MLX's `is_prism`.
    pub fn is_prism(&self) -> bool {
        self.prism
    }

    /// Whether vocabulary logits are available (a head was loaded or attached).
    pub fn has_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    /// Give a decoder loaded headless ([`Self::from_weights_headless`]) a dense `lm_head`
    /// `[vocab, hidden]`, so the same resident body that encodes can also generate. The body is
    /// untouched: the head is one extra projection, cast to the compute dtype on this device.
    /// Refuses a model that already has a head, a Qwen4 or Prism model, and a wrong shape.
    pub fn attach_lm_head(&mut self, weight: Tensor) -> Result<()> {
        if self.lm_head.is_some() {
            return Err(Error::Config("Qwen35Model already has an lm_head".into()));
        }
        if self.qwen4.is_some() || self.prism || self.stack.is_tp2() {
            return Err(Error::Config(
                "attach_lm_head serves a dense single-device Qwen3.5 decoder only".into(),
            ));
        }
        let want = [self.cfg.vocab_size as usize, self.cfg.hidden_size as usize];
        if weight.dims() != want {
            return Err(Error::Config(format!(
                "lm_head shape {:?} does not match [vocab, hidden] {want:?}",
                weight.dims()
            )));
        }
        let weight = weight.to_device(&self.device)?.to_dtype(self.dtype)?;
        self.lm_head = Some(std::sync::Arc::new(Projection::load(weight, None)?));
        self.head_rows = std::sync::OnceLock::new();
        Ok(())
    }

    /// Drop an attached `lm_head`, returning the decoder to headless. Its device memory is freed
    /// when the last handle drops.
    pub fn detach_lm_head(&mut self) {
        self.lm_head = None;
        self.head_rows = std::sync::OnceLock::new();
    }

    /// The LM head over already-normalized rows `[.., hidden]` → `[.., vocab]` (a block draft
    /// scores its rows with the target's head).
    pub fn lm_head(&self, normalized: &Tensor) -> Result<Tensor> {
        self.project_normalized(normalized)
    }

    /// The LM head's row access (SW-7197): how [`Self::lm_head_scores`] reads only the rows it is
    /// asked for — built once, on first use (a CUDA head uploads its row-address table then).
    pub fn head_rows(&self) -> Result<&crate::primitives::head_rows::HeadRows> {
        if let Some(rows) = self.head_rows.get() {
            return Ok(rows);
        }
        let head = self.lm_head.as_ref().ok_or_else(|| {
            Error::Config(
                "Qwen35Model was loaded headless; vocabulary logits are unavailable".into(),
            )
        })?;
        let built = crate::primitives::head_rows::HeadRows::new(head)?;
        Ok(self.head_rows.get_or_init(|| built))
    }

    /// Build a quantized draft-only shadow `lm_head` at `precision` when the target is a dense
    /// unquantized non-Prism model, leaving `self.lm_head`, `self.quantized`, `self.weight_census()`
    /// and target verification untouched (`None` for quantized or Prism targets; SW-7353 AC2).
    pub fn build_draft_shadow_lm_head(
        &self,
        precision: core_llm::BlockDraftPrecision,
    ) -> Result<Option<crate::models::block_draft::DraftShadowHead>> {
        if self.quantized || self.prism {
            return Ok(None);
        }
        let Some(head) = self.lm_head.as_deref() else {
            return Ok(None);
        };
        let (weight, bias) = match head {
            Projection::Dense(linear) => (linear.weight().clone(), linear.bias().cloned()),
            Projection::Adapted(adapted) => match adapted.dense_base() {
                Some(linear) => (linear.weight().clone(), linear.bias().cloned()),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        crate::models::block_draft::DraftShadowHead::from_dense_weight(
            &weight,
            bias.as_ref(),
            precision,
            &self.device,
        )
        .map(Some)
    }

    /// The LM head's logits of only `ids` `[groups, k]` (`U32`) for normalized `rows`
    /// `[groups, senders, hidden]`: `[groups, senders, k]` f32 — the head's columns of those ids,
    /// read without the rest of the vocabulary where the head's format allows
    /// ([`Self::head_rows`]).
    pub fn lm_head_scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let head = self.lm_head.as_ref().ok_or_else(|| {
            Error::Config(
                "Qwen35Model was loaded headless; vocabulary logits are unavailable".into(),
            )
        })?;
        self.head_rows()?.scores(head, rows, ids)
    }

    /// [`StepModel::forward_step`] whose hidden rows, when asked for, are the outputs of `taps`'
    /// layers (at most its last `keep` rows) instead of the final-normalized rows — the block
    /// draft's target step (SW-F360). `None` is the ordinary step.
    pub fn forward_step_tapped(
        &self,
        cache: &mut Qwen35Cache,
        request: StepRequest<'_>,
        taps: Option<(&[usize], Option<usize>)>,
    ) -> Result<StepOutput> {
        if request.is_empty()? {
            return Err(Error::Msg(
                "Qwen35Model::forward_step: empty token slice".into(),
            ));
        }
        // RoPE positions continue from the cache, shifted by the caller's delta (M-RoPE prompts).
        self.validate_cache(cache)?;
        let offset = cache.offset() + cache.rope_delta();
        let ids = request.tokens.ids(&self.device)?;
        match request.tokens {
            StepTokens::Host(tokens) => cache.set_prompt_ids(tokens),
            StepTokens::Device(_) => cache.set_prompt_ids(&[]),
        }
        let mut captures = request.snapshot_points.clone();
        if let Some(b) = request.snapshot_at {
            captures.push(b);
        }
        if !captures.is_empty() {
            // The boundary snapshots (SW-F356 / sc-24446): a prefill keeps every linear layer's
            // state after its first `b` tokens; the attention KV is narrowed there afterwards.
            let n = request.len()?;
            for &b in &captures {
                if !request.prefill || b == 0 || b >= n {
                    return Err(Error::Msg(format!(
                        "Qwen35Model::forward_step: a snapshot after {b} of {n} tokens needs a \
                         prefill step that continues past it"
                    )));
                }
            }
            let base = cache.offset();
            let abs: Vec<i32> = captures.into_iter().map(|b| base + b as i32).collect();
            cache.capture_boundaries(&abs);
        }
        let _prefill = crate::primitives::prefill_scope(request.prefill);
        let _timed = crate::decode::step_profile::step(request.len()?, &self.device);
        let run = (|| -> Result<(Tensor, Option<Tensor>)> {
            Ok(match (request.scope, request.want_hidden, taps) {
                (scope, true, Some((layers, keep))) => {
                    let (logits, taps) =
                        self.forward_tapped(&ids, cache, offset, layers, keep, scope)?;
                    (logits, Some(taps))
                }
                (LogitsScope::Last, false, _) => (self.decode_logits(&ids, cache, offset)?, None),
                (LogitsScope::Last, true, None) => {
                    let (logits, hidden) = self.prefill_with_hidden(&ids, cache, offset)?;
                    (logits, Some(hidden))
                }
                (LogitsScope::All, false, _) => (self.forward(&ids, cache, offset)?, None),
                (LogitsScope::All, true, None) => {
                    let (logits, hidden) = self.forward_with_hidden(&ids, cache, offset)?;
                    (logits, Some(hidden))
                }
            })
        })();
        let (logits, hidden) = match run {
            Ok(out) => out,
            Err(e) => {
                // A forward that failed part-way leaves the boundary capture (sc-24446) pending
                // in the linear layers it never reached: drop it, so no later prefill on this
                // cache captures a stale boundary.
                cache.clear_boundary_capture();
                return Err(e);
            }
        };
        Ok(StepOutput { logits, hidden })
    }

    /// Embed token ids `[B, S]` → `[B, S, hidden]` in the compute dtype — the splice point where the
    /// multimodal path overwrites image-token rows with the encoder's projected patch features
    /// ([`Self::splice_image_features`]).
    pub fn embed_input_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed_tokens.forward(input_ids)?.to_dtype(self.dtype)?)
    }

    /// [`embed_input_ids`](Self::embed_input_ids) of one row of ids that are known on the host and
    /// which `on_device` gives on the device. Where the table is in system memory
    /// ([`Qwen35Config::embedding_device`]), its rows are read by the host's, without a wait.
    pub(crate) fn embed_known_ids(
        &self,
        ids: &[i32],
        on_device: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        if self
            .embed_tokens
            .device(&self.device)
            .same_device(&self.device)
        {
            return self.embed_input_ids(&on_device()?);
        }
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.embed_host_ids(&ids, 1)
    }

    /// [`embed_input_ids`](Self::embed_input_ids) of `batch` equally long rows of ids that are on the
    /// host.
    fn embed_host_ids(&self, ids: &[u32], batch: usize) -> Result<Tensor> {
        let ids = Tensor::from_slice(ids, (batch, ids.len() / batch), &Device::Cpu)?;
        let rows = self.embed_tokens.rows(&ids, &self.device)?;
        Ok(rows.to_dtype(self.dtype)?)
    }

    /// Replace the `image_token_id` rows of `embeds` `[1, S, hidden]` with `image_features`
    /// `[num_image_tokens, hidden]` (the vision encoder's projected, merged patch rows), in sequence
    /// order. The number of image-token positions must equal the feature-row count.
    pub fn splice_image_features(
        &self,
        embeds: &Tensor,
        input_ids: &[i32],
        image_features: &Tensor,
        image_token_id: i32,
    ) -> Result<Tensor> {
        let hidden = self.cfg.hidden_size as usize;
        let s = embeds.dim(1)?;
        let feats = image_features.to_dtype(self.dtype)?;
        let num_img = input_ids.iter().filter(|&&x| x == image_token_id).count();
        if num_img != feats.dim(0)? {
            return Err(Error::Msg(format!(
                "qwen3_5 splice: {num_img} image tokens != {} feature rows",
                feats.dim(0)?
            )));
        }
        if num_img == 0 {
            return Ok(embeds.clone());
        }
        // Stitch text spans (from `embeds`) and image spans (from `feats`) in order — no scatter.
        let mut pieces: Vec<Tensor> = Vec::new();
        let mut feat_off = 0usize;
        let mut i = 0usize;
        while i < s {
            let is_img = input_ids[i] == image_token_id;
            let mut j = i;
            while j < s && (input_ids[j] == image_token_id) == is_img {
                j += 1;
            }
            let n = j - i;
            if is_img {
                pieces.push(feats.narrow(0, feat_off, n)?.reshape((1, n, hidden))?);
                feat_off += n;
            } else {
                pieces.push(embeds.narrow(1, i, n)?);
            }
            i = j;
        }
        let refs: Vec<&Tensor> = pieces.iter().collect();
        Ok(Tensor::cat(&refs, 1)?)
    }

    /// Compute the interleaved M-RoPE 3-D position rows (`get_rope_index`, B=1) for `input_ids`
    /// containing `image_grid_thw`-described `image_token_id` runs, plus the `mrope_delta`
    /// (`max_position + 1 − len`) the decode loop adds to continue positions after the prompt.
    ///
    /// Text tokens advance all three axes (t,h,w) by 1; an image run lays its tokens out over the
    /// `(t, h/merge, w/merge)` grid (temporal constant, height = row, width = col, offset by the shared
    /// cursor) and then advances the cursor by `max(h, w) / merge`. `spatial_merge_size` comes from the
    /// vision config. Returns `(t_row, h_row, w_row, mrope_delta)`.
    pub fn mrope_positions(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions> {
        let merge = spatial_merge_size.max(1);
        let (mut t, mut h, mut w) = (Vec::new(), Vec::new(), Vec::new());
        let mut cur = 0i32;
        let mut gi = 0usize;
        let mut i = 0usize;
        while i < input_ids.len() {
            if input_ids[i] == image_token_id {
                let g = *image_grid_thw.get(gi).ok_or_else(|| {
                    Error::Msg("qwen3_5 mrope: more image runs than image_grid_thw entries".into())
                })?;
                gi += 1;
                let (gt, gh, gw) = (g[0], g[1] / merge, g[2] / merge);
                if gh <= 0 || gw <= 0 || gt <= 0 {
                    return Err(Error::Msg(format!("qwen3_5 mrope: bad image grid {g:?}")));
                }
                let count = (gt * gh * gw) as usize;
                let run = input_ids[i..]
                    .iter()
                    .take_while(|&&x| x == image_token_id)
                    .count();
                if run != count {
                    return Err(Error::Msg(format!(
                        "qwen3_5 mrope: image run length {run} != grid tokens {count}"
                    )));
                }
                let frame = gh * gw;
                for k in 0..count as i32 {
                    t.push(k / frame + cur);
                    let rem = k % frame;
                    h.push(rem / gw + cur);
                    w.push(rem % gw + cur);
                }
                cur += gh.max(gw);
                i += count;
            } else {
                t.push(cur);
                h.push(cur);
                w.push(cur);
                cur += 1;
                i += 1;
            }
        }
        let maxpos = t
            .iter()
            .chain(h.iter())
            .chain(w.iter())
            .copied()
            .max()
            .unwrap_or(-1);
        let delta = maxpos + 1 - input_ids.len() as i32;
        Ok((t, h, w, delta))
    }

    /// Run the decoder over precomputed input `embeds` `[1, S, hidden]` (text embeds with image
    /// features spliced in) using **interleaved M-RoPE** from the explicit 3-D `positions`
    /// (temporal/height/width rows, each length `S`), returning last-position logits `[1, vocab]`.
    /// With all three rows equal (text-only) this is bit-identical to [`Self::decode_logits`].
    pub fn decode_logits_from_embeds(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
    ) -> Result<Tensor> {
        // A prompt prefill (sc-24446): the linear layers ring only its final state.
        let _prefill = crate::primitives::prefill_scope(true);
        if let Some(qwen4) = &self.qwen4 {
            let (h, _) =
                self.streams_hidden_from_embeds(qwen4, embeds, positions, cache, KeptRows::None)?;
            return self.project_last(&h);
        }
        let h0 = embeds.to_dtype(self.dtype)?;
        let s = h0.dim(1)?;
        if let Some(chunk) = qwen4::small_prefill_chunk() {
            if s > chunk {
                self.validate_cache(cache)?;
                cache.begin_forward(s)?;
                let mut last_h = None;
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let end = start + len;
                    let pos_piece = [
                        &positions[0][start..end],
                        &positions[1][start..end],
                        &positions[2][start..end],
                    ];
                    let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
                        pos_piece,
                        self.cfg.mrope_section_resolved(),
                        self.dtype,
                        &self.device,
                    )?;
                    let piece = h0.narrow(1, start, len)?;
                    last_h = Some(self.hidden_from_embeds(&piece, &cos, &sin, cache)?);
                }
                let h = last_h
                    .ok_or_else(|| Error::Msg("qwen3_5 embeds prefill: empty prompt".into()))?;
                return self.project_last(&h);
            }
        }
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.dtype,
            &self.device,
        )?;
        let h = self.hidden_from_embeds(&h0, &cos, &sin, cache)?;
        self.project_last(&h)
    }

    /// Like [`Self::decode_logits_from_embeds`] but with **DeepStack** feature fusion: after layer
    /// `i` (for `i < deepstack.len()`) the `i`-th tapped/merged ViT feature set is added to the
    /// visual-token rows (`visual_pos_mask`). `deepstack` is empty for the Qwen3.6 vision path (its
    /// ViT has no DeepStack taps), where this reduces to [`Self::decode_logits_from_embeds`].
    pub fn decode_logits_from_embeds_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
        let (h, _) = self.hidden_from_embeds_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
            KeptRows::None,
        )?;
        self.project_last(&h)
    }

    /// The decoder's output over a fused multimodal prompt, before the final norm: the prefill the
    /// `*_from_embeds_deepstack*` entry points share. A Qwen4 decoder also returns the rows `kept`
    /// asks for.
    fn hidden_from_embeds_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
        kept: KeptRows<'_>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.validate_cache(cache)?;
        // A prompt prefill (sc-24446): the linear layers ring only its final state.
        let _prefill = crate::primitives::prefill_scope(true);
        if let Some(qwen4) = &self.qwen4 {
            if !deepstack.is_empty() {
                return Err(qwen4::unsupported("DeepStack fusion"));
            }
            return self.streams_hidden_from_embeds(qwen4, embeds, positions, cache, kept);
        }
        let h0 = embeds.to_dtype(self.dtype)?;
        let s = h0.dim(1)?;
        if let Some(chunk) = qwen4::small_prefill_chunk() {
            if s > chunk {
                self.validate_cache(cache)?;
                cache.begin_forward(s)?;
                let keep_all = !matches!(kept, KeptRows::None);
                let mut vis_offset = 0usize;
                let mut pieces = Vec::new();
                for start in (0..s).step_by(chunk) {
                    if start > 0 {
                        check_canceled()?;
                    }
                    let len = (s - start).min(chunk);
                    let end = start + len;
                    let pos_piece = [
                        &positions[0][start..end],
                        &positions[1][start..end],
                        &positions[2][start..end],
                    ];
                    let mask_piece = &visual_pos_mask[start..end];
                    let vis_count = mask_piece.iter().filter(|&&m| m).count();
                    let deepstack_piece: Vec<Tensor> = if vis_count == 0 {
                        Vec::new()
                    } else {
                        deepstack
                            .iter()
                            .map(|f| f.narrow(0, vis_offset, vis_count))
                            .collect::<candle_core::Result<Vec<_>>>()?
                    };
                    vis_offset += vis_count;
                    let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
                        pos_piece,
                        self.cfg.mrope_section_resolved(),
                        self.dtype,
                        &self.device,
                    )?;
                    let h_piece_in = h0.narrow(1, start, len)?;
                    let h_piece = self.run_norms_deepstack_pass(
                        &h_piece_in,
                        &cos,
                        &sin,
                        cache,
                        mask_piece,
                        &deepstack_piece,
                        &mut |_, _| Ok(()),
                    )?;
                    if keep_all || end == s {
                        pieces.push(h_piece);
                    }
                }
                let h = if pieces.len() == 1 {
                    pieces.remove(0)
                } else {
                    Tensor::cat(&pieces, 1)?
                };
                return Ok((h, None));
            }
        }
        let (cos, sin) = self.rope.mrope_interleaved_cos_sin(
            positions,
            self.cfg.mrope_section_resolved(),
            self.dtype,
            &self.device,
        )?;
        cache.begin_forward(s)?;
        let h = self.run_norms_deepstack_pass(
            &h0,
            &cos,
            &sin,
            cache,
            visual_pos_mask,
            deepstack,
            &mut |_, _| Ok(()),
        )?;
        Ok((h, None))
    }

    /// [`mtp_hidden`](Self::mtp_hidden) over a fused multimodal prompt.
    fn mtp_hidden_from_embeds_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<(Tensor, Tensor)> {
        let (h, streams) = self.hidden_from_embeds_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
            KeptRows::Streams,
        )?;
        Ok(Self::with_mtp_rows((self.normalize(&h)?, streams)))
    }

    /// Multimodal target prefill for MTP: the ordinary all-position logits plus the final-normalized
    /// hidden row for every fused prompt position. DeepStack fusion and M-RoPE match the regular
    /// multimodal prefill exactly.
    pub fn forward_from_embeds_deepstack_with_hidden(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<(Tensor, Tensor)> {
        let (normed, hidden) = self.mtp_hidden_from_embeds_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
        )?;
        Ok((self.project_normalized(&normed)?, hidden))
    }

    /// Multimodal MTP prefill with DeepStack/M-RoPE and only the last target logit row.
    pub fn prefill_from_embeds_deepstack_with_hidden(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut Qwen35Cache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<(Tensor, Tensor)> {
        let (normed, hidden) = self.mtp_hidden_from_embeds_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
        )?;
        Ok((self.project_normalized_last(&normed)?, hidden))
    }

    /// Build a TP=2 tensor-parallel Qwen3.5 / Qwen3.8 / Qwen4 decoder streaming each layer from
    /// `source` onto host CPU, sharding weights directly onto `devices = [dev0, dev1]` before
    /// horizontal fusion, and dropping each layer's CPU tensors before reading the next (`SW-7362`).
    ///
    /// `trunk` must hold the non-layer tensors (`embed_tokens`, `norm` / Qwen4 `hyper_connection_mixer`,
    /// `lm_head`) on `devices[0]`.
    pub fn from_source_tp2(
        trunk: &mut Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
        devices: [Device; 2],
    ) -> Result<Self> {
        let dtype = compute_dtype(&devices[0]);
        let _plan = crate::tp::validate_qwen35_tp2(&cfg, format)?;
        let group = std::sync::Arc::new(crate::tp::TpGroup::new_cuda(
            devices,
            cfg.hidden_size.max(0) as usize,
            dtype,
        )?);
        Self::from_weights_dtype_impl(
            WeightsAccess::Consuming(trunk),
            prefix,
            cfg,
            format,
            dtype,
            None,
            StackSource::Tp2 {
                group,
                source: Some(source),
            },
            true,
        )
    }

    /// Build a TP=2 tensor-parallel decoder directly from an in-memory [`Weights`] map using a
    /// pre-built [`TpGroup`](crate::tp::TpGroup) (supports CUDA P2P/NCCL/PinnedHost and CPU loopback).
    pub fn from_weights_tp2(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
        dtype: DType,
        group: std::sync::Arc<crate::tp::TpGroup>,
    ) -> Result<Self> {
        let _plan = crate::tp::validate_qwen35_tp2(&cfg, format)?;
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format,
            dtype,
            None,
            StackSource::Tp2 {
                group,
                source: None,
            },
            true,
        )
    }

    /// Build from a loaded checkpoint (dense). See [`Qwen35Model::from_weights_dtype`].
    pub fn from_weights(w: &Weights, prefix: &str, cfg: Qwen35Config) -> Result<Self> {
        Self::from_weights_with(w, prefix, cfg, None)
    }

    /// Build only the text decoder and final norm, without reading or allocating an LM head.
    /// `prefix` is the exact decoder root, including any frozen `language_model` wrapper.
    /// Parse wrapped configurations with [`Qwen35Config::from_json`].
    pub fn from_weights_headless(w: &Weights, prefix: &str, cfg: Qwen35Config) -> Result<Self> {
        let dtype = compute_dtype(w.device());
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            None,
            dtype,
            None,
            StackSource::Resident,
            false,
        )
    }

    /// Build from a loaded checkpoint, optionally quantizing the large projections on load. The
    /// compute dtype is the device default ([`compute_dtype`] — bf16 on GPU, f32 on CPU).
    pub fn from_weights_with(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Self::from_weights_dtype(w, prefix, cfg, quant, compute_dtype(w.device()))
    }

    /// Build from a loaded checkpoint storing the large projections in `format` (`None` = dense;
    /// NVFP4 included, sc-24135) at the device's compute dtype.
    pub fn from_weights_format(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        let dtype = compute_dtype(w.device());
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format,
            dtype,
            None,
            StackSource::Resident,
            true,
        )
    }

    /// Build a sequentially streamed Qwen3.5 / Qwen4 / SenseNova-Loop decoder whose trunk stays
    /// resident while decoder layers stream from `source` in `window_size`-layer windows
    /// (`SW-7428` / `OPT-1`).
    ///
    /// `trunk` must hold the non-layer tensors (`embed_tokens`, `norm` / Qwen4 streams, `lm_head`).
    pub fn from_source_sequential(
        trunk: &mut Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
        modelopt: bool,
        window_size: usize,
    ) -> Result<Self> {
        let dtype = compute_dtype(trunk.device());
        Self::from_weights_dtype_impl(
            WeightsAccess::Consuming(trunk),
            prefix,
            cfg,
            format,
            dtype,
            None,
            StackSource::Sequential {
                source,
                window_size,
                modelopt,
                prism_loader: None,
            },
            true,
        )
    }

    /// Build a sequentially streamed Prism MLX Qwen3.5 decoder (`SW-7428` / `OPT-1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_prism_sequential(
        trunk: &mut Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: Qwen35Config,
        trunk_registry: &crate::primitives::PrismRegistry,
        layer_loader: crate::prism_checkpoint::PrismMlxLayerLoader,
        dtype: DType,
        window_size: usize,
    ) -> Result<Self> {
        Self::from_weights_dtype_impl(
            WeightsAccess::Consuming(trunk),
            prefix,
            cfg,
            None,
            dtype,
            Some(trunk_registry),
            StackSource::Sequential {
                source,
                window_size,
                modelopt: false,
                prism_loader: Some(layer_loader),
            },
            true,
        )
    }

    /// Consuming variant of [`Self::from_weights_format`] that drops fused source tensors from `w`
    /// layer-by-layer right after horizontal concatenation so peak device memory never holds both
    /// the full unfused checkpoint and all fused copies concurrently (SW-7358 AC2).
    pub(crate) fn from_weights_format_consuming(
        w: &mut Weights,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
    ) -> Result<Self> {
        let dtype = compute_dtype(w.device());
        Self::from_weights_dtype_impl(
            WeightsAccess::Consuming(w),
            prefix,
            cfg,
            format,
            dtype,
            None,
            StackSource::Resident,
            true,
        )
    }

    /// Build from a loaded checkpoint with an explicit compute `dtype`.
    ///
    /// `prefix` is the **decoder root** path: keys are read as `{prefix}.embed_tokens.weight`,
    /// `{prefix}.norm.weight`, `{prefix}.layers.{i}.…`. For the VLM-wrapped Qwen3.6 checkpoint this is
    /// `model.language_model`; `lm_head.weight` lives at the **checkpoint root** (untied), not under
    /// the prefix. `quant` (Q4/Q8) is applied to the big matmuls (in/out projections, attention
    /// q/k/v/o, MLP); the per-head decay/delta projections, conv, `A_log`/`dt_bias`, and all norms
    /// stay dense.
    pub fn from_weights_dtype(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        quant: Option<QuantSpec>,
        dtype: DType,
    ) -> Result<Self> {
        let format = quant.map(ProjectionFormat::from);
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            format.as_ref(),
            dtype,
            None,
            StackSource::Resident,
            true,
        )
    }

    /// Build Qwen3.5/3.8 with compact Prism matrices while retaining ordinary tensors for norms,
    /// convolution and recurrent parameters. Registry keys are the exact checkpoint tensor names.
    pub fn from_prism_weights(
        w: &Weights,
        prefix: &str,
        cfg: Qwen35Config,
        prism: &PrismRegistry,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_weights_dtype_impl(
            WeightsAccess::Shared(w),
            prefix,
            cfg,
            None,
            dtype,
            Some(prism),
            StackSource::Resident,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_dtype_impl(
        mut w_access: WeightsAccess<'_>,
        prefix: &str,
        cfg: Qwen35Config,
        format: Option<&ProjectionFormat>,
        dtype: DType,
        prism: Option<&PrismRegistry>,
        stack_source: StackSource,
        with_lm_head: bool,
    ) -> Result<Self> {
        let device = w_access.as_ref().device().clone();
        let eps = cfg.rms_norm_eps as f64;
        let join = |s: &str| -> String {
            if prefix.is_empty() {
                s.to_string()
            } else {
                format!("{prefix}.{s}")
            }
        };
        let stream_modelopt =
            matches!(stack_source, StackSource::Sequential { modelopt: true, .. });
        let modelopt =
            stream_modelopt || crate::modelopt::is_modelopt_checkpoint(w_access.as_ref());
        let dense_format = scale_less_format(modelopt, format);
        let (embed_tokens, norm, lm_head) = {
            let w = w_access.as_ref();
            let req = |key: String| -> Result<Tensor> { dense_weight(w, &key, dtype) };
            // Dense HF Qwen3.6 norms are zero-centered. Frozen Prism/Bonsai artifacts have already
            // converted every ordinary RMSNorm tensor to its direct multiplier and must remain raw.
            let norm_w = |key: String| -> Result<Tensor> {
                let weight = if cfg.f32_output_gate().is_some() {
                    dense_weight(w, &key, DType::F32)?
                } else {
                    req(key)?
                };
                checkpoint_norm_weight(weight, prism.is_some())
            };
            // A matrix the plain tiers keep dense (`in_proj_a` / `in_proj_b`, the LM head, the
            // embedding) is read as stored GGML blocks when a fully quantized tier (SW-7201) stores it
            // so, in its per-tensor format.
            let stored = |key: &str| -> Result<Option<&Tensor>> {
                Ok(w.plain(key)?
                    .filter(|t| prism.is_none() && is_ggml_block_tensor(t)))
            };
            let load_stored = |key: &str, t: &Tensor| -> Result<Projection> {
                let stem = key.strip_suffix(".weight").unwrap_or(key);
                let format = cfg.tensor_format(key, format);
                Projection::load_stored_blocks(stem, t, None, format.as_ref(), &device)
            };

            let embed_key = join("embed_tokens.weight");
            let embed_tokens = match prism.and_then(|registry| registry.get(&embed_key)) {
                Some(weight) => QwenEmbedding::Prism(weight.clone()),
                None => match stored(&embed_key)? {
                    Some(t) => {
                        // The table's stored blocks must be what the config says they are.
                        let stem = embed_key.strip_suffix(".weight").unwrap_or(&embed_key);
                        match cfg.tensor_format(&embed_key, format) {
                            Some(ProjectionFormat::Ggml(q)) if q.bits() == 8 => {}
                            other => {
                                return Err(Error::Config(format!(
                                    "embedding `{stem}` is stored as GGML blocks, which a table \
                                 is read from only as Q8; the config reads it as {}",
                                    match other {
                                        Some(ProjectionFormat::Ggml(q)) => format!("Q{}", q.bits()),
                                        Some(ProjectionFormat::Nvfp4(_)) => "NVFP4".into(),
                                        None => "dense (no quantization block)".into(),
                                    }
                                )))
                            }
                        }
                        QwenEmbedding::Q8(std::sync::Arc::new(
                            crate::primitives::quant::Q8RowEmbedding::from_stored(
                                stem,
                                t,
                                &cfg.embedding_device(&device),
                            )?,
                        ))
                    }
                    // A Qwen4 tier's table is Q8, so a load-time tier's is too.
                    None if cfg.is_qwen4_vocabulary_matrix(&embed_key)
                        && matches!(dense_format, Some(ProjectionFormat::Ggml(_))) =>
                    {
                        let table = req(embed_key.clone())?
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?;
                        let blocks = candle_core::quantized::QTensor::quantize(
                            &table,
                            crate::prepare::REMAINING_MATRIX_SPEC.dtype,
                        )?;
                        QwenEmbedding::Q8(std::sync::Arc::new(
                            crate::primitives::quant::Q8RowEmbedding::from_stored(
                                &embed_key,
                                &crate::primitives::quant::to_ggml_block_tensor(&blocks)?,
                                &cfg.embedding_device(&device),
                            )?,
                        ))
                    }
                    None => QwenEmbedding::Dense(
                        req(embed_key.clone())?.to_device(&cfg.embedding_device(&device))?,
                    ),
                },
            };
            let norm = match &cfg.qwen4 {
                Some(_) => None,
                None => Some(norm_w(join("norm.weight"))?),
            };
            let head_key = if prism.is_some() {
                prefix
                    .strip_suffix(".model")
                    .map(|root| format!("{root}.lm_head.weight"))
                    .unwrap_or_else(|| "lm_head.weight".to_string())
            } else {
                "lm_head.weight".to_string()
            };
            let lm_head = if !with_lm_head {
                None
            } else {
                Some(std::sync::Arc::new(
                    if let Some(weight) = prism.and_then(|registry| registry.get(&head_key)) {
                        Projection::load_prism(weight.clone())
                    } else if cfg.tie_word_embeddings {
                        match &embed_tokens {
                            QwenEmbedding::Dense(weight) => {
                                match w.native_projection(&embed_key, dtype, &device, None)? {
                                    Some(head) => head,
                                    None => {
                                        Projection::load_as(weight.clone(), None, dense_format)?
                                    }
                                }
                            }
                            // A tied stored table is the head's own blocks, as stored.
                            QwenEmbedding::Q8(_) => load_stored(
                                &embed_key,
                                stored(&embed_key)?.expect("a Q8 table is stored"),
                            )?,
                            QwenEmbedding::Prism(_) => return Err(Error::Config(
                                "Prism tied embeddings require an explicit lm_head packed tensor"
                                    .into(),
                            )),
                        }
                    } else if cfg.sensenova_loop.is_some() {
                        keyed_projection(w, &head_key, dtype, format, false, &device)?
                    } else if let Some(t) = stored(&head_key)? {
                        load_stored(&head_key, t)?
                    } else if let Some(head) =
                        w.checkpoint_projection(&head_key, dtype, &device, None)?
                    {
                        head
                    } else if let Some(head) =
                        crate::modelopt::modelopt_projection(w, &head_key, format, &device)?
                    {
                        head
                    } else {
                        let format = cfg.tensor_format(&head_key, dense_format);
                        Projection::load_as(req(head_key)?, None, format.as_ref())?
                    },
                ))
            };
            (embed_tokens, norm, lm_head)
        };
        if let WeightsAccess::Consuming(w) = &mut w_access {
            w.release_blocks();
        }

        let (visits, rope) = if let Some(plan) = cfg.sensenova_loop {
            let (freq, scale) = plan.yarn_frequencies();
            (plan.visits().collect(), Rope::scaled_neox(freq, scale))
        } else {
            (
                (0..cfg.num_layers).collect(),
                Rope::partial(cfg.rotary_dim(), cfg.rope_theta, false),
            )
        };
        let stack = match stack_source {
            StackSource::Sequential {
                source,
                window_size,
                prism_loader,
                ..
            } => {
                let shard_plan = source.resolve_shard_plan()?;
                Qwen35Stack::Sequential(Box::new(Qwen35SequentialStack {
                    shard_plan,
                    prefix: prefix.to_string(),
                    format: format.cloned(),
                    modelopt,
                    prism: prism_loader,
                    dtype,
                    device: device.clone(),
                    window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
                    observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
                }))
            }
            StackSource::Tp2 { group, source } => {
                let plan = crate::tp::validate_qwen35_tp2(&cfg, format)?;
                let dev0 = &group.devices()[0];
                let dev1 = &group.devices()[1];
                let mut rank0 = Vec::with_capacity(cfg.num_layers);
                let mut rank1 = Vec::with_capacity(cfg.num_layers);
                match source {
                    Some(src) => {
                        let shard_plan = src.resolve_shard_plan()?;
                        for i in 0..cfg.num_layers {
                            let layer_w = shard_plan.open_for_layer(i, &Device::Cpu)?;
                            let [l0, l1] = tp::build_tp2_decoder_layer_pair(
                                &layer_w,
                                prefix,
                                &cfg,
                                &plan,
                                format,
                                dtype,
                                [dev0, dev1],
                                i,
                            )?;
                            drop(layer_w);
                            rank0.push(l0);
                            rank1.push(l1);
                        }
                    }
                    None => {
                        for i in 0..cfg.num_layers {
                            let [l0, l1] = tp::build_tp2_decoder_layer_pair(
                                w_access.as_ref(),
                                prefix,
                                &cfg,
                                &plan,
                                format,
                                dtype,
                                [dev0, dev1],
                                i,
                            )?;
                            rank0.push(l0);
                            rank1.push(l1);
                        }
                    }
                }
                let rank1_device_rope = DeviceRope::new(&rope, dev1)?;
                Qwen35Stack::Tp2(Box::new(tp::Qwen35Tp2Stack {
                    group,
                    ranks: [rank0, rank1],
                    rank1_device_rope,
                }))
            }
            StackSource::Resident => {
                let mut layers = Vec::with_capacity(cfg.num_layers);
                for i in 0..cfg.num_layers {
                    let layer = build_decoder_layer(
                        &mut w_access,
                        prefix,
                        &cfg,
                        format,
                        modelopt,
                        prism,
                        dtype,
                        &device,
                        i,
                    )?;
                    layers.push(layer);
                }
                Qwen35Stack::Resident(layers)
            }
        };
        let device_rope = DeviceRope::new(&rope, &device)?;
        let device_positions = if stack.is_sequential() {
            false
        } else {
            crate::primitives::device_positions_default(&device)
        };
        let qwen4 = cfg
            .qwen4
            .as_ref()
            .map(|qwen4| {
                let mixer = join("hyper_connection_mixer");
                qwen4::Decoder::load(w_access.as_ref(), &mixer, &cfg, qwen4, dtype, dense_format)
            })
            .transpose()?;
        let exact_qwen4_rows = qwen4.is_some()
            && device.is_cuda()
            && matches!(dtype, DType::BF16 | DType::F16)
            && !modelopt
            && !matches!(format, Some(ProjectionFormat::Nvfp4(_)));
        if let Qwen35Stack::Tp2(tp) = &stack {
            crate::tp::trim_cuda_mem_pools(tp.group.devices());
        }
        Ok(Self {
            exact_qwen4_rows,
            visits,
            qwen4,
            embed_tokens,
            stack,
            norm,
            lm_head,
            device_rope,
            device_positions,
            rope,
            eps,
            cfg,
            dtype,
            device,
            quantized: format.is_some() || prism.is_some(),
            step_kv_cache: KvCacheKind::Static,
            attn_formulation: AttnFormulation::Gqa,
            prism: prism.is_some(),
            head_rows: std::sync::OnceLock::new(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_decoder_layer(
    w_access: &mut WeightsAccess<'_>,
    prefix: &str,
    cfg: &Qwen35Config,
    format: Option<&ProjectionFormat>,
    modelopt: bool,
    prism: Option<&PrismRegistry>,
    dtype: DType,
    device: &Device,
    i: usize,
) -> Result<DecoderLayer> {
    let eps = cfg.rms_norm_eps as f64;
    let join = |s: &str| -> String {
        if prefix.is_empty() {
            s.to_string()
        } else {
            format!("{prefix}.{s}")
        }
    };
    let key_dim = (cfg.linear_key_head_dim * cfg.linear_num_key_heads) as usize;
    let value_dim = (cfg.linear_value_head_dim * cfg.linear_num_value_heads) as usize;
    let conv_dim = key_dim * 2 + value_dim;
    let groups = (cfg.num_heads / cfg.num_kv_heads) as usize;
    let gate_dtype = if cfg.sensenova_loop.is_some() {
        DType::BF16
    } else {
        dtype
    };
    let hv = cfg.linear_num_value_heads as usize;
    let nh = cfg.num_heads as usize;
    let nkv = cfg.num_kv_heads as usize;
    let hd = cfg.head_dim as usize;
    let layer_consumed = std::cell::RefCell::new(Vec::new());
    let layer = {
        let w = w_access.as_ref();
        let req = |key: String| -> Result<Tensor> { dense_weight(w, &key, dtype) };
        let norm_w = |key: String| -> Result<Tensor> {
            let weight = if cfg.f32_output_gate().is_some() {
                dense_weight(w, &key, DType::F32)?
            } else {
                req(key)?
            };
            checkpoint_norm_weight(weight, prism.is_some())
        };
        let proj_q = |key: String| -> Result<Projection> {
            match prism.and_then(|registry| registry.get(&key)) {
                Some(weight) => Ok(Projection::load_prism(weight.clone())),
                None => {
                    debug_assert_priced(&key, format);
                    let format = cfg.tensor_format(&key, format);
                    keyed_projection(w, &key, dtype, format.as_ref(), modelopt, device)
                }
            }
        };
        let horiz_ctx = HorizLoadCtx {
            w,
            cfg,
            dtype,
            base_format: format,
            modelopt,
            prism,
            device,
            consumed: Some(&layer_consumed),
        };
        let lp = |s: &str| join(&format!("layers.{i}.{s}"));
        let mixer = if cfg.is_linear(i) {
            // conv1d.weight is [conv_dim, 1, K] (HF) → squeeze the singleton to [conv_dim, K].
            let conv_weight = req(lp("linear_attn.conv1d.weight"))?
                .reshape((conv_dim, cfg.linear_conv_kernel_dim as usize))?;
            let qkv_key = lp("linear_attn.in_proj_qkv.weight");
            let z_key = lp("linear_attn.in_proj_z.weight");
            let a_key = lp("linear_attn.in_proj_a.weight");
            let b_key = lp("linear_attn.in_proj_b.weight");
            let in_proj = DeltaInProj::keyed(
                horiz_ctx,
                [
                    HorizPart {
                        key: &qkv_key,
                        width: conv_dim,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &z_key,
                        width: value_dim,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &a_key,
                        width: hv,
                        quantized_slot: false,
                    },
                    HorizPart {
                        key: &b_key,
                        width: hv,
                        quantized_slot: false,
                    },
                ],
            )?;
            Mixer::Delta(GatedDeltaNet {
                adapters: Default::default(),
                f32_gate: cfg.f32_output_gate(),
                round_once: cfg.round_once(),
                in_proj,
                conv_weight,
                a_log: dense_weight(w, &lp("linear_attn.A_log"), gate_dtype)?,
                dt_bias: dense_weight(w, &lp("linear_attn.dt_bias"), gate_dtype)?,
                norm_weight: req(lp("linear_attn.norm.weight"))?,
                out_proj: proj_q(lp("linear_attn.out_proj.weight"))?,
                num_k_heads: cfg.linear_num_key_heads as usize,
                num_v_heads: hv,
                head_k_dim: cfg.linear_key_head_dim as usize,
                head_v_dim: cfg.linear_value_head_dim as usize,
                key_dim,
                value_dim,
                conv_dim,
                conv_kernel: cfg.linear_conv_kernel_dim as usize,
                eps,
            })
        } else {
            let q_key = lp("self_attn.q_proj.weight");
            let k_key = lp("self_attn.k_proj.weight");
            let v_key = lp("self_attn.v_proj.weight");
            let qkv = HorizGroup::keyed(
                horiz_ctx,
                [
                    HorizPart {
                        key: &q_key,
                        width: nh * hd * 2,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &k_key,
                        width: nkv * hd,
                        quantized_slot: true,
                    },
                    HorizPart {
                        key: &v_key,
                        width: nkv * hd,
                        quantized_slot: true,
                    },
                ],
            )?;
            Mixer::Attn(Qwen35Attention {
                adapters: Default::default(),
                qkv,
                o_proj: proj_q(lp("self_attn.o_proj.weight"))?,
                q_norm: norm_w(lp("self_attn.q_norm.weight"))?,
                k_norm: norm_w(lp("self_attn.k_norm.weight"))?,
                num_heads: nh,
                num_kv_heads: nkv,
                head_dim: hd,
                groups,
                scale: (cfg.head_dim as f32).powf(-0.5),
                eps,
                round_once: cfg.round_once(),
            })
        };
        let ffn = build_ffn(horiz_ctx, &join(&format!("layers.{i}.")), &proj_q, true)?;
        let residual = match &cfg.qwen4 {
            Some(qwen4) => Residual::Streams(Box::new(qwen4::LayerStreams::load(
                w,
                &join(&format!("layers.{i}")),
                qwen4.ngram.layers.contains(&i),
                !cfg.is_linear(i),
                cfg,
                qwen4,
                dtype,
            )?)),
            None => Residual::Norms(Norms {
                routers: cfg
                    .sensenova_loop
                    .filter(|plan| plan.mhc(i))
                    .map(|_| {
                        mhc::Routers::load(
                            w,
                            join(&format!("layers.{i}")),
                            i,
                            cfg.hidden_size as usize,
                        )
                    })
                    .transpose()?,
                input_ln: norm_w(lp("input_layernorm.weight"))?,
                post_ln: norm_w(lp("post_attention_layernorm.weight"))?,
            }),
        };
        DecoderLayer {
            residual,
            mixer,
            ffn,
            eps,
        }
    };
    if let WeightsAccess::Consuming(wm) = w_access {
        for key in layer_consumed.into_inner() {
            wm.remove_tensor(&key);
        }
        wm.release_blocks();
    }
    Ok(layer)
}

impl KvCache for Qwen35Cache {
    fn offset(&self) -> i32 {
        Qwen35Cache::offset(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn batch_size(&self) -> i32 {
        if let Some(paged) = &self.paged_kv {
            return i32::from(paged.offset() > 0);
        }
        self.layers
            .iter()
            .find_map(|l| match l {
                Qwen35LayerCache::Attn(a) => a.kv.as_ref().map(|(k, _)| k.dims()[0] as i32),
                Qwen35LayerCache::StaticAttn(s) => (s.offset() > 0).then(|| s.batch_size()),
                Qwen35LayerCache::Delta(_) => None,
            })
            .unwrap_or(0)
    }

    fn reset(&mut self) {
        Qwen35Cache::reset(self)
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    // The hybrid cache is driven natively by `Qwen35Model` (which downcasts via `as_any_mut`); the
    // softmax-only trait mutators below are never invoked through the trait object on this path.
    fn update(
        &mut self,
        _layer: usize,
        _keys: &Tensor,
        _values: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        Err(Error::Msg(
            "Qwen35Cache: generic KvCache::update is not supported (hybrid cache is driven natively)"
                .into(),
        ))
    }

    fn retain_sequences(&mut self, _keep: &[i32]) -> Result<()> {
        Err(Error::Msg(
            "Qwen35Cache: retain_sequences not supported".into(),
        ))
    }

    // Rollback through the trait object: exact where a checkpoint exists (see `rollback_to`).
    fn truncate(&mut self, len: i32) -> Result<()> {
        Qwen35Cache::rollback_to(self, len)
    }
}

impl StepModel for Qwen35Model {
    type Cache = Qwen35Cache;

    fn single_row_target(&self) -> bool {
        // Match `exact_prefill` (`streams_hidden`): serialize speculative verify rows only when
        // a Qwen4 LoRA adapter is actually installed, restoring batched verify speed for
        // unadapted Qwen4 on both TP=1 and TP=2.
        Self::should_serialize_qwen4_rows(self.exact_qwen4_rows, self.has_qwen4_adapter())
    }

    /// A cache that can roll back [`STEP_MAX_CHECKPOINTS`] positions (its rings are allocated by
    /// the first forward — this constructor cannot fail).
    fn new_cache(&self) -> Qwen35Cache {
        self.new_cache_with_checkpoints(STEP_MAX_CHECKPOINTS)
    }

    /// The static cache sized for `capacity + overshoot` positions (or the growing reference cache
    /// when [`set_step_kv_cache`](Qwen35Model::set_step_kv_cache) selected it), whose linear
    /// layers can roll back `overshoot + 1` positions: a verify step with `K = overshoot` drafts
    /// writes `K + 1` positions and may roll back to any of them or to its start. Every ring is
    /// allocated here, so the request fails closed with the device's error rather than at its
    /// first forward.
    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<Qwen35Cache> {
        let _timed = crate::decode::step_profile::event("allocate the sequence", capacity);
        let depth = overshoot.saturating_add(1);
        let mut cache = match self.step_kv_cache {
            KvCacheKind::Static => {
                self.new_static_cache(capacity.saturating_add(overshoot), depth)?
            }
            KvCacheKind::Growing => self.new_cache_with_checkpoints(depth),
        };
        cache.preallocate_recurrent()?;
        Ok(cache)
    }

    /// [`AttnFormulation::DecodeAttention`] when the request's cached steps attend with the
    /// length-aware decode attention (sc-24441): a cache that stages device positions, or — the
    /// condition the model's `decode_start` takes it on under — a model whose device
    /// positions are active with the un-expanded selector. Otherwise the static cache attends
    /// un-expanded ([`AttnFormulation::Gqa`]) and a growing cache runs the model's selector.
    fn attn_formulation(&self, cache: &Qwen35Cache) -> AttnFormulation {
        if cache.device_positions().is_some() {
            return AttnFormulation::DecodeAttention;
        }
        match cache.kv_kind() {
            KvCacheKind::Static => self.decode_attention_formulation(AttnFormulation::Gqa),
            KvCacheKind::Growing => self.decode_attention_formulation(self.attn_formulation),
        }
    }

    /// Replayable as a CUDA graph (stories sc-24134, sc-24441) when every per-step position is
    /// device data: with device positions on (the CUDA default) a step reads its RoPE positions,
    /// KV write index, attention length and DeltaNet ring slots from the cache's staged buffers.
    /// Still declared uncapturable, so the runner refuses before any capture: an MoE block
    /// (35B-A3B) whose experts no indexed kernel serves — Prism-packed, a mixed or biased bank,
    /// NVFP4 with the decode GEMV off, a kernel that does not compile, any bank off CUDA —
    /// dispatches them from host-read routes (`moe_expert_host_dispatch:<cause>`, sc-24440; dense,
    /// GGML, MLX-affine Q8 and NVFP4 banks are dispatched on the device and capture); with device
    /// positions off the positions are Rust-side scalars
    /// (`positions_host_scalar`); and a model the device path does not serve says why
    /// ([`Qwen35Model::device_positions_support`]).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        match &self.stack {
            Qwen35Stack::Resident(layers) => {
                if let Some(reason) = layers.iter().find_map(|l| match &l.ffn {
                    Ffn::Moe(m) => m.graph_refusal(),
                    Ffn::Dense(_) => None,
                }) {
                    return Err(reason);
                }
            }
            Qwen35Stack::Tp2(tp) => {
                tp.graph_support()?;
            }
            Qwen35Stack::Sequential(_) => {
                return Err("sequential_layer_residency");
            }
        }
        if !self.device_positions {
            return Err("positions_host_scalar");
        }
        self.device_positions_support()
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn extra_graph_devices(&self) -> &[Device] {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.extra_devices(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => &[],
        }
    }

    fn graph_allowed_host_ranges(&self) -> Vec<(usize, usize)> {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.graph_allowed_host_ranges(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => Vec::new(),
        }
    }

    fn independent_extra_graph_streams(&self) -> bool {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.uses_independent_rank_graphs(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => false,
        }
    }

    fn check_collective_error(&self) -> Result<()> {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.check_collective_error(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => Ok(()),
        }
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size as usize
    }

    fn stage_step(&self, cache: &mut Qwen35Cache, tokens: &StepTokens<'_>) -> Result<()> {
        let Some(qwen4) = &self.qwen4 else {
            return cache.stage_positions();
        };
        let ids = match tokens {
            StepTokens::Host(ids) => ids.iter().map(|&id| id as u32).collect(),
            StepTokens::Device(ids) => host_ids(ids)?,
        };
        self.stage_streams(qwen4, cache, &ids)
    }

    fn forward_step(
        &self,
        cache: &mut Qwen35Cache,
        request: StepRequest<'_>,
    ) -> Result<StepOutput> {
        self.forward_step_tapped(cache, request, None)
    }

    /// Every cache this model builds keeps a tree branch (feature SW-F328); a SenseNova-Loop
    /// decoder has no tree forward ([`Qwen35Config::tree_unsupported`]).
    fn tree_unsupported(&self, cache: &Qwen35Cache) -> Option<&'static str> {
        self.cfg
            .tree_unsupported()
            .or_else(|| DecodeCache::tree_unsupported(cache))
    }

    /// The tree rows on the host path at the cache's position: each row at the RoPE position of
    /// its depth (plus the cache's RoPE delta), every DeltaNet layer recurring along the row's
    /// branch from the live state, every attention layer attending through the ancestor-only
    /// mask. The attention KV holds every row afterwards and the DeltaNet layers the per-row
    /// states, until the cache commits a branch or aborts.
    fn forward_tree(&self, cache: &mut Qwen35Cache, tree: &TreeVerify<'_>) -> Result<TreeOutput> {
        self.tree_forward(cache, tree, None)
    }

    fn tree_graph_bucket(
        &self,
        cache: &Qwen35Cache,
        tree: &TreeVerify<'_>,
    ) -> Result<Option<usize>> {
        self.tree_graph_bucket_impl(cache, tree)
    }

    fn prepare_tree_workspace(&self, cache: &mut Qwen35Cache, _bucket: usize) -> Result<()> {
        self.prepare_tree_workspace_impl(cache)
    }

    fn stage_tree_verify(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
    ) -> Result<()> {
        self.stage_tree_verify_impl(cache, tree, bucket)
    }

    fn forward_tree_bucket(
        &self,
        cache: &mut Qwen35Cache,
        bucket: usize,
        want_hidden: bool,
    ) -> Result<TreeOutput> {
        self.forward_tree_bucket_internal(cache, bucket, want_hidden, None)
    }

    fn attach_tree_replay(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
        is_graph_replay: bool,
    ) -> Result<()> {
        self.attach_tree_replay_impl(cache, tree, bucket, is_graph_replay)
    }
}

/// The rows a Qwen4 forward returns for a proposer beside the ones its LM head reads.
#[derive(Clone, Copy)]
enum KeptRows<'a> {
    None,
    /// The residual streams after the last layer `[1, S, count · hidden]`, which the MTP head
    /// continues.
    Streams,
    /// What a block draft reads of these layers, at most the last rows of that many ([`Taps`]).
    Taps(&'a [usize], Option<usize>),
}

/// A block draft's target taps over one forward (SW-F360): each tapped layer's last `keep` rows
/// copied straight into their column band of one `[B, n, layers × hidden]` buffer, so the taps are
/// held once (as the request pricing counts them), never as per-layer copies plus their
/// concatenation. The buffer is allocated once per forward and filled by device copies, so a
/// captured verify step stages its taps in its own fixed buffer.
struct Taps<'a> {
    layers: &'a [usize],
    keep: Option<usize>,
    buffer: Option<Tensor>,
    filled: Vec<bool>,
}

impl<'a> Taps<'a> {
    fn new(layers: &'a [usize], keep: Option<usize>) -> Self {
        Self {
            layers,
            keep,
            buffer: None,
            filled: vec![false; layers.len()],
        }
    }

    /// Take decoder layer `i`'s output `h` `[B, S, hidden]` if `i` is tapped.
    fn take(&mut self, i: usize, h: &Tensor) -> Result<()> {
        let (b, s, hidden) = h.dims3()?;
        let n = self.keep.map_or(s, |k| k.min(s));
        let width = self.layers.len() * hidden;
        for (j, _) in self.layers.iter().enumerate().filter(|(_, &l)| l == i) {
            let buffer = match &self.buffer {
                Some(buffer) => buffer,
                // SAFETY: every column band is written before the buffer is read (a band left
                // unwritten is refused by `finish`).
                None => self
                    .buffer
                    .insert(unsafe { Tensor::empty((b, n, width), h.dtype(), h.device())? }),
            };
            // `[B, n, hidden]` into columns `j·hidden..` of `[B, n, layers·hidden]`: one strided
            // device copy per layer (the reshapes are views of the same storage).
            let rows = h.narrow(1, s - n, n)?.contiguous()?;
            buffer.reshape((b * n, width))?.slice_set(
                &rows.reshape((b * n, hidden))?,
                1,
                j * hidden,
            )?;
            self.filled[j] = true;
        }
        Ok(())
    }

    /// The filled buffer, or a refusal naming a tapped layer outside this `num_layers`-layer
    /// target.
    fn finish(self, num_layers: usize) -> Result<Tensor> {
        match self.buffer {
            Some(taps) if self.filled.iter().all(|&f| f) => Ok(taps),
            _ => Err(Error::Config(format!(
                "tapped layers {:?} outside this {num_layers}-layer target",
                self.layers
            ))),
        }
    }
}

/// Copy a prefill piece into the final sequence buffer so a long prompt retains a
/// bounded number of temporary device allocations even when it advances one row at a time.
fn store_prefill_rows(
    out: &mut Option<Tensor>,
    piece: Tensor,
    total: usize,
    at: usize,
) -> Result<()> {
    if piece.dim(1)? == total {
        *out = Some(piece);
        return Ok(());
    }
    let buffer = match out {
        Some(buffer) => buffer,
        None => {
            let mut dims = piece.dims().to_vec();
            dims[1] = total;
            out.insert(Tensor::zeros(dims, piece.dtype(), piece.device())?)
        }
    };
    Ok(buffer.slice_set(&piece.contiguous()?, 1, at)?)
}

/// A block draft's rows of a Qwen4 layer are what the next layer `i` reads of its streams, `x`.
fn take_input(taps: &mut Option<Taps<'_>>, i: usize, x: &Tensor) -> Result<()> {
    match (taps, i.checked_sub(1)) {
        (Some(taps), Some(layer)) => taps.take(layer, x),
        _ => Ok(()),
    }
}

impl crate::decode::Decode for Qwen35Model {
    fn make_cache(&self) -> Box<dyn KvCache> {
        Box::new(self.new_cache())
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn step(&self, input_ids: &Tensor, cache: &mut dyn KvCache, offset: i32) -> Result<Tensor> {
        let cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| Error::Msg("Qwen35Model::step: cache is not a Qwen35Cache".into()))?;
        self.decode_logits(input_ids, cache, offset)
    }

    fn check_collective_error(&self) -> Result<()> {
        match &self.stack {
            Qwen35Stack::Tp2(tp) => tp.group.check_collective_error(),
            Qwen35Stack::Resident(_) | Qwen35Stack::Sequential(_) => Ok(()),
        }
    }
}

impl crate::models::VlmDecode for Qwen35Model {
    fn embed_input_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        Qwen35Model::embed_input_ids(self, input_ids)
    }

    fn splice_vision_features(
        &self,
        embeds: &Tensor,
        input_ids: &[i32],
        vision_features: &Tensor,
        placeholder_tokens: &[i32],
    ) -> Result<Tensor> {
        deepstack::splice_vision_features(embeds, input_ids, vision_features, placeholder_tokens)
    }

    fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<crate::models::MropePositions> {
        deepstack::mrope_positions_mm(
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
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor> {
        // The hybrid decoder drives its own `Qwen35Cache` (the same downcast `Decode::step` does).
        let cache = cache
            .as_any_mut()
            .downcast_mut::<Qwen35Cache>()
            .ok_or_else(|| Error::Msg("qwen3_5 prefill: expected a Qwen35Cache".into()))?;
        self.decode_logits_from_embeds_deepstack(
            embeds,
            positions,
            cache,
            visual_pos_mask,
            deepstack,
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::primitives::moe::ExpertPart;
    use serde_json::json;
    use std::collections::HashMap;

    #[test]
    fn stacked_checkpoint_experts_keep_row_boundaries_without_a_forward() {
        let dir = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let key = "model.layers.0.mlp.experts.gate_up_proj";
        let codes =
            Tensor::from_raw_buffer(&[0x38; 32], DType::F8E4M3, &[2, 4, 4], &device).unwrap();
        candle_core::safetensors::save(
            &std::collections::HashMap::from([(key, codes)]),
            dir.path().join("experts.safetensors"),
        )
        .unwrap();
        let weights = Weights::from_dir(dir.path(), &device).unwrap();
        let mode = crate::primitives::projection::QuantizedMode::Matmul;
        let ops = super::stacked_expert_projections(
            &weights,
            key,
            DType::F32,
            &device,
            None,
            mode,
            [2, 4, 4],
            2,
        )
        .unwrap();
        assert_eq!(ops.len(), 4);
        for op in ops {
            assert_eq!(op.dims(), (2, 4));
            assert_eq!(op.resident_bytes(), Some(8 * 4));
        }
        assert!(super::stacked_expert_projections(
            &weights,
            key,
            DType::F32,
            &device,
            None,
            mode,
            [4, 2, 4],
            2
        )
        .is_err());
    }

    /// The fused GDN input preparation (conv + SiLU, q/k L2 norms, gates) is bit-identical to the
    /// op chains `GatedDeltaNet::forward_at` runs without it, over decode, verify and prefill
    /// step lengths, with zeros and large magnitudes in the inputs.
    #[cfg(feature = "cuda")]
    #[test]
    pub(crate) fn fused_gdn_prep_matches_the_op_chains_bit_for_bit() {
        use crate::primitives::gated_delta::{
            causal_depthwise_conv_traced, sensenova_depthwise_conv, with_unfused_prep,
        };
        let Ok(device) = crate::device::new_cuda_for_test() else {
            eprintln!("skipped: no CUDA device");
            return;
        };
        if candle_quant_kernels::gdn_prep_available(&device).is_err() {
            eprintln!("skipped: the fused kernels do not compile here");
            return;
        }
        let mut seed = 0x2545_f491u32;
        let mut sample = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let x = ((seed % 20001) as f32 / 10000.0 - 1.0) * scale;
                    match i % 97 {
                        0 => 0.0,
                        1 => x * 40.0,
                        _ => x,
                    }
                })
                .collect()
        };
        let bf = |v: Vec<f32>, dims: &[usize]| {
            Tensor::from_vec(v, dims, &device)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let bits16 = |t: &Tensor| -> Vec<u16> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<half::bf16>()
                .unwrap()
                .into_iter()
                .map(|x| x.to_bits())
                .collect()
        };
        let bits32 = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        let (b, hk, hv, dv) = (1usize, 2usize, 6usize, 32usize);
        // `wide`: the decoders that keep this math in f32, Qwen4 among them with its ten taps.
        for (dk, kk, wide) in [
            (64usize, 4usize, false),
            (128, 4, false),
            (64, 4, true),
            (128, 10, true),
        ] {
            let causal = if wide {
                sensenova_depthwise_conv
            } else {
                causal_depthwise_conv_traced
            };
            let chain = |t: &Tensor| match wide {
                true => t.to_dtype(DType::F32).unwrap(),
                false => t.clone(),
            };
            let c = 2 * hk * dk + hv * dv;
            let q_scale = (dk as f64).powf(-0.5);
            for s in [1usize, 4, 9] {
                let x = bf(sample(b * s * c, 2.0), &[b, s, c]);
                let state = bf(sample(b * (kk - 1) * c, 2.0), &[b, kk - 1, c]);
                let w = bf(sample(c * kk, 0.6), &[c, kk]);
                let (fused_out, fused_trace) = causal(&x, &w, &state).unwrap();
                let (ref_out, ref_trace) = with_unfused_prep(|| causal(&x, &w, &state)).unwrap();
                assert_eq!(
                    bits16(&fused_out),
                    bits16(&ref_out),
                    "conv dk {dk} s {s} wide {wide}"
                );
                for ti in 0..s {
                    assert_eq!(
                        bits16(&fused_trace.tail_after(ti).unwrap()),
                        bits16(&ref_trace.tail_after(ti).unwrap()),
                        "conv tail {ti} dk {dk} s {s} wide {wide}"
                    );
                }

                let (q, k, v) =
                    candle_quant_kernels::gdn_qkv(&ref_out, hk, dk, hv, dv, 1e-6, q_scale, wide)
                        .unwrap();
                let split = |at: usize, len: usize, heads: usize, d: usize| {
                    ref_out
                        .narrow(2, at, len)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                        .reshape((b, s, heads, d))
                        .unwrap()
                };
                let rq = l2norm(&chain(&split(0, hk * dk, hk, dk)), 1e-6)
                    .unwrap()
                    .affine(q_scale, 0.0)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let rk = l2norm(&chain(&split(hk * dk, hk * dk, hk, dk)), 1e-6)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let rv = split(2 * hk * dk, hv * dv, hv, dv)
                    .to_dtype(DType::F32)
                    .unwrap();
                assert_eq!(bits32(&q), bits32(&rq), "q dk {dk} s {s} wide {wide}");
                assert_eq!(bits32(&k), bits32(&rk), "k dk {dk} s {s} wide {wide}");
                assert_eq!(bits32(&v), bits32(&rv), "v dk {dk} s {s} wide {wide}");

                let a = bf(sample(b * s * hv, 6.0), &[b, s, hv]);
                let bb = bf(sample(b * s * hv, 6.0), &[b, s, hv]);
                let a_log = bf(sample(hv, 1.5), &[hv]);
                let dt_bias = bf(sample(hv, 2.0), &[hv]);
                let rg = compute_g(&chain(&a), &a_log, &dt_bias)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                for round_once in [false, true] {
                    let (g, beta) = candle_quant_kernels::gdn_gates(
                        &a, &bb, &a_log, &dt_bias, wide, round_once,
                    )
                    .unwrap();
                    let rbeta = gate_sigmoid(&bb, round_once)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap();
                    assert_eq!(bits32(&g), bits32(&rg), "g dk {dk} s {s} wide {wide}");
                    assert_eq!(
                        bits32(&beta),
                        bits32(&rbeta),
                        "beta dk {dk} s {s} wide {wide} rounded once {round_once}"
                    );
                }
            }
        }
    }

    /// SW-7099 review: in a ModelOpt checkpoint a weight without `.weight_scale` (a dense
    /// `lm_head`) loads dense under the load's quantized format, where a dense checkpoint's
    /// weight is quantized in that format.
    #[test]
    fn a_modelopt_checkpoints_scale_less_weight_stays_dense() {
        let head = |map: &mut HashMap<String, Tensor>| {
            map.insert(
                "lm_head.weight".into(),
                Tensor::zeros((8, 256), DType::F32, &Device::Cpu).unwrap(),
            );
        };
        let mut modelopt = HashMap::new();
        head(&mut modelopt);
        modelopt.insert(
            "layers.0.mlp.down_proj.weight_scale".into(),
            Tensor::zeros((8, 16), DType::U8, &Device::Cpu).unwrap(),
        );
        let modelopt = Weights::from_map(modelopt, Device::Cpu);
        let mut dense = HashMap::new();
        head(&mut dense);
        let dense = Weights::from_map(dense, Device::Cpu);
        assert!(crate::modelopt::is_modelopt_checkpoint(&modelopt));
        assert!(!crate::modelopt::is_modelopt_checkpoint(&dense));

        let q4 = ProjectionFormat::from(QuantSpec::q4());
        let load = |w: &Weights| {
            let flag = crate::modelopt::is_modelopt_checkpoint(w);
            keyed_projection(
                w,
                "lm_head.weight",
                DType::F32,
                Some(&q4),
                flag,
                &Device::Cpu,
            )
            .unwrap()
            .kind()
        };
        use crate::primitives::projection::ProjectionKind;
        assert_eq!(load(&modelopt), ProjectionKind::Dense);
        assert_eq!(load(&dense), ProjectionKind::Ggml);
        assert!(scale_less_format(true, Some(&q4)).is_none());
        assert!(scale_less_format(false, Some(&q4)).is_some());
    }

    /// sc-24437: a prefix snapshot owns compact copies of exactly the positions it holds — never a
    /// view into the live cache's static KV buffer, which would pin that whole buffer beyond the
    /// bytes the entry is charged for.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_prefix_snapshot_holds_compact_copies_of_its_positions() {
        use crate::decode::{StepModel, StepRequest};
        let (_, model) = text_model();
        let mut cache = model.new_cache_for(32, 3).unwrap();
        model
            .forward_step(&mut cache, StepRequest::last(&[3, 9, 4, 11, 3, 9, 4, 11]))
            .unwrap();
        let state = cache.prefix_snapshot().unwrap();
        let pinned = crate::primitives::decode_cache::pinned_f32_elems;
        for layer in &state.layers {
            if let Qwen35PrefixLayer::Delta(Some((conv, ssm))) = layer {
                for t in [conv, ssm] {
                    assert_eq!(pinned(t), t.elem_count(), "{:?}", t.layout());
                }
            }
        }
        let mut attention = 0;
        for layer in &state.layers {
            if let Qwen35PrefixLayer::Attn(Some((k, v))) = layer {
                for t in [k, v] {
                    assert_eq!(t.dim(2).unwrap(), 8);
                    assert_eq!(
                        pinned(t),
                        t.elem_count(),
                        "the entry pins more than it holds: {:?}",
                        t.layout()
                    );
                }
                attention += 1;
            }
        }
        assert!(attention > 0, "the fixture has full-attention layers");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::a_prefix_snapshot_holds_compact_copies_of_its_positions");
    }

    #[test]
    fn published_prism_norm_multiplier_matches_independent_rms_oracle() {
        let source = vec![1.0583496f32, 0.9418945, 1.3125, 1.957_031_3];
        let x = vec![0.25f32, -0.5, 1.25, -2.0];
        let weight = checkpoint_norm_weight(
            Tensor::from_vec(source.clone(), 4, &Device::Cpu).unwrap(),
            true,
        )
        .unwrap();
        let got = rms_norm(
            &Tensor::from_vec(x.clone(), (1, 4), &Device::Cpu).unwrap(),
            &weight,
            1e-6,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        let inv = (x.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-6)
            .sqrt()
            .recip();
        for (i, value) in got.iter().enumerate() {
            let expected = x[i] * inv * source[i];
            assert!(
                (value - expected).abs() < 1e-5,
                "lane {i}: {value} != {expected}"
            );
        }
        let dense = checkpoint_norm_weight(
            Tensor::from_vec(vec![0.0583496f32], 1, &Device::Cpu).unwrap(),
            false,
        )
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert!((dense[0] - source[0]).abs() < 1e-6);
    }

    pub(crate) fn cfg_json() -> Value {
        // 4 layers → schedule (interval 4): layers 0,1,2 linear, layer 3 full attention.
        json!({
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "vocab_size": 50, "rms_norm_eps": 1e-6, "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.5, "max_position_embeddings": 128,
                "tie_word_embeddings": false, "full_attention_interval": 4,
                "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                "linear_key_head_dim": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4
            },
            "vision_config": { "model_type": "qwen3_5" }
        })
    }

    #[test]
    fn frozen_qwen38_dense_config_matches_qwen35_decoder() {
        let value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../docs/reference/qwen38/config.json"
        )))
        .unwrap();
        let cfg = Qwen35Config::from_json(&value).unwrap();

        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.num_layers, 64);
        assert_eq!(cfg.intermediate_size, 17408);
        assert_eq!(cfg.num_heads, 24);
        assert_eq!(cfg.num_kv_heads, 4);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.vocab_size, 248320);
        assert_eq!(cfg.full_attention_interval, 4);
        assert_eq!(cfg.max_position_embeddings, 262144);
        assert_eq!(cfg.mrope_section_resolved(), [11, 11, 10]);
        assert_eq!(cfg.mtp_num_hidden_layers, 1);
        assert!(!cfg.mtp_use_dedicated_embeddings);
        assert!(cfg.moe.is_none());
    }

    #[test]
    fn frozen_qwen38_mtp_inventory_is_exact_and_fail_closed() {
        let value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../docs/reference/qwen38/config.json"
        )))
        .unwrap();
        let cfg = Qwen35Config::from_json(&value).unwrap();
        let mut keys = Qwen35Mtp::required_keys(&cfg, false);
        assert_eq!(
            Qwen35Mtp::required_keys(&cfg, true),
            keys,
            "dense: no experts"
        );
        keys.sort();
        let expected = [
            "mtp.fc.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.mlp.down_proj.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        ];
        assert_eq!(keys, expected);

        let scalar = || Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap();
        let complete = Weights::from_map(
            expected
                .iter()
                .map(|key| ((*key).to_string(), scalar()))
                .collect(),
            Device::Cpu,
        );
        assert!(Qwen35Mtp::complete_in(&complete, &cfg));
        let incomplete = Weights::from_map(
            expected[..expected.len() - 1]
                .iter()
                .map(|key| ((*key).to_string(), scalar()))
                .collect(),
            Device::Cpu,
        );
        assert!(!Qwen35Mtp::complete_in(&incomplete, &cfg));
    }

    /// sc-24438: a sparse-MoE config's MTP inventory is its predictor layer's MoE block in the
    /// snapshot's expert layout — the 35B-A3B's router, shared expert and either the fused
    /// (Qwen3.6) `gate_up_proj` / `down_proj` or the 256 per-expert (Qwen3.5) triples — never the
    /// dense MLP; `complete_in` reads the layout off the snapshot.
    #[test]
    fn a_moe_mtp_inventory_follows_the_expert_layout() {
        let mut value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../docs/reference/qwen38/config.json"
        )))
        .unwrap();
        let text = value["text_config"].as_object_mut().unwrap();
        text.insert("model_type".into(), serde_json::json!("qwen3_5_moe_text"));
        text.insert("num_experts".into(), serde_json::json!(256));
        text.insert("num_experts_per_tok".into(), serde_json::json!(8));
        text.insert("moe_intermediate_size".into(), serde_json::json!(512));
        text.insert(
            "shared_expert_intermediate_size".into(),
            serde_json::json!(512),
        );
        let cfg = Qwen35Config::from_json(&value).unwrap();
        let (fused, split) = (
            Qwen35Mtp::required_keys(&cfg, false),
            Qwen35Mtp::required_keys(&cfg, true),
        );
        let mlp = |keys: &[String]| {
            keys.iter()
                .filter(|k| k.starts_with("mtp.layers.0.mlp."))
                .count()
        };
        for keys in [&fused, &split] {
            assert!(!keys.contains(&"mtp.layers.0.mlp.gate_proj.weight".to_string()));
            for k in [
                "mtp.layers.0.mlp.gate.weight",
                "mtp.layers.0.mlp.shared_expert_gate.weight",
                "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            ] {
                assert!(keys.contains(&k.to_string()), "{k}");
            }
        }
        assert!(fused.contains(&"mtp.layers.0.mlp.experts.gate_up_proj".to_string()));
        assert_eq!(mlp(&fused), 5 + 2);
        assert!(split.contains(&"mtp.layers.0.mlp.experts.255.down_proj.weight".to_string()));
        assert_eq!(mlp(&split), 5 + 256 * 3);
    }

    /// A deterministic small tensor of shape `dims` (finite, non-degenerate), on CPU.
    fn t(map: &mut HashMap<String, Tensor>, key: &str, dims: &[usize]) {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        map.insert(
            key.to_string(),
            Tensor::from_vec(data, dims.to_vec(), &Device::Cpu).unwrap(),
        );
    }

    fn synthetic_weights_with_prefix(cfg: &Qwen35Config, pfx: &str) -> Weights {
        let h = cfg.hidden_size as usize;
        let key_dim = (cfg.linear_key_head_dim * cfg.linear_num_key_heads) as usize;
        let value_dim = (cfg.linear_value_head_dim * cfg.linear_num_value_heads) as usize;
        let conv_dim = key_dim * 2 + value_dim;
        let kk = cfg.linear_conv_kernel_dim as usize;
        let nh = cfg.num_heads as usize;
        let nkv = cfg.num_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let hv = cfg.linear_num_value_heads as usize;
        let inter = cfg.intermediate_size as usize;
        let mut m = HashMap::new();
        // The decoder can live under either VLM-wrapped or flat text-only roots; `lm_head` stays
        // at the checkpoint root in both layouts.
        t(
            &mut m,
            &format!("{pfx}.embed_tokens.weight"),
            &[cfg.vocab_size as usize, h],
        );
        t(&mut m, &format!("{pfx}.norm.weight"), &[h]);
        t(&mut m, "lm_head.weight", &[cfg.vocab_size as usize, h]);
        for i in 0..cfg.num_layers {
            let lp = |s: &str| format!("{pfx}.layers.{i}.{s}");
            t(&mut m, &lp("input_layernorm.weight"), &[h]);
            t(&mut m, &lp("post_attention_layernorm.weight"), &[h]);
            match &cfg.moe {
                None => {
                    t(&mut m, &lp("mlp.gate_proj.weight"), &[inter, h]);
                    t(&mut m, &lp("mlp.up_proj.weight"), &[inter, h]);
                    t(&mut m, &lp("mlp.down_proj.weight"), &[h, inter]);
                }
                Some(moe) => {
                    let ne = moe.num_experts as usize;
                    let mi = moe.moe_intermediate_size as usize;
                    let si = moe.shared_expert_intermediate_size as usize;
                    t(&mut m, &lp("mlp.experts.gate_up_proj"), &[ne, 2 * mi, h]);
                    t(&mut m, &lp("mlp.experts.down_proj"), &[ne, h, mi]);
                    t(&mut m, &lp("mlp.gate.weight"), &[ne, h]);
                    t(&mut m, &lp("mlp.shared_expert.gate_proj.weight"), &[si, h]);
                    t(&mut m, &lp("mlp.shared_expert.up_proj.weight"), &[si, h]);
                    t(&mut m, &lp("mlp.shared_expert.down_proj.weight"), &[h, si]);
                    t(&mut m, &lp("mlp.shared_expert_gate.weight"), &[1, h]);
                }
            }
            if cfg.is_linear(i) {
                t(
                    &mut m,
                    &lp("linear_attn.in_proj_qkv.weight"),
                    &[conv_dim, h],
                );
                t(&mut m, &lp("linear_attn.in_proj_z.weight"), &[value_dim, h]);
                t(&mut m, &lp("linear_attn.in_proj_a.weight"), &[hv, h]);
                t(&mut m, &lp("linear_attn.in_proj_b.weight"), &[hv, h]);
                t(&mut m, &lp("linear_attn.conv1d.weight"), &[conv_dim, 1, kk]);
                t(&mut m, &lp("linear_attn.A_log"), &[hv]);
                t(&mut m, &lp("linear_attn.dt_bias"), &[hv]);
                t(
                    &mut m,
                    &lp("linear_attn.norm.weight"),
                    &[cfg.linear_value_head_dim as usize],
                );
                t(&mut m, &lp("linear_attn.out_proj.weight"), &[h, value_dim]);
            } else {
                t(&mut m, &lp("self_attn.q_proj.weight"), &[nh * hd * 2, h]);
                t(&mut m, &lp("self_attn.k_proj.weight"), &[nkv * hd, h]);
                t(&mut m, &lp("self_attn.v_proj.weight"), &[nkv * hd, h]);
                t(&mut m, &lp("self_attn.o_proj.weight"), &[h, nh * hd]);
                t(&mut m, &lp("self_attn.q_norm.weight"), &[hd]);
                t(&mut m, &lp("self_attn.k_norm.weight"), &[hd]);
            }
        }
        if cfg.mtp_num_hidden_layers == 1 {
            t(&mut m, "mtp.fc.weight", &[h, 2 * h]);
            t(&mut m, "mtp.pre_fc_norm_embedding.weight", &[h]);
            t(&mut m, "mtp.pre_fc_norm_hidden.weight", &[h]);
            t(&mut m, "mtp.norm.weight", &[h]);
            let lp = |s: &str| format!("mtp.layers.0.{s}");
            t(&mut m, &lp("input_layernorm.weight"), &[h]);
            t(&mut m, &lp("post_attention_layernorm.weight"), &[h]);
            t(&mut m, &lp("self_attn.q_proj.weight"), &[nh * hd * 2, h]);
            t(&mut m, &lp("self_attn.k_proj.weight"), &[nkv * hd, h]);
            t(&mut m, &lp("self_attn.v_proj.weight"), &[nkv * hd, h]);
            t(&mut m, &lp("self_attn.o_proj.weight"), &[h, nh * hd]);
            t(&mut m, &lp("self_attn.q_norm.weight"), &[hd]);
            t(&mut m, &lp("self_attn.k_norm.weight"), &[hd]);
            t(&mut m, &lp("mlp.gate_proj.weight"), &[inter, h]);
            t(&mut m, &lp("mlp.up_proj.weight"), &[inter, h]);
            t(&mut m, &lp("mlp.down_proj.weight"), &[h, inter]);
        }
        Weights::from_map(m, Device::Cpu)
    }

    pub(crate) fn synthetic_weights(cfg: &Qwen35Config) -> Weights {
        synthetic_weights_with_prefix(cfg, "model.language_model")
    }

    fn ids(toks: &[u32]) -> Tensor {
        Tensor::from_vec(toks.to_vec(), (1, toks.len()), &Device::Cpu).unwrap()
    }

    fn host(x: &Tensor) -> Vec<f32> {
        x.flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    #[test]
    fn config_parses_and_schedules_3_linear_1_full() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        assert_eq!(cfg.hidden_size, 32);
        assert_eq!(cfg.full_attention_interval, 4);
        assert_eq!(cfg.rotary_dim(), 4); // head_dim 8 * 0.5
        assert!(cfg.moe.is_none());
        // 3 linear : 1 full.
        assert!(cfg.is_linear(0) && cfg.is_linear(1) && cfg.is_linear(2));
        assert!(!cfg.is_linear(3));
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn headless_decoder_preserves_normalized_hidden_and_hybrid_cache() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        // Frozen text encoders may wrap the decoder under language_model.model or language_model.
        for prefix in ["language_model.model", "language_model"] {
            let weights = synthetic_weights_with_prefix(&cfg, prefix);
            let lm = Qwen35Model::from_weights(&weights, prefix, cfg.clone()).unwrap();
            let mut tensors = weights.into_map();
            tensors.remove("lm_head.weight");
            let weights = Weights::from_map(tensors, Device::Cpu);
            assert!(Qwen35Model::from_weights(&weights, prefix, cfg.clone()).is_err());
            let encoder =
                Qwen35Model::from_weights_headless(&weights, prefix, cfg.clone()).unwrap();
            assert!(encoder.lm_head.is_none());
            let mut lm_cache = lm.new_cache();
            let mut cache = encoder.new_cache();
            let (logits, expected) = lm
                .forward_with_hidden(&ids(&[1, 7, 3]), &mut lm_cache, 0)
                .unwrap();
            let hidden = encoder
                .forward_hidden(&ids(&[1, 7, 3]), &mut cache, 0)
                .unwrap();
            assert_eq!(hidden.dims(), &[1, 3, cfg.hidden_size as usize]);
            assert_eq!(logits.dims(), &[1, 3, cfg.vocab_size as usize]);
            assert_eq!(cache.offset(), 3);
            assert!(max_abs_diff(&hidden, &expected) < 1e-6);
            let next = encoder.forward_hidden(&ids(&[42]), &mut cache, 3).unwrap();
            let (_, expected_next) = lm
                .forward_with_hidden(&ids(&[42]), &mut lm_cache, 3)
                .unwrap();
            assert!(max_abs_diff(&next, &expected_next) < 1e-6);
            assert_eq!(cache.offset(), 4);
            cache.reset();
            let repeated = encoder
                .forward_hidden(&ids(&[1, 7, 3]), &mut cache, 0)
                .unwrap();
            assert!(max_abs_diff(&repeated, &hidden) < 1e-6);
            assert!(encoder
                .forward(&ids(&[1]), &mut encoder.new_cache(), 0)
                .is_err());
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::headless_decoder_preserves_normalized_hidden_and_hybrid_cache");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn attached_lm_head_matches_the_published_head() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let weights = synthetic_weights_with_prefix(&cfg, "language_model");
        let lm = Qwen35Model::from_weights(&weights, "language_model", cfg.clone()).unwrap();
        let mut tensors = weights.into_map();
        let head = tensors.remove("lm_head.weight").unwrap();
        let weights = Weights::from_map(tensors, Device::Cpu);
        let mut encoder =
            Qwen35Model::from_weights_headless(&weights, "language_model", cfg.clone()).unwrap();
        assert!(!encoder.has_lm_head());
        encoder.attach_lm_head(head.clone()).unwrap();
        assert!(encoder.has_lm_head());
        let expected = lm
            .forward(&ids(&[1, 7, 3]), &mut lm.new_cache(), 0)
            .unwrap();
        let mut cache = encoder.new_cache();
        let logits = encoder.forward(&ids(&[1, 7, 3]), &mut cache, 0).unwrap();
        assert!(max_abs_diff(&logits, &expected) < 1e-6);
        // The hidden-state path the text encoder reads is unchanged by the head.
        cache.reset();
        let (_, hidden) = lm
            .forward_with_hidden(&ids(&[1, 7, 3]), &mut lm.new_cache(), 0)
            .unwrap();
        let encoded = encoder
            .forward_hidden(&ids(&[1, 7, 3]), &mut cache, 0)
            .unwrap();
        assert!(max_abs_diff(&encoded, &hidden) < 1e-6);
        assert!(encoder.attach_lm_head(head).is_err(), "one head at a time");
        encoder.detach_lm_head();
        assert!(!encoder.has_lm_head());
        assert!(encoder
            .forward(&ids(&[1]), &mut encoder.new_cache(), 0)
            .is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::attached_lm_head_matches_the_published_head");
    }

    #[test]
    fn attach_lm_head_rejects_a_wrong_shape() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let mut tensors = synthetic_weights_with_prefix(&cfg, "language_model").into_map();
        let head = tensors.remove("lm_head.weight").unwrap();
        let weights = Weights::from_map(tensors, Device::Cpu);
        let mut encoder =
            Qwen35Model::from_weights_headless(&weights, "language_model", cfg.clone()).unwrap();
        let transposed = head.t().unwrap().contiguous().unwrap();
        assert!(encoder.attach_lm_head(transposed).is_err());
        assert!(!encoder.has_lm_head());
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn headless_checked_callback_cancels_between_layers_and_resets_cache() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let weights = synthetic_weights_with_prefix(&cfg, "language_model");
        let model =
            Qwen35Model::from_weights_headless(&weights, "language_model", cfg.clone()).unwrap();
        let mut cache = model.new_cache();
        let expected = model
            .forward_hidden(&ids(&[1, 7, 3]), &mut cache, 0)
            .unwrap();
        cache.reset();
        let mut calls = 0;
        let checked = model
            .forward_hidden_checked(&ids(&[1, 7, 3]), &mut cache, 0, &mut |_| {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 2 * cfg.num_layers + 4);
        assert!(max_abs_diff(&checked, &expected) < 1e-6);
        cache.reset();
        let mut calls = 0;
        let result = model.forward_hidden_checked(&ids(&[1, 7, 3]), &mut cache, 0, &mut |_| {
            calls += 1;
            if calls == 4 {
                Err(Error::Canceled)
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(calls, 4);
        assert_eq!(cache.offset(), 0);
        let recovered = model
            .forward_hidden(&ids(&[1, 7, 3]), &mut cache, 0)
            .unwrap();
        assert!(max_abs_diff(&recovered, &expected) < 1e-6);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::headless_checked_callback_cancels_between_layers_and_resets_cache");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn assembled_forward_produces_finite_logits() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let w = synthetic_weights(&cfg);
        let model = Qwen35Model::from_weights(&w, "model.language_model", cfg.clone()).unwrap();
        let mut cache = model.new_cache();
        let logits = model
            .forward(&ids(&[1, 7, 3, 42, 9]), &mut cache, 0)
            .unwrap();
        assert_eq!(logits.dims(), &[1, 5, cfg.vocab_size as usize]);
        for x in host(&logits) {
            assert!(x.is_finite(), "non-finite logit: {x}");
        }
        // The full-attention layer (layer 3) advanced the KV cache to 5 positions.
        assert_eq!(cache.offset(), 5);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::assembled_forward_produces_finite_logits");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn flat_text_and_wrapped_qwen35_match_target_and_mtp() {
        let mut wrapped_json = cfg_json();
        wrapped_json["text_config"]["mtp_num_hidden_layers"] = json!(1);
        wrapped_json["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
        let flat_json = wrapped_json["text_config"].clone();
        let wrapped_cfg = Qwen35Config::from_json(&wrapped_json).unwrap();
        let flat_cfg = Qwen35Config::from_json(&flat_json).unwrap();
        let wrapped_weights = synthetic_weights_with_prefix(&wrapped_cfg, "model.language_model");
        let flat_weights = synthetic_weights_with_prefix(&flat_cfg, "model");
        let wrapped =
            Qwen35Model::from_weights(&wrapped_weights, "model.language_model", wrapped_cfg)
                .unwrap();
        let flat = Qwen35Model::from_weights(&flat_weights, "model", flat_cfg).unwrap();

        let tokens = ids(&[1, 7, 3]);
        let wrapped_logits = wrapped
            .forward(&tokens, &mut wrapped.new_cache(), 0)
            .unwrap();
        let flat_logits = flat.forward(&tokens, &mut flat.new_cache(), 0).unwrap();
        assert_eq!(host(&wrapped_logits), host(&flat_logits));

        let wrapped_mtp = Qwen35Mtp::from_weights_with(&wrapped_weights, &wrapped, None).unwrap();
        let flat_mtp = Qwen35Mtp::from_weights_with(&flat_weights, &flat, None).unwrap();
        let previous = Tensor::zeros((1, 1, 32), DType::F32, &Device::Cpu).unwrap();
        let (wrapped_draft, _) = wrapped_mtp
            .step(2, &previous, 0, 0, &mut wrapped_mtp.new_cache())
            .unwrap();
        let (flat_draft, _) = flat_mtp
            .step(2, &previous, 0, 0, &mut flat_mtp.new_cache())
            .unwrap();
        assert_eq!(host(&wrapped_draft), host(&flat_draft));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::flat_text_and_wrapped_qwen35_match_target_and_mtp");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn decode_after_prefill_advances_cache() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        let mut cache = model.new_cache();
        model.forward(&ids(&[1, 2, 3]), &mut cache, 0).unwrap();
        assert_eq!(cache.offset(), 3);
        // One decode step at offset 3.
        let logits = model.forward(&ids(&[4]), &mut cache, 3).unwrap();
        assert_eq!(logits.dims(), &[1, 1, cfg.vocab_size as usize]);
        assert_eq!(cache.offset(), 4);
        assert!(host(&logits).iter().all(|x| x.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::decode_after_prefill_advances_cache");
    }

    /// A model-level invariant the hybrid cache must satisfy: prefilling a sequence in one pass must
    /// produce the same final-token logits as feeding the tokens one at a time carrying the cache
    /// (conv tail + recurrent SSM state for linear layers, growing KV for full-attention). On CPU
    /// (f32) this is bit-exact; the tolerance allows a hair of float reorder.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prefill_equals_stepwise_decode() {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        let toks = [1u32, 7, 3, 42, 9, 2];

        let mut c_pre = model.new_cache();
        let prefill = model.decode_logits(&ids(&toks), &mut c_pre, 0).unwrap();

        let mut c_step = model.new_cache();
        let mut last = None;
        for (i, &tok) in toks.iter().enumerate() {
            last = Some(
                model
                    .decode_logits(&ids(&[tok]), &mut c_step, i as i32)
                    .unwrap(),
            );
        }
        let step = last.unwrap();

        assert_eq!(c_pre.offset(), toks.len() as i32);
        assert_eq!(c_step.offset(), toks.len() as i32);
        let (a, b) = (host(&prefill), host(&step));
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 1e-4,
            "prefill vs stepwise last-token logits diverged: max abs diff {md}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::prefill_equals_stepwise_decode");
    }

    /// AC (sc-24443): chunkwise prefill leaves Qwen35 greedy decoding unchanged against the
    /// per-token reference recurrence — a short and a multi-chunk prompt, a speculative-verify-width
    /// forward and the decode steps after it, on a plain cache and on a checkpointing (ringed) one.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn greedy_tokens_match_the_per_token_reference_recurrence() {
        let (_cfg, model) = text_model();
        let argmax_rows = |logits: &Tensor| -> Vec<u32> {
            let v = *logits.dims().last().unwrap();
            host(logits)
                .chunks(v)
                .map(|r| {
                    r.iter()
                        .enumerate()
                        .fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m })
                        .0 as u32
                })
                .collect()
        };
        let run = |prompt: &[u32], ringed: bool| -> (Vec<u32>, Vec<f32>) {
            let mut cache = if ringed {
                model.new_cache_with_checkpoints(3)
            } else {
                model.new_cache()
            };
            let n = prompt.len() as i32;
            let mut logits = Vec::new();
            let pre = model.decode_logits(&ids(prompt), &mut cache, 0).unwrap();
            let mut next = argmax_rows(&pre)[0];
            logits.extend(host(&pre));
            let verify = model
                .forward(
                    &ids(&[next, (next + 1) % 50, (next + 2) % 50]),
                    &mut cache,
                    n,
                )
                .unwrap();
            let mut out = argmax_rows(&verify);
            logits.extend(host(&verify));
            next = out[2];
            for i in 0..6 {
                let step = model
                    .decode_logits(&ids(&[next]), &mut cache, n + 3 + i)
                    .unwrap();
                next = argmax_rows(&step)[0];
                out.push(next);
                logits.extend(host(&step));
            }
            (out, logits)
        };
        let long: Vec<u32> = (0..90).map(|i| (i * 7 + 3) % 50).collect();
        for prompt in [&[1u32, 7, 3, 42, 9, 2][..], &long[..]] {
            for ringed in [false, true] {
                let (tokens, logits) = run(prompt, ringed);
                let (ref_tokens, ref_logits) =
                    crate::primitives::gated_delta::with_per_token_reference(|| {
                        run(prompt, ringed)
                    });
                let md = logits
                    .iter()
                    .zip(&ref_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "prompt len {} ringed={ringed}: max logit diff vs per-token {md:.2e}",
                    prompt.len()
                );
                assert_eq!(tokens, ref_tokens, "prompt len {}", prompt.len());
                assert!(
                    md < 1e-4,
                    "prompt len {}: max logit diff {md}",
                    prompt.len()
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::greedy_tokens_match_the_per_token_reference_recurrence");
    }

    /// The whole Gated DeltaNet layer, validated against the numeric oracle from the exact
    /// `Qwen3_5GatedDeltaNet.forward` reference (4-way in-projection → short conv → contiguous q|k|v
    /// split → L2-norm + q-scale → GQA delta recurrence → gated RMS-norm(z) → out-proj). The same
    /// framework-independent fixture the mlx-llm port (sc-7629) used; CPU runs the whole layer in f32
    /// so the match is tight.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn deltanet_layer_matches_qwen3_5_reference() {
        let json: Value =
            serde_json::from_str(include_str!("testdata/qwen35_deltanet_oracle.json")).unwrap();
        let arr = |k: &str| -> Vec<f32> {
            json[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        // Dims mirror the generator (r = Hv/Hk = 2 GQA, single token).
        let (h, hk, hv, dk, dv) = (8usize, 2usize, 4usize, 4usize, 4usize);
        let key_dim = hk * dk;
        let value_dim = hv * dv;
        let conv_dim = key_dim * 2 + value_dim;
        let kk = 4usize;
        let (b, s) = (1usize, 1usize);

        let mk = |k: &str, dims: &[usize]| {
            Tensor::from_vec(arr(k), dims.to_vec(), &Device::Cpu).unwrap()
        };
        let proj = |k: &str, dims: &[usize]| Projection::load(mk(k, dims), None).unwrap();
        let layer = GatedDeltaNet {
            adapters: Default::default(),
            f32_gate: None,
            round_once: false,
            in_proj: DeltaInProj::Paired {
                qkvz: HorizGroup::from_separate([
                    proj("in_proj_qkv", &[conv_dim, h]),
                    proj("in_proj_z", &[value_dim, h]),
                ]),
                ab: HorizGroup::from_separate([
                    proj("in_proj_a", &[hv, h]),
                    proj("in_proj_b", &[hv, h]),
                ]),
            },
            conv_weight: mk("conv_weight", &[conv_dim, kk]),
            a_log: mk("A_log", &[hv]),
            dt_bias: mk("dt_bias", &[hv]),
            norm_weight: mk("norm_weight", &[dv]),
            out_proj: proj("out_proj", &[h, value_dim]),
            num_k_heads: hk,
            num_v_heads: hv,
            head_k_dim: dk,
            head_v_dim: dv,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel: kk,
            eps: 1e-6,
        };

        let x = mk("x", &[b, s, h]);
        let mut cache = DeltaNetCache::new();
        let out = layer.forward(&x, &mut cache).unwrap();
        assert_eq!(out.dims(), &[b, s, h]);

        let got = host(&out);
        let exp = arr("expected_output");
        let md = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 2e-4,
            "deltanet layer vs reference: max abs diff {md}\n got {got:?}\n exp {exp:?}"
        );

        // The cache advanced and holds both the recurrent and conv state for a follow-on decode step.
        assert_eq!(cache.offset(), s as i32);
        assert!(cache.conv_state().is_some() && cache.ssm_state().is_some());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::deltanet_layer_matches_qwen3_5_reference");
    }

    /// A MoE config (`qwen3_5_moe`, the 35B-A3B shape scaled down): 6 experts, top-2, with a shared
    /// expert. Same 4-layer 3:1 mixer schedule as [`cfg_json`].
    fn cfg_json_moe() -> Value {
        let mut v = cfg_json();
        let tc = v["text_config"].as_object_mut().unwrap();
        tc.insert("model_type".into(), json!("qwen3_5_moe_text"));
        tc.insert("num_experts".into(), json!(6));
        tc.insert("num_experts_per_tok".into(), json!(2));
        tc.insert("moe_intermediate_size".into(), json!(16));
        tc.insert("shared_expert_intermediate_size".into(), json!(16));
        v
    }

    /// The MoE FFN block, validated against the exact `Qwen3_5MoeSparseMoeBlock.forward` numeric
    /// oracle: softmax router → top-k → renormalize → per-expert SwiGLU (gathered/scattered) →
    /// sigmoid-gated shared expert. Built via the same un-fuse path as the loader. The same
    /// framework-independent fixture as the mlx-llm port (sc-7630); single token so CPU runs exact f32.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn moe_ffn_matches_qwen3_5_moe_reference() {
        let json: Value =
            serde_json::from_str(include_str!("testdata/qwen35_moe_oracle.json")).unwrap();
        let arr = |k: &str| -> Vec<f32> {
            json[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let (h, e, k, mi) = (8usize, 6usize, 2usize, 4usize);
        let mk = |key: &str, dims: &[usize]| {
            Tensor::from_vec(arr(key), dims.to_vec(), &Device::Cpu).unwrap()
        };
        let proj = |a: Tensor| Projection::load(a, None).unwrap();

        // Un-fuse experts.gate_up / down into per-expert SwiGLUs (mirrors the loader).
        let gate_up = mk("gate_up", &[e, 2 * mi, h]);
        let down = mk("down", &[e, h, mi]);
        let mut experts = Vec::new();
        for ei in 0..e {
            let gu = gate_up.narrow(0, ei, 1).unwrap().squeeze(0).unwrap();
            let gate_w = gu.narrow(0, 0, mi).unwrap().contiguous().unwrap();
            let up_w = gu.narrow(0, mi, mi).unwrap().contiguous().unwrap();
            let dn = down
                .narrow(0, ei, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .contiguous()
                .unwrap();
            experts.push(SwiGlu {
                gate: proj(gate_w),
                up: proj(up_w),
                down: proj(dn),
            });
        }
        let moe = SparseMoe::new(
            mk("router", &[e, h]),
            experts,
            SwiGlu {
                gate: proj(mk("sh_gate", &[mi, h])),
                up: proj(mk("sh_up", &[mi, h])),
                down: proj(mk("sh_down", &[h, mi])),
            },
            Some(mk("sh_gatew", &[1, h])),
            MoeRouting {
                experts_per_tok: k,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
        )
        .unwrap();

        let out = moe.forward(&mk("x", &[1, 1, h])).unwrap();
        assert_eq!(out.dims(), &[1, 1, h]);
        let got = host(&out);
        let exp = arr("expected_output");
        let md = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 2e-4,
            "moe ffn vs reference: max abs diff {md}\n got {got:?}\n exp {exp:?}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::moe_ffn_matches_qwen3_5_moe_reference");
    }

    /// [`cfg_json_moe`] with a configured MTP head — the 35B-A3B checkpoint's layout (sc-24438).
    pub(crate) fn cfg_json_moe_mtp() -> Value {
        let mut v = cfg_json_moe();
        let tc = v["text_config"].as_object_mut().unwrap();
        tc.insert("mtp_num_hidden_layers".into(), json!(1));
        tc.insert("mtp_use_dedicated_embeddings".into(), json!(false));
        v
    }

    /// The synthetic tensors of a sparse-MoE `cfg` with an MTP head whose predictor layer carries
    /// a sparse-MoE FFN (router, experts, shared expert) instead of the dense MLP — as the 35B-A3B
    /// checkpoint ships it (sc-24438) — with every MoE tensor (body and head) seeded **non-zero
    /// random**. `fused` stores the experts as the Qwen3.6 release does (`experts.gate_up_proj` /
    /// `experts.down_proj`); otherwise each under its own keys, as the bf16 Qwen3.5 release does
    /// (`experts.{e}.{gate,up,down}_proj.weight`) — the same values either way.
    pub(crate) fn seeded_moe_mtp_tensors(
        cfg: &Qwen35Config,
        fused: bool,
    ) -> HashMap<String, Tensor> {
        use crate::primitives::sampler::{SplitMix64, TokenRng};
        let moe = cfg.moe.as_ref().expect("a MoE config");
        assert_eq!(cfg.mtp_num_hidden_layers, 1);
        let h = cfg.hidden_size as usize;
        let (e, mi, si) = (
            moe.num_experts as usize,
            moe.moe_intermediate_size as usize,
            moe.shared_expert_intermediate_size as usize,
        );
        let weights = synthetic_weights(cfg);
        let mut m: HashMap<String, Tensor> = weights
            .keys()
            .map(|k| (k.to_string(), weights.get(k).unwrap().clone()))
            .collect();
        for dense in ["gate_proj", "up_proj", "down_proj"] {
            assert!(m
                .remove(&format!("mtp.layers.0.mlp.{dense}.weight"))
                .is_some());
        }
        let mut rng = SplitMix64::new(0x5EED_24438);
        let mut layers: Vec<String> = (0..cfg.num_layers)
            .map(|i| format!("model.language_model.layers.{i}."))
            .collect();
        layers.push("mtp.layers.0.".into());
        for lp in layers {
            let mut rand = |key: &str, dims: &[usize]| {
                let n: usize = dims.iter().product();
                let data: Vec<f32> = (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect();
                let t = Tensor::from_vec(data.clone(), dims.to_vec(), &Device::Cpu).unwrap();
                m.insert(format!("{lp}{key}"), t);
                data
            };
            let gate_up = rand("mlp.experts.gate_up_proj", &[e, 2 * mi, h]);
            let down = rand("mlp.experts.down_proj", &[e, h, mi]);
            rand("mlp.gate.weight", &[e, h]);
            rand("mlp.shared_expert.gate_proj.weight", &[si, h]);
            rand("mlp.shared_expert.up_proj.weight", &[si, h]);
            rand("mlp.shared_expert.down_proj.weight", &[h, si]);
            rand("mlp.shared_expert_gate.weight", &[1, h]);
            if !fused {
                m.remove(&format!("{lp}mlp.experts.gate_up_proj"));
                m.remove(&format!("{lp}mlp.experts.down_proj"));
                let rows = mi * h;
                let put = |m: &mut HashMap<String, Tensor>, key: String, d: &[f32], dims| {
                    m.insert(
                        key,
                        Tensor::from_vec(d.to_vec(), dims, &Device::Cpu).unwrap(),
                    );
                };
                for x in 0..e {
                    let key = |p: &str| format!("{lp}mlp.experts.{x}.{p}_proj.weight");
                    let gu = &gate_up[x * 2 * rows..(x + 1) * 2 * rows];
                    put(&mut m, key("gate"), &gu[..rows], (mi, h));
                    put(&mut m, key("up"), &gu[rows..], (mi, h));
                    put(
                        &mut m,
                        key("down"),
                        &down[x * rows..(x + 1) * rows],
                        (h, mi),
                    );
                }
            }
        }
        m
    }

    fn load_moe_mtp(
        cfg: &Qwen35Config,
        tensors: HashMap<String, Tensor>,
    ) -> (Qwen35Model, Qwen35Mtp) {
        let w = Weights::from_map(tensors, Device::Cpu);
        assert!(
            Qwen35Mtp::complete_in(&w, cfg),
            "the MoE MTP head is complete"
        );
        let model = Qwen35Model::from_weights(&w, "model.language_model", cfg.clone()).unwrap();
        let mtp = Qwen35Mtp::from_weights_with(&w, &model, None)
            .expect("a MoE checkpoint's MTP head loads");
        (model, mtp)
    }

    /// sc-24438 AC2 (a): a sparse-MoE checkpoint's MTP head loads — its predictor layer the body's
    /// sparse-MoE block — and the fused (Qwen3.6) and per-expert (Qwen3.5) expert layouts of the
    /// same seeded non-zero weights give identical target hidden states and identical MTP
    /// logits / hidden state.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_moe_mtp_head_runs_identically_in_both_expert_layouts() {
        let cfg = Qwen35Config::from_json(&cfg_json_moe_mtp()).unwrap();
        let run = |fused: bool| {
            let (model, mtp) = load_moe_mtp(&cfg, seeded_moe_mtp_tensors(&cfg, fused));
            let Ffn::Moe(_) = &mtp.layers[0].ffn else {
                panic!("the predictor layer is the sparse-MoE block");
            };
            let hidden = model
                .hidden(&ids(&[1, 7, 3, 42]), &mut model.new_cache(), 0)
                .unwrap();
            let (logits, mtp_hidden) = mtp
                .forward_sequence(&[7, 3, 42, 9], &hidden, 0, &mut mtp.new_cache())
                .unwrap();
            (host(&hidden), host(&mtp_hidden), host(&logits))
        };
        let (a, b) = (run(true), run(false));
        assert!(
            a.2.iter().any(|x| x.abs() > 1e-3),
            "non-degenerate MTP logits"
        );
        assert_eq!(a.0, b.0, "target hidden");
        assert_eq!(a.1, b.1, "MTP hidden");
        assert_eq!(a.2, b.2, "MTP logits");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::a_moe_mtp_head_runs_identically_in_both_expert_layouts");
    }

    /// sc-24438 AC2 (b): the MTP predictor layer's FFN, built by the loader under the
    /// `mtp.layers.0.` prefix from the `Qwen3_5MoeSparseMoeBlock.forward` oracle's weights (the
    /// fused layout and the per-expert split of it), reproduces the oracle's output — the check
    /// [`moe_ffn_matches_qwen3_5_moe_reference`] holds the block itself to.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_mtp_layer_ffn_matches_the_moe_reference() {
        let json: Value =
            serde_json::from_str(include_str!("testdata/qwen35_moe_oracle.json")).unwrap();
        let arr = |k: &str| -> Vec<f32> {
            json[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let (h, e, mi) = (8usize, 6usize, 4usize);
        let mut v = cfg_json_moe_mtp();
        let tc = v["text_config"].as_object_mut().unwrap();
        tc.insert("hidden_size".into(), json!(h));
        tc.insert("moe_intermediate_size".into(), json!(mi));
        tc.insert("shared_expert_intermediate_size".into(), json!(mi));
        let cfg = Qwen35Config::from_json(&v).unwrap();
        for fused in [true, false] {
            let mut m = seeded_moe_mtp_tensors(&cfg, fused);
            let lp = |s: &str| format!("mtp.layers.0.mlp.{s}");
            let mut put = |key: String, data: &[f32], dims: &[usize]| {
                let t = Tensor::from_vec(data.to_vec(), dims.to_vec(), &Device::Cpu).unwrap();
                m.insert(key, t);
            };
            let (gate_up, down) = (arr("gate_up"), arr("down"));
            if fused {
                put(lp("experts.gate_up_proj"), &gate_up, &[e, 2 * mi, h]);
                put(lp("experts.down_proj"), &down, &[e, h, mi]);
            } else {
                let rows = mi * h;
                for x in 0..e {
                    let gu = &gate_up[x * 2 * rows..(x + 1) * 2 * rows];
                    let key = |p: &str| lp(&format!("experts.{x}.{p}_proj.weight"));
                    put(key("gate"), &gu[..rows], &[mi, h]);
                    put(key("up"), &gu[rows..], &[mi, h]);
                    put(key("down"), &down[x * rows..(x + 1) * rows], &[h, mi]);
                }
            }
            put(lp("gate.weight"), &arr("router"), &[e, h]);
            put(
                lp("shared_expert.gate_proj.weight"),
                &arr("sh_gate"),
                &[mi, h],
            );
            put(lp("shared_expert.up_proj.weight"), &arr("sh_up"), &[mi, h]);
            put(
                lp("shared_expert.down_proj.weight"),
                &arr("sh_down"),
                &[h, mi],
            );
            put(lp("shared_expert_gate.weight"), &arr("sh_gatew"), &[1, h]);
            let (_, mtp) = load_moe_mtp(&cfg, m);
            let x = Tensor::from_vec(arr("x"), (1, 1, h), &Device::Cpu).unwrap();
            let got = host(&mtp.layers[0].ffn.forward(&x).unwrap());
            let exp = arr("expected_output");
            let md = got
                .iter()
                .zip(&exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                md < 2e-4,
                "fused {fused}: MTP-layer ffn vs reference: max abs diff {md}\n got {got:?}\n \
                 exp {exp:?}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::the_mtp_layer_ffn_matches_the_moe_reference");
    }

    /// sc-24140 review: the qwen3_5 loader quantizes every MoE expert from a view narrowed out of
    /// the stacked `gate_up_proj` / `down_proj`, and on a host device (f32 compute) those views
    /// reach the GGML quantizer as they are. Candle's quantizer reads a source's storage from its
    /// start, so each slice must be compacted first — else every expert would be quantized from
    /// the first expert's rows (a size-check panic in a debug build, silently wrong experts in a
    /// release one). Each expert's Q8_0 gate / up / down tracks its dense twin, and so do the
    /// model's logits.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q8_moe_experts_quantize_from_their_own_slices() {
        let mut json = cfg_json_moe();
        let text = json["text_config"].as_object_mut().unwrap();
        // Every projection 32 or 64 wide, so Q8_0 (32-element blocks) quantizes all of them.
        text.insert("moe_intermediate_size".into(), json!(32));
        text.insert("shared_expert_intermediate_size".into(), json!(32));
        text.insert("linear_value_head_dim".into(), json!(8));
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let weights = synthetic_weights(&cfg);
        let prefix = "model.language_model";
        let dense = Qwen35Model::from_weights_format(&weights, prefix, cfg.clone(), None).unwrap();
        let q8 = ProjectionFormat::from(QuantSpec::q8());
        let quant = Qwen35Model::from_weights_format(&weights, prefix, cfg, Some(&q8)).unwrap();

        let x = Tensor::from_vec(
            (0..2 * 32)
                .map(|i| ((i * 29 % 67) as f32 - 33.0) / 33.0)
                .collect::<Vec<f32>>(),
            (2, 32),
            &Device::Cpu,
        )
        .unwrap();
        let rel = |got: &Tensor, want: &Tensor| -> f32 {
            let norm = |t: &Tensor| {
                t.sqr()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
            };
            (norm(&(got - want).unwrap()) / norm(want)).sqrt()
        };
        let mut experts = 0;
        for (d, q) in dense.resident_layers().iter().zip(quant.resident_layers()) {
            let (Ffn::Moe(d), Ffn::Moe(q)) = (&d.ffn, &q.ffn) else {
                panic!("an MoE layer")
            };
            for e in 0..d.num_experts() {
                assert_eq!(
                    q.expert_kind(e, ExpertPart::Gate),
                    crate::primitives::ProjectionKind::Ggml
                );
                let hidden = d.expert_projection(e, ExpertPart::Gate, &x).unwrap();
                for (name, part, input) in [
                    ("gate", ExpertPart::Gate, &x),
                    ("up", ExpertPart::Up, &x),
                    ("down", ExpertPart::Down, &hidden),
                ] {
                    let err = rel(
                        &q.expert_projection(e, part, input).unwrap(),
                        &d.expert_projection(e, part, input).unwrap(),
                    );
                    assert!(err < 0.02, "expert {e} {name}: relative error {err}");
                }
                experts += 1;
            }
        }
        assert_eq!(experts, 4 * 6);

        let prompt = ids(&[1, 7, 3, 42, 9]);
        let logits =
            |m: &Qwen35Model| host(&m.decode_logits(&prompt, &mut m.new_cache(), 0).unwrap());
        let (want, got) = (logits(&dense), logits(&quant));
        let dot: f32 = want.iter().zip(&got).map(|(a, b)| a * b).sum();
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
        let cosine = dot / (norm(&want) * norm(&got));
        assert!(cosine > 0.999, "Q8 logits vs dense: cosine {cosine}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::q8_moe_experts_quantize_from_their_own_slices");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn moe_model_forward_and_prefill_equals_stepwise() {
        let cfg = Qwen35Config::from_json(&cfg_json_moe()).unwrap();
        assert!(cfg.moe.is_some());
        assert_eq!(cfg.moe.unwrap().num_experts, 6);
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();

        // Multi-token prefill exercises routing/scatter across tokens; logits are finite + shaped.
        let logits = model
            .forward(&ids(&[1, 7, 3, 42, 9]), &mut model.new_cache(), 0)
            .unwrap();
        assert_eq!(logits.dims(), &[1, 5, cfg.vocab_size as usize]);
        assert!(
            host(&logits).iter().all(|x| x.is_finite()),
            "non-finite MoE logit"
        );

        // Prefill == stepwise decode over the hybrid cache, with the MoE FFN in the loop.
        let pre = model
            .decode_logits(&ids(&[1, 7, 3, 42, 9]), &mut model.new_cache(), 0)
            .unwrap();
        let mut c = model.new_cache();
        let mut last = None;
        for (i, &tok) in [1u32, 7, 3, 42, 9].iter().enumerate() {
            last = Some(model.decode_logits(&ids(&[tok]), &mut c, i as i32).unwrap());
        }
        let (a, b) = (host(&pre), host(&last.unwrap()));
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md < 1e-4,
            "MoE prefill vs stepwise diverged: max abs diff {md}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::moe_model_forward_and_prefill_equals_stepwise");
    }

    pub(crate) fn text_model() -> (Qwen35Config, Qwen35Model) {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        (cfg, model)
    }

    #[test]
    fn sensenova_cache_checks_owner_count_and_every_visit_before_use() {
        let (_, model) = text_model();
        let mut cache = model.new_cache();
        model.validate_cache(&cache).unwrap();
        let (_, other) = text_model();
        assert!(other.validate_cache(&cache).is_err());
        let prefix = cache.prefix_snapshot_at(0).unwrap();
        assert!(other.new_cache().restore_prefix(&prefix).is_err());
        cache.layers.swap(2, 3);
        assert!(model.validate_cache(&cache).is_err());
        assert!(cache.restore_prefix(&prefix).is_err());
        cache.layers.pop();
        assert!(model.validate_cache(&cache).is_err());
        assert_eq!(cache.offset(), 0);
    }

    /// The synthetic decoder's weights moved to `device` (bf16 on a GPU, f32 on CPU: what the
    /// loader would produce there).
    fn synthetic_weights_on(cfg: &Qwen35Config, device: &Device) -> Weights {
        let cpu = synthetic_weights(cfg);
        Weights::from_map(
            cpu.keys()
                .map(|k| {
                    (
                        k.to_string(),
                        cpu.require(k).unwrap().to_device(device).unwrap(),
                    )
                })
                .collect(),
            device.clone(),
        )
    }

    /// [`text_model`] built on `device` (the CUDA-graph runner's tests; the CPU for the
    /// device-positions parity).
    pub(crate) fn text_model_on(device: &Device) -> (Qwen35Config, Qwen35Model) {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights_on(&cfg, device),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        (cfg, model)
    }

    /// [`text_model_on`] computing in `dtype` (sc-24441: the CUDA prefix-parity check runs f32
    /// and the production bf16).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn text_model_dtype_on(
        device: &Device,
        dtype: DType,
    ) -> (Qwen35Config, Qwen35Model) {
        let cfg = Qwen35Config::from_json(&cfg_json()).unwrap();
        let model = Qwen35Model::from_weights_dtype(
            &synthetic_weights_on(&cfg, device),
            "model.language_model",
            cfg.clone(),
            None,
            dtype,
        )
        .unwrap();
        (cfg, model)
    }

    /// The synthetic decoder with **every** layer a full-attention layer (interval 1: no
    /// Gated DeltaNet state), on `device` — the shape whose static cache holds nothing but
    /// stable-address KV buffers (story sc-24134).
    pub(crate) fn text_model_attention_only_on(device: &Device) -> (Qwen35Config, Qwen35Model) {
        let mut json = cfg_json();
        json["text_config"]["full_attention_interval"] = json!(1);
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights_on(&cfg, device),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        (cfg, model)
    }

    // ---- Prism/Bonsai companion MTP head fixtures (epic sc-24432, story sc-24444). ----

    /// A uniform `[-0.4, 0.4)` draw — mlx-llm's `Synth::randn` — from `rng`.
    fn uniform(rng: &mut crate::primitives::sampler::SplitMix64, n: usize) -> Vec<f32> {
        use crate::primitives::sampler::TokenRng;
        (0..n).map(|_| (rng.next_f32() - 0.5) * 0.8).collect()
    }

    /// The text geometry of the Prism fixture — mlx-llm's `prism_qwen35_config` (hidden 128, one
    /// Gated DeltaNet and one attention layer, heads 2/1 × 64, MLP 256, vocab 64).
    pub(crate) fn prism_text_config() -> Value {
        json!({
            "model_type": "qwen3_5_text", "hidden_size": 128, "num_hidden_layers": 2,
            "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 64, "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.5, "max_position_embeddings": 512,
            "tie_word_embeddings": false, "full_attention_interval": 2,
            "linear_num_value_heads": 2, "linear_num_key_heads": 1, "linear_key_head_dim": 64,
            "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 0, "mtp_use_dedicated_embeddings": false
        })
    }

    /// Write a frozen Prism MLX snapshot (schema-2 `config.json`, `hadamard.json`,
    /// `model.safetensors` — no tokenizer) of [`prism_text_config`] with random packed codes and
    /// signs from `seed`, the layout `PrismMlxCheckpoint::open` reads.
    pub(crate) fn write_prism_snapshot(dir: &std::path::Path, seed: u64) {
        use crate::primitives::sampler::{SplitMix64, TokenRng};
        const BLOCK: usize = 128;
        let mut rng = SplitMix64::new(seed);
        let mut signs_by_width = std::collections::BTreeMap::new();
        for width in [128usize, 256] {
            let signs: Vec<i8> = (0..width)
                .map(|_| if rng.next_u64() & 1 == 0 { -1 } else { 1 })
                .collect();
            signs_by_width.insert(width, signs);
        }
        // (module path, embedding, rows, input width, scale magnitude)
        let packed: [(&str, bool, usize, usize, f32); 15] = [
            ("lm_head", false, 64, 128, 0.25),
            ("model.embed_tokens", true, 64, 128, 0.5),
            (
                "model.layers.0.linear_attn.in_proj_qkv",
                false,
                256,
                128,
                0.05,
            ),
            (
                "model.layers.0.linear_attn.in_proj_z",
                false,
                128,
                128,
                0.05,
            ),
            ("model.layers.0.linear_attn.out_proj", false, 128, 128, 0.05),
            ("model.layers.0.mlp.gate_proj", false, 256, 128, 0.05),
            ("model.layers.0.mlp.up_proj", false, 256, 128, 0.05),
            ("model.layers.0.mlp.down_proj", false, 128, 256, 0.05),
            ("model.layers.1.self_attn.q_proj", false, 256, 128, 0.05),
            ("model.layers.1.self_attn.k_proj", false, 64, 128, 0.05),
            ("model.layers.1.self_attn.v_proj", false, 64, 128, 0.05),
            ("model.layers.1.self_attn.o_proj", false, 128, 128, 0.05),
            ("model.layers.1.mlp.gate_proj", false, 256, 128, 0.05),
            ("model.layers.1.mlp.up_proj", false, 256, 128, 0.05),
            ("model.layers.1.mlp.down_proj", false, 128, 256, 0.05),
        ];
        let cpu = Device::Cpu;
        let mut tensors = HashMap::new();
        let (mut forward, mut inverse) = (Vec::new(), Vec::new());
        for (path, embedding, rows, width, magnitude) in packed {
            let words: Vec<u32> = (0..rows * width / 16)
                .map(|_| rng.next_u64() as u32)
                .collect();
            let scales: Vec<half::f16> = (0..rows * width / BLOCK)
                .map(|_| half::f16::from_f32(magnitude * (0.5 + rng.next_f32())))
                .collect();
            let biases: Vec<half::f16> = scales.iter().map(|s| -*s).collect();
            let signs: Vec<f32> = signs_by_width[&width].iter().map(|&s| s as f32).collect();
            let base = format!("language_model.{path}");
            let t = |v, shape: &[usize]| Tensor::from_vec(v, shape, &cpu).unwrap();
            tensors.insert(format!("{base}.weight"), t(words, &[rows, width / 16]));
            tensors.insert(
                format!("{base}.scales"),
                Tensor::from_vec(scales, (rows, width / BLOCK), &cpu).unwrap(),
            );
            tensors.insert(
                format!("{base}.biases"),
                Tensor::from_vec(biases, (rows, width / BLOCK), &cpu).unwrap(),
            );
            tensors.insert(format!("{base}.signs"), Tensor::new(signs, &cpu).unwrap());
            match embedding {
                true => inverse.push(format!("{base}.weight")),
                false => forward.push(format!("{base}.weight")),
            }
        }
        let mut rng = SplitMix64::new(seed ^ 0x5eed);
        let p = "language_model.model";
        let mut dense = |key: String, shape: &[usize], shift: f32| {
            let n = shape.iter().product();
            let values: Vec<f32> = uniform(&mut rng, n)
                .into_iter()
                .map(|v| v + shift)
                .collect();
            tensors.insert(key, Tensor::from_vec(values, shape, &cpu).unwrap());
        };
        // Direct-multiplier norms near one; small GDN decay/gate parameters.
        for (key, width) in [
            (format!("{p}.norm.weight"), 128),
            (format!("{p}.layers.0.input_layernorm.weight"), 128),
            (format!("{p}.layers.0.post_attention_layernorm.weight"), 128),
            (format!("{p}.layers.1.input_layernorm.weight"), 128),
            (format!("{p}.layers.1.post_attention_layernorm.weight"), 128),
            (format!("{p}.layers.1.self_attn.q_norm.weight"), 64),
            (format!("{p}.layers.1.self_attn.k_norm.weight"), 64),
            (format!("{p}.layers.0.linear_attn.norm.weight"), 64),
        ] {
            dense(key, &[width], 1.0);
        }
        dense(
            format!("{p}.layers.0.linear_attn.in_proj_a.weight"),
            &[2, 128],
            0.0,
        );
        dense(
            format!("{p}.layers.0.linear_attn.in_proj_b.weight"),
            &[2, 128],
            0.0,
        );
        dense(
            format!("{p}.layers.0.linear_attn.conv1d.weight"),
            &[256, 1, 4],
            0.0,
        );
        dense(format!("{p}.layers.0.linear_attn.A_log"), &[2], 0.0);
        dense(format!("{p}.layers.0.linear_attn.dt_bias"), &[2], 0.0);
        candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();

        let modules: Vec<Value> = packed
            .iter()
            .map(|(path, embedding, ..)| {
                json!({"path": path, "block": BLOCK, "embedding": embedding, "dtype": "float16"})
            })
            .collect();
        let config = json!({
            "model_type": "prism_hadamard_qwen35",
            "text_config": prism_text_config(),
            "schema_version": 2, "base_model_type": "qwen3_5",
            "tensor_namespace": "mlx-vlm-qwen3_5", "requires_runtime": "runtime/artifact.py",
            "hadamard_config": "hadamard.json", "gdn_activation_layout": "grouped",
            "components": {"text": true, "vision": false, "mtp": false},
            "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
            "modules": modules,
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let widths: Vec<usize> = signs_by_width.keys().copied().collect();
        let values: Vec<f64> = signs_by_width
            .values()
            .flatten()
            .map(|&s| f64::from(s))
            .collect();
        let hadamard = json!({
            "prism.hadamard.version": 1,
            "prism.hadamard.block_size": BLOCK,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.weight_names": forward,
            "prism.hadamard.inverse_weight_names": inverse,
            "prism.hadamard.sign_widths": widths,
            "prism.hadamard.sign_values": values,
            "prism.hadamard.gdn_v_grouped": true,
        });
        std::fs::write(dir.join("hadamard.json"), hadamard.to_string()).unwrap();
    }

    /// Write a standalone companion MTP head (`model_type` `qwen3_5_mtp`, bare tensor names, MLX
    /// affine Q4 group 64 with BF16 scales — the published `EigenLabs/Qwen3.8-27B-MTP-4bit`
    /// layout; group 32 when an input width is not a multiple of 64) of `text_config`'s geometry
    /// into `dir`, with random codes from `seed`. Every norm vector is zero-centred (the runtime
    /// applies `1 + w`); `pre_fc_norm_embedding` is all `embedding_norm` when given.
    pub(crate) fn write_companion_head(
        dir: &std::path::Path,
        text_config: &Value,
        seed: u64,
        embedding_norm: Option<f32>,
    ) {
        use crate::primitives::sampler::{SplitMix64, TokenRng};
        let mut text = text_config.clone();
        text["mtp_num_hidden_layers"] = json!(1);
        let geometry = Qwen35Config::from_json(&text)
            .unwrap()
            .companion_mtp_geometry();
        let group = match geometry.matrices().iter().all(|(_, [_, c])| c % 64 == 0) {
            true => 64,
            false => 32,
        };
        let quantization = json!({"bits": 4, "group_size": group, "mode": "affine"});
        let config = json!({
            "model_type": "qwen3_5_mtp",
            "block_size": 3,
            "quantization": quantization,
            "quantization_config": quantization,
            "text_config": text,
            "tie_word_embeddings": false,
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut rng = SplitMix64::new(seed);
        let cpu = Device::Cpu;
        let mut tensors = HashMap::new();
        for (name, [rows, cols]) in geometry.matrices() {
            let words: Vec<u32> = (0..rows * cols / 8)
                .map(|_| rng.next_u64() as u32)
                .collect();
            // Codes 0..15 around zero: scale · code − 7.5 · scale.
            let scales: Vec<f32> = (0..rows * cols / group)
                .map(|_| 0.02 * (0.5 + rng.next_f32()))
                .collect();
            let biases: Vec<f32> = scales.iter().map(|s| -7.5 * s).collect();
            let bf16 = |v: Vec<f32>| {
                Tensor::from_vec(v, (rows, cols / group), &cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
            };
            tensors.insert(
                format!("{name}.weight"),
                Tensor::from_vec(words, (rows, cols / 8), &cpu).unwrap(),
            );
            tensors.insert(format!("{name}.scales"), bf16(scales));
            tensors.insert(format!("{name}.biases"), bf16(biases));
        }
        for (name, width) in geometry.norms() {
            let values = match (name, embedding_norm) {
                ("pre_fc_norm_embedding", Some(v)) => vec![v; width],
                _ => uniform(&mut rng, width)
                    .into_iter()
                    .map(|v| v * 0.25)
                    .collect(),
            };
            tensors.insert(
                format!("{name}.weight"),
                Tensor::from_vec(values, width, &cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap(),
            );
        }
        candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
    }

    /// The Prism fixture loaded as a target model on the CPU.
    fn prism_target(seed: u64) -> (tempfile::TempDir, Qwen35Model) {
        let dir = tempfile::tempdir().unwrap();
        write_prism_snapshot(dir.path(), seed);
        let config: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("config.json")).unwrap())
                .unwrap();
        let ck =
            crate::prism_checkpoint::PrismMlxCheckpoint::open(dir.path(), &Device::Cpu, &config)
                .unwrap();
        let model = Qwen35Model::from_prism_weights(
            &ck.weights,
            "language_model.model",
            Qwen35Config::from_json(&config).unwrap(),
            &ck.registry,
            DType::F32,
        )
        .unwrap();
        (dir, model)
    }

    /// Story sc-24444: a companion head's RMSNorm vectors follow the zero-centred Qwen3.8
    /// checkpoint convention (`1 + w`) whatever the target's own convention — a Prism target's
    /// norms are direct multipliers, the head's are not (the published Qwen3.8 heads'
    /// `pre_fc_norm_embedding` values are all negative, mean ≈ −0.46).
    #[test]
    fn a_companion_heads_norms_are_applied_as_one_plus_w() {
        let (_target_dir, target) = prism_target(11);
        let head = tempfile::tempdir().unwrap();
        write_companion_head(head.path(), &prism_text_config(), 3, Some(-0.5));
        let predictor = Qwen35Mtp::from_companion_dir(head.path(), &target).unwrap();
        let MtpFusion::Joined {
            pre_fc_norm_embedding,
            ..
        } = predictor.fusion
        else {
            panic!("a Qwen3.8 head joins the embedding and the hidden state");
        };
        let applied = pre_fc_norm_embedding
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(applied, vec![0.5f32; 128]);
    }

    /// Story sc-24444 E2/E8: the Candle companion head is refused by the same shared geometry
    /// check as mlx-llm's — each field the predictor computes with but no tensor shape reveals
    /// named on its own (`vocab_size` is the only guard against a head for another tokenizer) —
    /// and a stored tensor that disagrees, an unused tensor and a head for another model type are
    /// each named refusals.
    #[test]
    fn a_mismatched_companion_head_is_refused_by_name() {
        let (_target_dir, target) = prism_target(11);
        let text = prism_text_config();
        let refusal = |edit: &dyn Fn(&mut Value)| {
            let head = tempfile::tempdir().unwrap();
            let mut other = text.clone();
            edit(&mut other);
            write_companion_head(head.path(), &other, 3, None);
            match Qwen35Mtp::from_companion_dir(head.path(), &target) {
                Ok(_) => panic!("a mismatched head attached"),
                Err(e) => e.to_string(),
            }
        };
        for (field, value, named) in [
            (
                "intermediate_size",
                json!(128),
                "intermediate_size 128 != target 256",
            ),
            (
                "num_key_value_heads",
                json!(2),
                "num_key_value_heads 2 != target 1",
            ),
            ("vocab_size", json!(65), "vocab_size 65 != target 64"),
            (
                "partial_rotary_factor",
                json!(0.25),
                "rotary_dim 16 != target 32",
            ),
            (
                "rope_theta",
                json!(1000000.0),
                "rope_theta 1000000 != target 10000000",
            ),
            (
                "rms_norm_eps",
                json!(1e-5),
                "rms_norm_eps 0.00001 != target 0.000001",
            ),
        ] {
            let err = refusal(&|t| t[field] = value.clone());
            assert!(err.contains("geometry does not match"), "{field}: {err}");
            assert!(err.contains(named), "{field}: {err}");
        }

        // The config matches but a stored tensor does not: overwrite `q_proj` with half its rows.
        let head = tempfile::tempdir().unwrap();
        write_companion_head(head.path(), &text, 3, None);
        let path = head.path().join("model.safetensors");
        let mut tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        for part in ["weight", "scales", "biases"] {
            let key = format!("layers.0.self_attn.q_proj.{part}");
            let half = tensors[&key]
                .narrow(0, 0, 128)
                .unwrap()
                .contiguous()
                .unwrap();
            tensors.insert(key, half);
        }
        tensors.insert(
            "extra.weight".into(),
            Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tensors, &path).unwrap();
        let err = Qwen35Mtp::from_companion_dir(head.path(), &target)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("`layers.0.self_attn.q_proj` is [128, 128], the target needs [256, 128]"),
            "{err}"
        );
        // Shapes fixed, the stray tensor alone is named.
        write_companion_head(head.path(), &text, 3, None);
        let mut tensors = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
        tensors.insert(
            "extra.weight".into(),
            Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tensors, &path).unwrap();
        let err = Qwen35Mtp::from_companion_dir(head.path(), &target)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("tensors the predictor does not use: extra.weight"),
            "{err}"
        );

        let head = tempfile::tempdir().unwrap();
        write_companion_head(head.path(), &text, 3, None);
        let config_path = head.path().join("config.json");
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        config["model_type"] = json!("qwen3_5");
        std::fs::write(&config_path, config.to_string()).unwrap();
        let err = Qwen35Mtp::from_companion_dir(head.path(), &target)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("must be `qwen3_5_mtp`"), "{err}");
    }

    /// The synthetic decoder's config JSON (4 layers: 3 linear, 1 full attention).
    pub(crate) fn synthetic_cfg_json() -> Value {
        cfg_json()
    }

    /// Seeded weights for any synthetic `cfg` (decoder under `model.language_model`, plus the MTP
    /// head when `cfg.mtp_num_hidden_layers == 1`, the MoE bank when `cfg.moe` is set).
    pub(crate) fn synthetic_snapshot_weights(cfg: &Qwen35Config) -> Weights {
        synthetic_weights(cfg)
    }

    /// The parts a test needs to write the synthetic decoder as a snapshot directory: its config,
    /// its weights (no `mtp.*` tensors) and the config JSON (`text_config` with
    /// `mtp_num_hidden_layers = 0`) — the provider-level AC3 fixture (sc-24130).
    pub(crate) fn text_model_snapshot_parts() -> (Qwen35Config, Weights, Value) {
        let mut json = cfg_json();
        json["text_config"]["mtp_num_hidden_layers"] = json!(0);
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let weights = synthetic_weights(&cfg);
        assert!(!Qwen35Mtp::complete_in(&weights, &cfg));
        (cfg, weights, json)
    }

    /// The synthetic decoder with `layers` decoder layers (the schedule keeps interval 4) — a
    /// *different* model of the same vocabulary, the draft model of the engine's tests.
    pub(crate) fn text_model_with_layers(layers: usize) -> (Qwen35Config, Qwen35Model) {
        let mut json = cfg_json();
        json["text_config"]["num_hidden_layers"] = json!(layers);
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        (cfg, model)
    }

    /// The same synthetic decoder with a complete one-layer MTP head (the speculative engine's
    /// tiny-config fixture, sc-24130).
    pub(crate) fn text_model_with_mtp() -> (Qwen35Config, Qwen35Model, Qwen35Mtp) {
        let mut json = cfg_json();
        json["text_config"]["mtp_num_hidden_layers"] = json!(1);
        let cfg = Qwen35Config::from_json(&json).unwrap();
        let weights = synthetic_weights(&cfg);
        assert!(Qwen35Mtp::complete_in(&weights, &cfg));
        let model =
            Qwen35Model::from_weights(&weights, "model.language_model", cfg.clone()).unwrap();
        let mtp = Qwen35Mtp::from_weights_with(&weights, &model, None).unwrap();
        (cfg, model, mtp)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn step_seam_rope_delta_shifts_the_continuation_positions() {
        // A cache prefilled at positions 0..3 whose continuation must run at 3 + delta (the
        // M-RoPE `mrope_delta` after a multimodal prompt): the step seam's logits equal a direct
        // `decode_logits` at that shifted offset, and differ from the unshifted ones.
        let (_cfg, model) = text_model();
        let prompt = [3, 1, 4];
        let mut direct = model.new_cache();
        model
            .decode_logits(&ids(&[3, 1, 4]), &mut direct, 0)
            .unwrap();
        let shifted = model.decode_logits(&ids(&[9]), &mut direct, 3 + 5).unwrap();
        let mut plain = model.new_cache();
        model
            .decode_logits(&ids(&[3, 1, 4]), &mut plain, 0)
            .unwrap();
        let unshifted = model.decode_logits(&ids(&[9]), &mut plain, 3).unwrap();

        let mut cache = StepModel::new_cache(&model);
        model
            .forward_step(&mut cache, StepRequest::last(&prompt))
            .unwrap();
        cache.set_rope_delta(5);
        assert_eq!(cache.rope_delta(), 5);
        let via_step = model
            .forward_step(&mut cache, StepRequest::last(&[9]))
            .unwrap()
            .logits;
        assert_eq!(host(&via_step), host(&shifted));
        assert_ne!(host(&via_step), host(&unshifted));
        // The delta is configuration: a rollback keeps it, and a clone carries it.
        cache.rollback_to(3).unwrap();
        assert_eq!(cache.rope_delta(), 5);
        assert_eq!(cache.try_clone().unwrap().rope_delta(), 5);
        // Device-resident ids feed the same step as host ids.
        let mut a = StepModel::new_cache(&model);
        let mut b = StepModel::new_cache(&model);
        let via_host = model
            .forward_step(&mut a, StepRequest::all(&[3, 1, 4]))
            .unwrap()
            .logits;
        let device_ids = ids(&[3, 1, 4]);
        let via_device = model
            .forward_step(&mut b, StepRequest::all_ids(&device_ids))
            .unwrap()
            .logits;
        assert_eq!(host(&via_host), host(&via_device));
        assert_eq!(via_host.dims(), &[1, 3, 50]);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::step_seam_rope_delta_shifts_the_continuation_positions");
    }

    /// `mrope_positions` (the `get_rope_index` port) must reproduce the reference 3-D position rows +
    /// `mrope_delta` for an image+text sequence — exact integer index math (oracle gen_mrope.py).
    #[test]
    fn mrope_positions_matches_reference() {
        let j: Value =
            serde_json::from_str(include_str!("testdata/qwen35_mrope_oracle.json")).unwrap();
        let r = &j["rope_index"];
        let ints = |k: &str| -> Vec<i32> {
            r[k].as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        };
        let toks = ints("input_ids");
        let grid = {
            let g = &r["image_grid_thw"][0];
            vec![[
                g[0].as_i64().unwrap() as i32,
                g[1].as_i64().unwrap() as i32,
                g[2].as_i64().unwrap() as i32,
            ]]
        };
        let img_tok = r["image_token_id"].as_i64().unwrap() as i32;
        let merge = r["merge"].as_i64().unwrap() as i32;

        let (_cfg, model) = text_model();
        let (t, h, w, delta) = model.mrope_positions(&toks, &grid, img_tok, merge).unwrap();
        assert_eq!(t, ints("t"));
        assert_eq!(h, ints("h"));
        assert_eq!(w, ints("w"));
        assert_eq!(delta, r["delta"].as_i64().unwrap() as i32);
    }

    /// **The text-path invariant.** Feeding token embeds + equal (text) 3-D positions through
    /// `decode_logits_from_embeds` must be **bit-identical** to the token-id `decode_logits` — the
    /// interleaved M-RoPE collapses to 1D and the embeds path is the same compute. This is the gate
    /// that the multimodal hook doesn't perturb the (verified) text decoder.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn decode_from_embeds_text_only_equals_decode_logits() {
        let (_cfg, model) = text_model();
        let toks = [1u32, 7, 3, 42, 9, 2];
        let id_tensor = ids(&toks);

        let a = model
            .decode_logits(&id_tensor, &mut model.new_cache(), 0)
            .unwrap();
        let embeds = model.embed_input_ids(&id_tensor).unwrap();
        let pos: Vec<i32> = (0..toks.len() as i32).collect();
        let b = model
            .decode_logits_from_embeds(&embeds, [&pos, &pos, &pos], &mut model.new_cache())
            .unwrap();

        assert_eq!(a.dims(), b.dims());
        let (av, bv) = (host(&a), host(&b));
        let md = av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            md == 0.0,
            "embeds text path must equal token-id path bit-for-bit; max abs diff {md}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::decode_from_embeds_text_only_equals_decode_logits");
    }

    /// The splice hook overwrites exactly the image-token rows (in order) with the feature rows and
    /// leaves text rows untouched.
    #[test]
    fn splice_image_features_replaces_image_rows() {
        let (cfg, model) = text_model();
        let hidden = cfg.hidden_size as usize;
        let toks = [7i32, 49, 49, 8, 9]; // two image tokens (id 49) at positions 1,2
                                         // embeds[1,5,hidden]: row r filled with value r.
        let mut e = Vec::new();
        for r in 0..5 {
            e.extend(vec![r as f32; hidden]);
        }
        let embeds = Tensor::from_vec(e, (1, 5, hidden), &Device::Cpu)
            .unwrap()
            .to_dtype(model.compute_dtype())
            .unwrap();
        // feats[2,hidden]: row j filled with 100 + j.
        let mut f = Vec::new();
        for j in 0..2 {
            f.extend(vec![100.0f32 + j as f32; hidden]);
        }
        let feats = Tensor::from_vec(f, (2, hidden), &Device::Cpu).unwrap();

        let out = model
            .splice_image_features(&embeds, &toks, &feats, 49)
            .unwrap();
        assert_eq!(out.dims(), &[1, 5, hidden]);
        let v = host(&out);
        let row = |r: usize| v[r * hidden]; // first element of each row (whole row is constant)
        assert_eq!(
            [row(0), row(1), row(2), row(3), row(4)],
            [0.0, 100.0, 101.0, 3.0, 4.0]
        );
    }

    /// Smoke: the full image+text path (embed → splice features → M-RoPE positions →
    /// decode_logits_from_embeds) runs end to end and yields finite `[1, vocab]` logits.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn image_text_decode_from_embeds_runs() {
        let (cfg, model) = text_model();
        let img = 49i32; // within the synthetic vocab (50) so embed gather is in-bounds
        let toks = [1i32, 2, img, img, img, img, 3, 4]; // 2x2 image (4 tokens) between text
        let toks_u32: Vec<u32> = toks.iter().map(|&x| x as u32).collect();
        let grid = vec![[1i32, 4, 4]];
        let id_tensor = ids(&toks_u32);

        let embeds = model.embed_input_ids(&id_tensor).unwrap();
        let feats = Tensor::from_vec(
            (0..4 * cfg.hidden_size)
                .map(|i| (i % 7) as f32 * 0.1 - 0.3)
                .collect::<Vec<_>>(),
            (4, cfg.hidden_size as usize),
            &Device::Cpu,
        )
        .unwrap();
        let spliced = model
            .splice_image_features(&embeds, &toks, &feats, img)
            .unwrap();
        let (t, h, w, _delta) = model.mrope_positions(&toks, &grid, img, 2).unwrap();
        let logits = model
            .decode_logits_from_embeds(&spliced, [&t, &h, &w], &mut model.new_cache())
            .unwrap();
        assert_eq!(logits.dims(), &[1, cfg.vocab_size as usize]);
        assert!(host(&logits).iter().all(|x| x.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::image_text_decode_from_embeds_runs");
    }

    /// The load census reports every projection the synthetic decoder holds, by kind, and every
    /// other weight tensor, with f32 (CPU) resident bytes.
    #[test]
    fn dense_weight_census_covers_every_projection_and_tensor() {
        let (cfg, model) = text_model();
        let census = model.weight_census();
        // Horizontally fused:
        // 3 linear layers × (in_proj_qkvzab, out) + 1 attention layer × (qkv, o)
        // + 4 dense MLP layers × (gate_up, down) + lm_head.
        assert_eq!(census.projections.dense.count, 6 + 2 + 8 + 1);
        assert_eq!(census.projections.total().count, 17);
        let total = census.total();
        assert_eq!(total.unmeasured, 0);
        assert_eq!(total.resident_bytes, total.params * 4, "f32 on CPU");
        // The embedding is resident beside the (untied) head.
        assert!(!cfg.tie_word_embeddings);
        assert!(census.other.params >= (cfg.vocab_size * cfg.hidden_size) as u64);
    }

    /// sc-24135: the loader selecting NVFP4 stores every large projection (and the head) as NVFP4,
    /// keeps the per-head decay/delta projections dense exactly as Q4/Q8 do, and the decoder still
    /// produces finite logits that track the dense model's.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn nvfp4_format_loads_the_large_projections_as_nvfp4() {
        use crate::primitives::projection::{ProjectionFormat, ProjectionKind};
        let Ok(device) = crate::device::new_cuda_for_test() else {
            candle_quant_kernels::skip_without_sm120("no CUDA device");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/qwen35.rs:5248 (nvfp4_format_loads_the_large_projections_as_nvfp4): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        let Ok(format) = ProjectionFormat::nvfp4(&device) else {
            candle_quant_kernels::skip_without_sm120("CUDA device below the NVFP4 floor");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/llm/candle-llm/src/models/qwen35.rs:5252 (nvfp4_format_loads_the_large_projections_as_nvfp4): This source branch exits a selected test/helper or skips a source-declared matrix arm because the prerequisite environment/path/device/format/weight/case is unavailable or deselected. Other successful rows do not satisfy this omitted row. Preserve optional selectors, but report the precise omitted cell before the existing exit.");
            return;
        };
        // The fixture's vocabulary (50) is not a multiple of 16; NVFP4 needs N % 16 == 0.
        let mut v = cfg_json();
        v["text_config"]["vocab_size"] = json!(64);
        let cfg = Qwen35Config::from_json(&v).unwrap();
        let cpu = synthetic_weights(&cfg);
        let on_device = Weights::from_map(
            cpu.keys()
                .map(|k| {
                    (
                        k.to_string(),
                        cpu.require(k).unwrap().to_device(&device).unwrap(),
                    )
                })
                .collect(),
            device.clone(),
        );
        let dense =
            Qwen35Model::from_weights_format(&on_device, "model.language_model", cfg.clone(), None)
                .unwrap();
        let nvfp4 = Qwen35Model::from_weights_format(
            &on_device,
            "model.language_model",
            cfg.clone(),
            Some(&format),
        )
        .unwrap();
        assert!(nvfp4.is_quantized());
        assert_eq!(
            nvfp4.lm_head.as_ref().unwrap().kind(),
            ProjectionKind::Nvfp4
        );
        let census = nvfp4.weight_census().projections;
        assert_eq!(
            census.nvfp4.count, 17,
            "horizontally fused large projections (qkvz, out, qkv, o, gate_up, down, lm_head)"
        );
        assert_eq!(
            census.dense.count, 3,
            "fused in_proj_ab stays dense per linear layer, as under Q4/Q8"
        );
        assert_eq!(census.ggml.count, 0);
        assert!(
            census.nvfp4.resident_bytes < census.nvfp4.params * 2,
            "packed below bf16"
        );

        let prompt = Tensor::from_vec(vec![1u32, 7, 3, 42, 9], (1, 5), &device).unwrap();
        let logits = |m: &Qwen35Model| {
            let mut cache = m.new_cache();
            m.forward(&prompt, &mut cache, 0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (want, got) = (logits(&dense), logits(&nvfp4));
        assert!(got.iter().all(|x| x.is_finite()));
        let dot: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum();
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let cosine = dot / (norm(&got) * norm(&want)).max(1e-30);
        assert!(
            cosine > 0.9,
            "NVFP4 logits diverged from dense: cosine {cosine}"
        );
        // Cosine is scale-invariant; the relative RMS error also pins the logits' magnitude
        // (measured 0.290 on sm_120, cosine 0.961; a head mis-scaled by 2 reads 0.83).
        let err: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel_rms = err / norm(&want).max(1e-30);
        assert!(
            rel_rms <= 0.3,
            "NVFP4 logits diverged from dense: relative RMS {rel_rms}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::nvfp4_format_loads_the_large_projections_as_nvfp4");
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        host(a)
            .iter()
            .zip(&host(b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// **AC2 (tiny config).** Decode `m > n` tokens, roll back to `n`, re-decode token `n`: the
    /// logits must equal a fresh decode to `n + 1` — exactly, since the restored recurrent state is
    /// the same tensor and the narrowed KV holds the same values.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn rollback_to_then_redecode_matches_fresh_decode() {
        let (_cfg, model) = text_model();
        let toks = [1u32, 7, 3, 42, 9, 2, 11, 5];
        let n = 3usize;
        let m = toks.len();

        // Fresh: prefill toks[..n], then decode toks[n] -> logits for position n.
        let mut fresh = model.new_cache();
        model
            .decode_logits(&ids(&toks[..n]), &mut fresh, 0)
            .unwrap();
        let fresh_logits = model
            .decode_logits(&ids(&[toks[n]]), &mut fresh, n as i32)
            .unwrap();

        // Rolled back: prefill toks[..n], decode toks[n..m] one at a time (m > n), roll back to n.
        // Retention is opt-in beyond the default two: keep every position of this run.
        let mut cache = model.new_cache();
        cache.set_max_checkpoints(8).unwrap();
        model
            .decode_logits(&ids(&toks[..n]), &mut cache, 0)
            .unwrap();
        for (i, &t) in toks[n..m].iter().enumerate() {
            model
                .decode_logits(&ids(&[t]), &mut cache, (n + i) as i32)
                .unwrap();
        }
        assert_eq!(cache.offset(), m as i32);
        // Every position is a checkpoint — the prefill's interior ones included (sc-24131).
        assert_eq!(
            cache.checkpoint_offsets(),
            (1..m as i32).collect::<Vec<_>>()
        );
        cache.rollback_to(n as i32).unwrap();
        assert_eq!(cache.offset(), n as i32);
        assert_eq!(
            cache.checkpoint_offsets(),
            (1..n as i32).collect::<Vec<_>>()
        );
        let replayed = model
            .decode_logits(&ids(&[toks[n]]), &mut cache, n as i32)
            .unwrap();
        assert_eq!(
            max_abs_diff(&fresh_logits, &replayed),
            0.0,
            "rollback_to({n}) then re-decode must equal a fresh decode"
        );
        assert_eq!(cache.offset(), n as i32 + 1);

        // Continuing past the rollback point stays exact too (the conv tail was restored as well).
        let mut fresh2 = fresh;
        let a = model
            .decode_logits(&ids(&[toks[n + 1]]), &mut fresh2, n as i32 + 1)
            .unwrap();
        let b = model
            .decode_logits(&ids(&[toks[n + 1]]), &mut cache, n as i32 + 1)
            .unwrap();
        assert_eq!(max_abs_diff(&a, &b), 0.0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::rollback_to_then_redecode_matches_fresh_decode");
    }

    /// Rollback refuses positions the ring no longer holds (older than `max_checkpoints` behind
    /// the current one), and never approximates; `0` and the current position always work, and
    /// every position the ring holds — inside a multi-token prefill too — is exact.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn rollback_is_exact_or_refused() {
        let (_cfg, model) = text_model();
        let mut cache = StepModel::new_cache(&model);
        assert_eq!(cache.max_checkpoints(), STEP_MAX_CHECKPOINTS);
        model
            .decode_logits(&ids(&[1, 7, 3, 42]), &mut cache, 0)
            .unwrap();
        assert!(cache.rollback_to(4).is_ok(), "current position is a no-op");
        assert_eq!(cache.offset(), 4);
        // The ring holds the newest STEP_MAX_CHECKPOINTS positions behind the current one, even
        // inside one multi-token forward (sc-24131).
        assert_eq!(cache.checkpoint_offsets(), vec![2, 3]);
        // Older positions are refused with the typed variant (the S2 speculative engine matches
        // on it, not on text).
        match cache.rollback_to(1) {
            Err(Error::RollbackUnavailable { n: 1, have }) => assert_eq!(have, vec![2, 3]),
            other => panic!("expected RollbackUnavailable {{ n: 1, have: [2, 3] }}, got {other:?}"),
        }
        assert_eq!(
            cache.offset(),
            4,
            "a refused rollback leaves the cache untouched"
        );
        // Out of range is a plain error, not "no checkpoint".
        assert!(
            matches!(cache.rollback_to(5), Err(Error::Msg(_))),
            "past the end"
        );
        assert!(matches!(cache.rollback_to(-1), Err(Error::Msg(_))));
        // An interior position of the prefill is exact: re-decoding from it equals a fresh
        // decode of that prefix.
        cache.rollback_to(2).unwrap();
        assert_eq!(cache.offset(), 2);
        assert!(cache.checkpoint_offsets().is_empty());
        let replayed = model.decode_logits(&ids(&[3]), &mut cache, 2).unwrap();
        let mut fresh = model.new_cache();
        model.decode_logits(&ids(&[1, 7]), &mut fresh, 0).unwrap();
        let fresh_logits = model.decode_logits(&ids(&[3]), &mut fresh, 2).unwrap();
        assert_eq!(max_abs_diff(&fresh_logits, &replayed), 0.0);
        cache.rollback_to(0).unwrap();
        assert_eq!(cache.offset(), 0);
        assert!(cache.checkpoint_offsets().is_empty());
        // The rings stay allocated (they are priced from creation): one slot live, the rest
        // checkpoints, no KV.
        let one_state = model.recurrent_state_bytes(1);
        assert_eq!(
            cache.memory(),
            CacheMemory {
                live_bytes: one_state,
                checkpoint_bytes: one_state * STEP_MAX_CHECKPOINTS,
            }
        );

        // Retention: with room for one position only the newest one behind the current survives.
        cache.set_max_checkpoints(1).unwrap();
        model.decode_logits(&ids(&[1, 7]), &mut cache, 0).unwrap();
        model.decode_logits(&ids(&[3]), &mut cache, 2).unwrap();
        model.decode_logits(&ids(&[42]), &mut cache, 3).unwrap();
        assert_eq!(cache.checkpoint_offsets(), vec![3]);
        assert!(matches!(
            cache.rollback_to(2),
            Err(Error::RollbackUnavailable { n: 2, .. })
        ));
        cache.rollback_to(3).unwrap();
        assert_eq!(cache.offset(), 3);

        // Through the `KvCache` trait object the same rollback is reachable as `truncate`.
        let dyn_cache: &mut dyn KvCache = &mut cache;
        crate::decode::Decode::step(&model, &ids(&[9]), dyn_cache, 3).unwrap();
        assert!(dyn_cache.truncate(3).is_ok());
        assert_eq!(dyn_cache.offset(), 3);

        // The reference / MTP cache (`new_cache`, what `Decode::make_cache` boxes) keeps no ring,
        // so it holds one recurrent state — and refuses any interior rollback.
        let mut reference = model.new_cache();
        assert_eq!(reference.max_checkpoints(), REFERENCE_MAX_CHECKPOINTS);
        model
            .decode_logits(&ids(&[1, 7, 3]), &mut reference, 0)
            .unwrap();
        model.decode_logits(&ids(&[42]), &mut reference, 3).unwrap();
        model.decode_logits(&ids(&[9]), &mut reference, 4).unwrap();
        assert!(reference.checkpoint_offsets().is_empty());
        assert_eq!(reference.memory().checkpoint_bytes, 0);
        assert!(reference.recurrent_ring_addresses().unwrap().is_empty());
        match reference.rollback_to(4) {
            Err(Error::RollbackUnavailable { n: 4, have }) => assert!(have.is_empty()),
            other => panic!("expected RollbackUnavailable {{ n: 4, have: [] }}, got {other:?}"),
        }

        // Which steps can be taken back is known before them.
        for (kept, step) in (0..4).flat_map(|kept| (1..=4).map(move |step| (kept, step))) {
            let mut cache = model.new_cache_with_checkpoints(kept);
            model
                .decode_logits(&ids(&[1, 7, 3, 42]), &mut cache, 0)
                .unwrap();
            let said = cache.can_take_back(step);
            model
                .decode_logits(&ids(&[9, 5, 2, 8][..step]), &mut cache, 4)
                .unwrap();
            assert_eq!(cache.rollback_to(4).is_ok(), said, "{step} of {kept}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::rollback_is_exact_or_refused"
        );
    }

    /// sc-24446 (defect A) on the model: a prompt prefill takes no per-token Gated DeltaNet step
    /// and writes one ring slot per linear layer whatever the request's draft depth, so its
    /// logits are bit-identical for every depth; a verify step after it still rolls back to its
    /// start (the prefill's state, bit for bit) and to each of its positions.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_prompt_prefill_rings_only_its_final_state_at_every_draft_depth() {
        use crate::primitives::gated_delta::counters;
        let (_cfg, model) = text_model();
        let linear = model
            .new_cache()
            .layers
            .iter()
            .filter(|l| matches!(l, Qwen35LayerCache::Delta(_)))
            .count();
        let prompt: Vec<i32> = (0..100).map(|i| (i * 7 % 49) + 1).collect();
        let p = prompt.len() as i32;
        let states = |cache: &Qwen35Cache| -> Vec<(Vec<f32>, Vec<f32>)> {
            cache
                .layers
                .iter()
                .filter_map(|l| match l {
                    Qwen35LayerCache::Delta(c) => {
                        Some((host(c.conv_state().unwrap()), host(c.ssm_state().unwrap())))
                    }
                    _ => None,
                })
                .collect()
        };
        let mut logits = Vec::new();
        for k in [0usize, 2, 6] {
            let mut cache = model.new_cache_for(prompt.len() + 8, k).unwrap();
            let (out, steps, writes) = counters::counting(|| {
                model
                    .forward_step(&mut cache, StepRequest::last(&prompt).as_prefill())
                    .unwrap()
            });
            assert_eq!(
                (steps, writes),
                (0, linear),
                "K={k}: one write per linear layer"
            );
            assert!(cache.checkpoint_offsets().is_empty(), "K={k}");
            logits.push(host(&out.logits));
            let at_prompt = states(&cache);
            let verify: Vec<i32> = (0..=k as i32).map(|i| i + 3).collect();
            model
                .forward_step(&mut cache, StepRequest::all(&verify))
                .unwrap();
            assert_eq!(
                cache.checkpoint_offsets(),
                (p..p + k as i32 + 1).collect::<Vec<_>>(),
                "K={k}: the step start and every verify position are restorable"
            );
            for j in (0..=k as i32 + 1).rev() {
                cache.rollback_to(p + j).unwrap();
            }
            assert_eq!(states(&cache), at_prompt, "K={k}: back at the step start");
        }
        assert!(
            logits.windows(2).all(|w| w[0] == w[1]),
            "bit-identical logits"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::a_prompt_prefill_rings_only_its_final_state_at_every_draft_depth");
    }

    /// **AC1 (tiny config).** After one verify forward of `K + 1` tokens, rolling back to any
    /// `j in 0..=K + 1` positions into it leaves every linear layer's conv and SSM state equal to
    /// a fresh decode of that many tokens (max abs error `<= 1e-6`; exact on CPU), for every
    /// `K in 1..=5` — and the rings' addresses never change across the verify step and the
    /// rollbacks (the CUDA-graph identity).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn verify_step_rollback_to_every_position_matches_a_fresh_decode() {
        let (_cfg, model) = text_model();
        let prompt = [1u32, 7, 3, 42];
        let toks = [9u32, 2, 11, 5, 8, 6, 4];
        let p = prompt.len();
        let states = |cache: &Qwen35Cache| -> Vec<(Vec<f32>, Vec<f32>)> {
            cache
                .layers
                .iter()
                .filter_map(|l| match l {
                    Qwen35LayerCache::Delta(c) => Some((
                        c.conv_state().map(host).unwrap_or_default(),
                        c.ssm_state().map(host).unwrap_or_default(),
                    )),
                    _ => None,
                })
                .collect()
        };
        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        for k in 1..=5usize {
            // The engine's cache for `K` drafts (what `new_cache_for(_, K)` builds).
            let mut cache = model.new_cache_for(32, k).unwrap();
            assert_eq!(cache.max_checkpoints(), k + 1);
            let addresses = cache.recurrent_ring_addresses().unwrap();
            assert!(!addresses.is_empty());
            model
                .forward_step(&mut cache, StepRequest::last(&prompt.map(|t| t as i32)))
                .unwrap();
            let verify: Vec<i32> = toks[..k + 1].iter().map(|&t| t as i32).collect();
            model
                .forward_step(
                    &mut cache,
                    StepRequest {
                        tokens: crate::decode::StepTokens::Host(&verify),
                        scope: LogitsScope::All,
                        want_hidden: false,
                        prefill: false,
                        snapshot_at: None,
                        snapshot_points: Vec::new(),
                    },
                )
                .unwrap();
            assert_eq!(cache.offset(), (p + k + 1) as i32);
            assert_eq!(cache.recurrent_ring_addresses().unwrap(), addresses);
            assert_eq!(
                cache.checkpoint_offsets(),
                (p as i32..(p + k + 1) as i32).collect::<Vec<_>>(),
                "K={k}: the step start and every verify position are restorable"
            );
            for j in (0..=k + 1).rev() {
                cache.rollback_to((p + j) as i32).unwrap();
                assert_eq!(cache.recurrent_ring_addresses().unwrap(), addresses);
                let mut fresh = model.new_cache();
                model.decode_logits(&ids(&prompt), &mut fresh, 0).unwrap();
                for (i, &t) in toks[..j].iter().enumerate() {
                    model
                        .decode_logits(&ids(&[t]), &mut fresh, (p + i) as i32)
                        .unwrap();
                }
                let (got, want) = (states(&cache), states(&fresh));
                assert_eq!(got.len(), want.len());
                for (layer, ((gc, gs), (wc, ws))) in got.iter().zip(&want).enumerate() {
                    let (ce, se) = (max_err(gc, wc), max_err(gs, ws));
                    assert!(
                        ce <= 1e-6 && se <= 1e-6,
                        "K={k} j={j} layer {layer}: conv {ce:e} ssm {se:e}"
                    );
                }
                // And the next token decodes the same from a fresh step cache of the same kind
                // (static KV) that never rolled back — on a deep copy, so the extra forward does
                // not slide the ring's window past the step start.
                let next = toks[j] as i32;
                let mut trial = cache.try_clone().unwrap();
                assert_ne!(trial.recurrent_ring_addresses().unwrap(), addresses);
                let a = model
                    .forward_step(&mut trial, StepRequest::last(&[next]))
                    .unwrap()
                    .logits;
                let mut fresh_step = model.new_cache_for(32, 0).unwrap();
                let mut fed: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
                fed.extend(toks[..j].iter().map(|&t| t as i32));
                model
                    .forward_step(&mut fresh_step, StepRequest::last(&fed))
                    .unwrap();
                let b = model
                    .forward_step(&mut fresh_step, StepRequest::last(&[next]))
                    .unwrap()
                    .logits;
                // Not bit-identical: the two caches reached position `p + j` through different
                // row counts (a `K + 1`-row verify forward vs one `p + j`-row prefill), and a
                // GEMM's reduction order follows its row count (the S2 finding) — last-bit
                // differences in the projections, well inside 1e-5 on this fixture. The
                // recurrent state itself, compared above, is what the rollback restores.
                let logits_err = max_abs_diff(&a, &b);
                assert!(logits_err <= 1e-5, "K={k} j={j}: logits {logits_err:e}");
                assert_eq!(
                    cache.offset(),
                    (p + j) as i32,
                    "the copy's forward left the cache alone"
                );
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::verify_step_rollback_to_every_position_matches_a_fresh_decode");
    }

    /// The memory accounting: a step cache's rings are priced in full from creation (one slot
    /// live, the rest checkpoints) and never grow; the KV follows the live positions and a
    /// rollback drops the rolled-back positions' KV bytes.
    /// `set_max_checkpoints` builds every linear layer's new ring before swapping any in: a
    /// replacement that fails part-way — here the second linear layer's, whose slots cannot hold
    /// the state it must carry over — leaves every ring (depth, buffers, restorable positions),
    /// the recurrent bytes and `max_checkpoints` exactly as they were.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_ring_replacement_failing_part_way_leaves_the_cache_untouched() {
        let (_cfg, model) = text_model();
        let mut cache = StepModel::new_cache(&model);
        model
            .decode_logits(&ids(&[1, 7, 3, 42]), &mut cache, 0)
            .unwrap();
        let rings = |c: &Qwen35Cache| -> Vec<(usize, Option<(usize, usize)>)> {
            c.layers
                .iter()
                .filter_map(|l| match l {
                    Qwen35LayerCache::Delta(d) => Some((d.depth(), d.ring_addresses().unwrap())),
                    Qwen35LayerCache::Attn(_) | Qwen35LayerCache::StaticAttn(_) => None,
                })
                .collect()
        };
        let snapshot = |c: &Qwen35Cache| {
            (
                rings(c),
                c.recurrent_bytes(),
                c.max_checkpoints(),
                c.checkpoint_offsets(),
            )
        };
        let before = snapshot(&cache);

        let good = cache.recurrent_shape.ring_spec(6);
        let mut bad = good.clone();
        bad.ssm_dims.2 += 1;
        let failed = cache.replace_rings(6, &mut |linear| {
            Some(if linear == 1 {
                bad.clone()
            } else {
                good.clone()
            })
        });
        assert!(
            failed.is_err(),
            "the second linear layer's replacement fails"
        );
        assert_eq!(snapshot(&cache), before, "nothing was swapped in");

        // The same deepening with every replacement valid goes through, for every layer.
        cache.set_max_checkpoints(6).unwrap();
        let depths: Vec<usize> = rings(&cache).iter().map(|&(depth, _)| depth).collect();
        assert_eq!(
            (depths, cache.max_checkpoints()),
            (vec![6; before.0.len()], 6)
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::a_ring_replacement_failing_part_way_leaves_the_cache_untouched");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn memory_accounting_tracks_live_state_and_checkpoints() {
        let (cfg, model) = text_model();
        let mut cache = StepModel::new_cache(&model);
        let one_state = model.recurrent_state_bytes(1);
        let ring = model.recurrent_state_bytes(1 + STEP_MAX_CHECKPOINTS);
        assert_eq!(
            cache.memory(),
            CacheMemory {
                live_bytes: one_state,
                checkpoint_bytes: ring - one_state,
            },
            "the rings are priced from creation"
        );
        model
            .decode_logits(&ids(&[1, 7, 3]), &mut cache, 0)
            .unwrap();
        let after_prefill = cache.memory();
        // One full-attention layer: K and V of [1, nkv, 3, hd] f32 each.
        let kv_bytes = 2 * (cfg.num_kv_heads as usize) * 3 * (cfg.head_dim as usize) * 4;
        assert_eq!(
            after_prefill.live_bytes,
            kv_bytes + one_state,
            "KV plus the live DeltaNet slot"
        );
        assert_eq!(after_prefill.checkpoint_bytes, ring - one_state);
        model.decode_logits(&ids(&[42]), &mut cache, 3).unwrap();
        let after_step = cache.memory();
        assert_eq!(
            after_step.live_bytes - after_prefill.live_bytes,
            kv_bytes / 3,
            "one more KV position; recurrent states are fixed-size"
        );
        assert_eq!(after_step.checkpoint_bytes, after_prefill.checkpoint_bytes);
        assert_eq!(cache.recurrent_bytes(), ring);
        assert_eq!(
            cache.recurrent_bytes(),
            after_step.total_bytes() - kv_bytes * 4 / 3
        );
        cache.rollback_to(3).unwrap();
        assert_eq!(cache.memory().live_bytes, after_prefill.live_bytes);
        assert_eq!(
            cache.memory().total_bytes(),
            after_step.total_bytes() - kv_bytes / 3
        );
        assert_eq!(
            cache.recurrent_bytes(),
            ring,
            "a rollback frees nothing: slots are reused"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::memory_accounting_tracks_live_state_and_checkpoints");
    }

    /// A schedule with no full-attention layer still reports its position (from the linear layers).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn offset_falls_back_to_linear_layers() {
        let mut v = cfg_json();
        v["text_config"]["full_attention_interval"] = json!(100);
        let cfg = Qwen35Config::from_json(&v).unwrap();
        assert!((0..cfg.num_layers).all(|i| cfg.is_linear(i)));
        let model = Qwen35Model::from_weights(
            &synthetic_weights(&cfg),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        let mut cache = StepModel::new_cache(&model);
        model
            .decode_logits(&ids(&[1, 7, 3]), &mut cache, 0)
            .unwrap();
        assert_eq!(cache.offset(), 3);
        model.decode_logits(&ids(&[9]), &mut cache, 3).unwrap();
        assert_eq!(cache.offset(), 4);
        cache.rollback_to(3).unwrap();
        assert_eq!(cache.offset(), 3);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::offset_falls_back_to_linear_layers");
    }

    /// **AC1 (tiny config).** Greedy generation through the `StepModel` seam is token-identical to
    /// the reference `Decode` loop, and the record says which path ran.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn step_model_greedy_matches_reference_decode_loop() {
        use crate::decode::{generate_step, generate_with, CancelFlag, GenerationConfig};
        let (_cfg, model) = text_model();
        let prompt = [1i32, 7, 3, 42, 9];
        let cfg = GenerationConfig {
            max_new_tokens: 24,
            seed: Some(3),
            ..Default::default()
        };
        let reference =
            generate_with(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        let mut events = 0usize;
        let (step, record) = generate_step(
            &model,
            &prompt,
            &cfg,
            &CancelFlag::new(),
            &mut |e| {
                if matches!(e, crate::decode::StreamEvent::Token { .. }) {
                    events += 1;
                }
            },
            None,
        )
        .unwrap();
        assert_eq!(step.tokens.len(), 24);
        assert_eq!(step.tokens, reference.tokens);
        assert_eq!(step.finish_reason, reference.finish_reason);
        assert_eq!(events, 24);
        assert_eq!(record.path, crate::decode::DecodePath::StepModel);
        assert_eq!(record.target_forwards, 24, "prefill + 23 steps");
        assert_eq!(record.generated_tokens, 24);
        assert_eq!(
            record.host_syncs, 24,
            "one device argmax per token on the plain-greedy path"
        );

        // Sampling (positive temperature) is seed-deterministic and identical across the seams too.
        let mut sampled = cfg.clone();
        sampled.sampling.temperature = 0.9;
        sampled.sampling.top_k = 5;
        let reference = generate_with(
            &model,
            &prompt,
            &sampled,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let (step, _) = generate_step(
            &model,
            &prompt,
            &sampled,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(step.tokens, reference.tokens);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::step_model_greedy_matches_reference_decode_loop");
    }

    /// The `StepModel` step shapes: last vs all logits, optional hidden states, and the cache
    /// advancing by the token count.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn step_model_shapes_and_cache_advance() {
        let (cfg, model) = text_model();
        let vocab = cfg.vocab_size as usize;
        let hidden = cfg.hidden_size as usize;
        let mut cache = StepModel::new_cache(&model);
        let out = model
            .forward_step(&mut cache, StepRequest::all(&[1, 7, 3]))
            .unwrap();
        assert_eq!(out.logits.dims(), &[1, 3, vocab]);
        assert!(out.hidden.is_none());
        assert_eq!(cache.len(), 3);
        let out = model
            .forward_step(&mut cache, StepRequest::last(&[42, 9]).with_hidden(true))
            .unwrap();
        assert_eq!(out.logits.dims(), &[1, vocab]);
        assert_eq!(out.hidden.unwrap().dims(), &[1, 2, hidden]);
        assert_eq!(cache.len(), 5);
        let out = model
            .forward_step(&mut cache, StepRequest::all(&[2]).with_hidden(true))
            .unwrap();
        assert_eq!(out.logits.dims(), &[1, 1, vocab]);
        assert_eq!(out.hidden.unwrap().dims(), &[1, 1, hidden]);
        assert!(model
            .forward_step(&mut cache, StepRequest::last(&[]))
            .is_err());
        assert_eq!(StepModel::vocab_size(&model), vocab);
        // The last-logits step equals the reference `decode_logits` at the same position.
        let mut reference = model.new_cache();
        model
            .decode_logits(&ids(&[1, 7, 3, 42, 9, 2]), &mut reference, 0)
            .unwrap();
        let a = model.decode_logits(&ids(&[11]), &mut reference, 6).unwrap();
        let b = model
            .forward_step(&mut cache, StepRequest::last(&[11]))
            .unwrap()
            .logits;
        assert!(max_abs_diff(&a, &b) < 1e-4);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::step_model_shapes_and_cache_advance");
    }

    // ---- Static KV cache (story sc-24132) ------------------------------------------------------

    fn attention_layer_count(cfg: &Qwen35Config) -> usize {
        (0..cfg.num_layers).filter(|&i| !cfg.is_linear(i)).count()
    }

    /// **AC1 (tiny config).** Greedy generation on the static KV cache is token-identical to the
    /// `AttnKv` reference path — both through the reference `Decode` loop and through the same
    /// `StepModel` driver with the growing cache selected — and the record names the cache that
    /// ran. Step logits agree to f32 reduction order on every step.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn static_kv_greedy_matches_attn_kv_reference_path() {
        use crate::decode::{generate_step, generate_with, CancelFlag, GenerationConfig};
        let (_cfg, mut model) = text_model();
        let prompt = [1i32, 7, 3, 42, 9];
        let cfg = GenerationConfig {
            max_new_tokens: 24,
            seed: Some(3),
            ..Default::default()
        };
        let reference =
            generate_with(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(model.step_kv_cache(), KvCacheKind::Static);
        let (fixed, record) =
            generate_step(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(record.kv_cache, KvCacheKind::Static);
        assert_eq!(record.path, crate::decode::DecodePath::StepModel);
        assert_eq!(fixed.tokens.len(), 24);
        assert_eq!(fixed.tokens, reference.tokens);

        // The growing cache stays selectable through the same driver (the parity oracle).
        model.set_step_kv_cache(KvCacheKind::Growing);
        let (growing, record) =
            generate_step(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(record.kv_cache, KvCacheKind::Growing);
        assert_eq!(growing.tokens, reference.tokens);
        model.set_step_kv_cache(KvCacheKind::Static);

        // Logits parity per step: prefill (all positions) then single-token steps.
        let mut fixed = model.new_static_cache(32, STEP_MAX_CHECKPOINTS).unwrap();
        let mut growing = StepModel::new_cache(&model);
        assert_eq!(fixed.kv_kind(), KvCacheKind::Static);
        assert_eq!(growing.kv_kind(), KvCacheKind::Growing);
        let a = model
            .forward_step(&mut fixed, StepRequest::all(&prompt))
            .unwrap()
            .logits;
        let b = model
            .forward_step(&mut growing, StepRequest::all(&prompt))
            .unwrap()
            .logits;
        assert_eq!(a.dims(), &[1, 5, 50]);
        assert!(max_abs_diff(&a, &b) < 1e-5);
        for t in [2i32, 11, 40, 5, 5, 17] {
            let a = model
                .forward_step(&mut fixed, StepRequest::last(&[t]))
                .unwrap()
                .logits;
            let b = model
                .forward_step(&mut growing, StepRequest::last(&[t]))
                .unwrap()
                .logits;
            assert!(max_abs_diff(&a, &b) < 1e-5);
        }
        assert_eq!(fixed.len(), growing.len());
        // A multi-token (verify-shaped) step after a prefix agrees too.
        let a = model
            .forward_step(&mut fixed, StepRequest::all(&[8, 9, 10]))
            .unwrap()
            .logits;
        let b = model
            .forward_step(&mut growing, StepRequest::all(&[8, 9, 10]))
            .unwrap()
            .logits;
        assert!(max_abs_diff(&a, &b) < 1e-5);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::static_kv_greedy_matches_attn_kv_reference_path");
    }

    /// **AC2 (op counter).** After warm-up, N single-token steps on the static cache record **zero**
    /// KV materializations (no `cat`, no `repeat_kv`) and the cache's live bytes do not grow; the
    /// growing cache under the same driver records exactly one per attention layer per step (the
    /// `cat` pair — it attends un-expanded through `sdpa_gqa_causal` like the static cache), and
    /// with the `Expanded` formulation selected three (the `cat` pair plus two `repeat_kv`) — which
    /// is what proves both that the counter counts and that the selector switches the arithmetic.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn static_kv_decode_steps_materialize_nothing_and_hold_memory_flat() {
        use crate::primitives::kv_cache::kv_materialize_count;
        let (cfg, mut model) = text_model();
        let attention_layers = attention_layer_count(&cfg);
        assert_eq!(attention_layers, 1);
        let steps = 16usize;

        let mut fixed = model.new_static_cache(64, STEP_MAX_CHECKPOINTS).unwrap();
        model
            .forward_step(&mut fixed, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        for t in [42i32, 9] {
            model
                .forward_step(&mut fixed, StepRequest::last(&[t]))
                .unwrap(); // warm-up
        }
        let memory = fixed.memory();
        let before = kv_materialize_count();
        for i in 0..steps {
            model
                .forward_step(&mut fixed, StepRequest::last(&[(i % 50) as i32]))
                .unwrap();
        }
        assert_eq!(
            kv_materialize_count() - before,
            0,
            "static KV steps must issue no cat / repeat_kv copies"
        );
        assert_eq!(
            fixed.memory().live_bytes,
            memory.live_bytes,
            "static KV live bytes are the preallocation and never grow"
        );
        assert_eq!(fixed.len(), 5 + steps as i32);

        let mut growing = StepModel::new_cache(&model);
        model
            .forward_step(&mut growing, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        for t in [42i32, 9] {
            model
                .forward_step(&mut growing, StepRequest::last(&[t]))
                .unwrap();
        }
        let memory = growing.memory();
        let before = kv_materialize_count();
        for i in 0..steps {
            model
                .forward_step(&mut growing, StepRequest::last(&[(i % 50) as i32]))
                .unwrap();
        }
        assert_eq!(
            kv_materialize_count() - before,
            (attention_layers * steps) as u64,
            "the growing gqa path materializes only the cat pair per attention layer per step"
        );
        assert!(growing.memory().live_bytes > memory.live_bytes);

        // The pre-S4 expanded formulation, selectable for comparison rows only: two `repeat_kv`
        // on top of the `cat` pair, on the growing slots.
        model.set_attn_formulation(AttnFormulation::Expanded);
        assert_eq!(model.attn_formulation(), AttnFormulation::Expanded);
        let before = kv_materialize_count();
        for i in 0..steps {
            model
                .forward_step(&mut growing, StepRequest::last(&[(i % 50) as i32]))
                .unwrap();
        }
        assert_eq!(
            kv_materialize_count() - before,
            (3 * attention_layers * steps) as u64,
            "the expanded formulation materializes cat + 2x repeat_kv per attention layer per step"
        );
        // ... and never touches the static cache, which has no expansion to select.
        let before = kv_materialize_count();
        for i in 0..steps {
            model
                .forward_step(&mut fixed, StepRequest::last(&[(i % 50) as i32]))
                .unwrap();
        }
        assert_eq!(kv_materialize_count() - before, 0);
        model.set_attn_formulation(AttnFormulation::Gqa);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::static_kv_decode_steps_materialize_nothing_and_hold_memory_flat");
    }

    /// The two formulations agree on the tiny f32 config to reduction order (the growing slots
    /// attend through `sdpa_gqa_causal` or `repeat_kv` + `sdpa`; same tokens either way), and the
    /// step record names the formulation that ran.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn attn_formulation_selector_switches_the_growing_arithmetic_and_is_recorded() {
        use crate::decode::{generate_step, CancelFlag, GenerationConfig};
        let (_cfg, mut model) = text_model();
        let prompt = [1i32, 7, 3, 42, 9];
        let cfg = GenerationConfig {
            max_new_tokens: 12,
            seed: Some(5),
            ..Default::default()
        };
        assert_eq!(model.attn_formulation(), AttnFormulation::Gqa);
        model.set_step_kv_cache(KvCacheKind::Growing);
        let (gqa, record) =
            generate_step(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(record.attn_formulation, AttnFormulation::Gqa);
        assert_eq!(record.kv_cache, KvCacheKind::Growing);
        model.set_attn_formulation(AttnFormulation::Expanded);
        let (expanded, record) =
            generate_step(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(record.attn_formulation, AttnFormulation::Expanded);
        assert_eq!(expanded.tokens, gqa.tokens);
        // The static cache ignores the selector, and its record says so (what ran, not what was
        // configured).
        model.set_step_kv_cache(KvCacheKind::Static);
        let (fixed, record) =
            generate_step(&model, &prompt, &cfg, &CancelFlag::new(), &mut |_| {}, None).unwrap();
        assert_eq!(record.kv_cache, KvCacheKind::Static);
        assert_eq!(record.attn_formulation, AttnFormulation::Gqa);
        assert_eq!(fixed.tokens, gqa.tokens);
        model.set_step_kv_cache(KvCacheKind::Growing);

        let mut a = StepModel::new_cache(&model);
        let mut b = StepModel::new_cache(&model);
        model.set_attn_formulation(AttnFormulation::Gqa);
        let la = model
            .forward_step(&mut a, StepRequest::all(&prompt))
            .unwrap()
            .logits;
        model.set_attn_formulation(AttnFormulation::Expanded);
        let lb = model
            .forward_step(&mut b, StepRequest::all(&prompt))
            .unwrap()
            .logits;
        assert!(max_abs_diff(&la, &lb) < 1e-5);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::attn_formulation_selector_switches_the_growing_arithmetic_and_is_recorded");
    }

    /// **AC3 (tiny config, storage identity).** Through 100 single-token steps and a rollback the
    /// static attention buffers keep their storage addresses; the rollback then re-decodes exactly
    /// (the rolled-back positions are overwritten in place).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn static_kv_buffers_keep_their_addresses_across_100_steps_and_rollback() {
        let (_cfg, model) = text_model();
        let mut cache = model.new_static_cache(128, 8).unwrap();
        let addresses = cache.static_kv_addresses().unwrap();
        assert_eq!(addresses.len(), 1);
        assert_ne!(addresses[0].0, addresses[0].1);
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        for i in 0..100 {
            model
                .forward_step(&mut cache, StepRequest::last(&[i * 7 % 50]))
                .unwrap();
            assert_eq!(cache.static_kv_addresses().unwrap(), addresses);
        }
        assert_eq!(cache.len(), 103);
        let n = *cache.checkpoint_offsets().first().unwrap();
        assert!(n > 3 && n < 103);
        let fresh_logits = {
            let mut fresh = model.new_static_cache(128, 0).unwrap();
            let mut tokens = vec![1i32, 7, 3];
            tokens.extend((0..(n - 3)).map(|i| i * 7 % 50));
            model
                .forward_step(&mut fresh, StepRequest::last(&tokens))
                .unwrap();
            model
                .forward_step(&mut fresh, StepRequest::last(&[33]))
                .unwrap()
                .logits
        };
        cache.rollback_to(n).unwrap();
        assert_eq!(cache.len(), n);
        assert_eq!(cache.static_kv_addresses().unwrap(), addresses);
        let replayed = model
            .forward_step(&mut cache, StepRequest::last(&[33]))
            .unwrap()
            .logits;
        assert_eq!(cache.static_kv_addresses().unwrap(), addresses);
        assert!(max_abs_diff(&fresh_logits, &replayed) < 1e-5);
        assert_eq!(cache.len(), n + 1);
        cache.reset();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.static_kv_addresses().unwrap(), addresses);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::static_kv_buffers_keep_their_addresses_across_100_steps_and_rollback");
    }

    /// sc-24441: a request's record names the attention its cached steps ran — the length-aware
    /// decode attention whenever the model's device positions are active (the static cache that
    /// stages them, and an un-expanded growing cache alike), `gqa` / `expanded` otherwise.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn records_report_the_decode_attention_when_device_positions_run_it() {
        use crate::decode::{generate_step, CancelFlag, GenerationConfig};
        let (_cfg, mut model) = text_model();
        let config = GenerationConfig {
            max_new_tokens: 6,
            seed: Some(5),
            ..Default::default()
        };
        let attention = |model: &Qwen35Model| {
            let (_, record) = generate_step(
                model,
                &[1, 7, 3, 42, 9],
                &config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            record.report(false).attention
        };
        assert!(!model.device_positions(), "off on the CPU by default");
        assert_eq!(attention(&model), "gqa");
        model.set_device_positions(true);
        assert_eq!(attention(&model), "decode_attention");
        model.set_step_kv_cache(KvCacheKind::Growing);
        assert_eq!(attention(&model), "decode_attention");
        model.set_attn_formulation(AttnFormulation::Expanded);
        assert_eq!(
            attention(&model),
            "expanded",
            "the expanded selector keeps sdpa"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::records_report_the_decode_attention_when_device_positions_run_it");
    }

    /// sc-24441: a cache's graph identity follows the device buffers a captured step touches,
    /// not only its host address — stable across steps, but a fresh cache moved into the same
    /// place (fresh static K/V; fresh device positions) reads as a different identity, so the
    /// runner never replays a graph into freed buffers. The attention-only decoder has no
    /// checkpoint ring, so the K/V and position buffers are all that can move the identity.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn graph_identity_follows_the_kv_and_position_buffers() {
        let (_cfg, mut model) = text_model_attention_only_on(&Device::Cpu);
        let mut cache = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        assert!(cache.device_positions().is_none());
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        let identity = DecodeCache::graph_identity(&cache);
        model
            .forward_step(&mut cache, StepRequest::last(&[5]))
            .unwrap();
        assert_eq!(identity, DecodeCache::graph_identity(&cache), "stable");
        // A fresh cache in the same place: only its static K/V buffers differ.
        cache = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        let fresh = DecodeCache::graph_identity(&cache);
        assert_ne!(identity, fresh, "fresh K/V buffers");

        model.set_device_positions(true);
        let mut cache = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        let identity = DecodeCache::graph_identity(&cache);
        // The same K/V buffers with fresh position buffers.
        cache.positions = Some(DevicePositions::new(&Device::Cpu).unwrap());
        assert_ne!(
            identity,
            DecodeCache::graph_identity(&cache),
            "fresh position buffers"
        );

        // A prefix restore (sc-24437): a fresh cache seeded with the live cache's prefix and
        // moved into its place holds the same positions in different buffers.
        let mut cache = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        let identity = DecodeCache::graph_identity(&cache);
        let state = cache.prefix_snapshot().unwrap();
        let mut restored = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        restored.restore_prefix(&state).unwrap();
        cache = restored;
        assert_eq!(cache.len(), 3);
        assert_ne!(
            identity,
            DecodeCache::graph_identity(&cache),
            "a restored cache in its place"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::graph_identity_follows_the_kv_and_position_buffers");
    }

    /// sc-24134 after sc-24131 and sc-24441: the CUDA-graph declarations. A linear layer that
    /// keeps the per-token checkpoint ring holds its state at stable addresses; with device
    /// positions (off by default on the CPU) the static cache and the model pass — before and
    /// after a forward — and without them both say `positions_host_scalar`. A ring-less linear
    /// layer still replaces its state per step (`deltanet_state_unstable`, including once a ring
    /// is dropped), and a growing attention cache is `growing_kv`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn graph_support_accepts_the_ringed_static_cache_and_names_the_rest() {
        let (_cfg, mut model) = text_model();
        assert!(!model.device_positions(), "off on the CPU by default");
        assert_eq!(model.graph_support(), Err("positions_host_scalar"));
        let host_positions = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        assert_eq!(
            DecodeCache::graph_support(&host_positions),
            Err("positions_host_scalar")
        );
        model.set_device_positions(true);
        assert_eq!(model.graph_support(), Ok(()));

        let mut ringed = model.new_static_cache(16, STEP_MAX_CHECKPOINTS).unwrap();
        assert!(ringed.device_positions().is_some());
        assert_eq!(DecodeCache::graph_support(&ringed), Ok(()));
        model
            .forward_step(&mut ringed, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        model
            .forward_step(&mut ringed, StepRequest::last(&[5]))
            .unwrap();
        assert_eq!(DecodeCache::graph_support(&ringed), Ok(()));
        // A deeper retention reallocates the rings a captured graph writes: the identity moves,
        // so the runner drops its graphs.
        let identity = DecodeCache::graph_identity(&ringed);
        assert_eq!(identity, DecodeCache::graph_identity(&ringed), "stable");
        ringed
            .set_max_checkpoints(STEP_MAX_CHECKPOINTS + 2)
            .unwrap();
        assert_ne!(identity, DecodeCache::graph_identity(&ringed));
        ringed.set_max_checkpoints(0).unwrap();
        assert_eq!(
            DecodeCache::graph_support(&ringed),
            Err("deltanet_state_unstable")
        );

        let ringless = model
            .new_static_cache(16, REFERENCE_MAX_CHECKPOINTS)
            .unwrap();
        assert_eq!(
            DecodeCache::graph_support(&ringless),
            Err("deltanet_state_unstable")
        );
        let growing = model.new_cache_with_checkpoints(STEP_MAX_CHECKPOINTS);
        assert_eq!(DecodeCache::graph_support(&growing), Err("growing_kv"));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::graph_support_accepts_the_ringed_static_cache_and_names_the_rest");
    }

    fn assert_rows_close(what: &str, a: &Tensor, b: &Tensor) {
        assert_eq!(a.dims(), b.dims(), "{what}: shape");
        let (a, b) = (host(a), host(b));
        let scale = b.iter().fold(1f32, |m, x| m.max(x.abs()));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-4 * scale,
                "{what}: [{i}] device positions {x} vs host {y}"
            );
        }
    }

    /// sc-24441 AC (CPU half): the device-positions step path — RoPE from device positions, the
    /// full-attention K/V written at a device index and attended by the length-aware decode
    /// attention, the DeltaNet ring read and written through device slot indices — agrees with
    /// the host path to f32 rounding through a prefill, decodes, a 4-token verify with hidden
    /// states, a rollback into it (a ring-slot selection) and decodes past it, on the hybrid and
    /// the attention-only configs; greedy tokens through the step driver and the speculative
    /// engine are identical; and the cache's host bookkeeping (lengths, restorable positions) is
    /// the same on both paths.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn device_positions_steps_match_the_host_path() {
        use crate::decode::{
            generate_speculative, generate_step, CancelFlag, GenerationConfig, NgramProposer,
            SpeculativePrompt,
        };
        let device = Device::Cpu;
        for (what, build) in [
            (
                "hybrid",
                text_model_on as fn(&Device) -> (Qwen35Config, Qwen35Model),
            ),
            ("attention-only", text_model_attention_only_on),
        ] {
            let (_, host_model) = build(&device);
            let (_, mut dev_model) = build(&device);
            dev_model.set_device_positions(true);
            let mut hc = host_model.new_cache_for(40, 3).unwrap();
            let mut dc = dev_model.new_cache_for(40, 3).unwrap();
            assert!(hc.device_positions().is_none() && dc.device_positions().is_some());
            // The growing reference cache of the device-positions model: one arithmetic with its
            // static path, bit for bit.
            let mut gc = dev_model.new_cache_with_checkpoints(3);
            let steps: [(&[i32], bool); 6] = [
                (&[1, 7, 3, 42, 9, 1, 7], false),
                (&[3], false),
                (&[5], false),
                (&[4, 5, 6, 7], true),
                (&[8], false),
                (&[2], false),
            ];
            for (n, (tokens, all)) in steps.iter().enumerate() {
                let req = if *all {
                    StepRequest::all(tokens).with_hidden(true)
                } else {
                    StepRequest::last(tokens)
                };
                let h = host_model.forward_step(&mut hc, req.clone()).unwrap();
                let d = dev_model.forward_step(&mut dc, req.clone()).unwrap();
                let g = dev_model.forward_step(&mut gc, req).unwrap();
                assert_rows_close(&format!("{what} step {n}"), &d.logits, &h.logits);
                assert_eq!(host(&g.logits), host(&d.logits), "{what} step {n}: growing");
                if let (Some(dh), Some(hh)) = (&d.hidden, &h.hidden) {
                    assert_rows_close(&format!("{what} step {n} hidden"), dh, hh);
                }
                assert_eq!(hc.offset(), dc.offset());
                assert_eq!(hc.checkpoint_offsets(), dc.checkpoint_offsets());
                if *all {
                    let back = hc.offset() - 2;
                    hc.rollback_to(back).unwrap();
                    dc.rollback_to(back).unwrap();
                    gc.rollback_to(back).unwrap();
                }
            }
            let mut config = GenerationConfig {
                max_new_tokens: 12,
                seed: Some(0),
                stop_tokens: Vec::new(),
                ..Default::default()
            };
            config.sampling.temperature = 0.0;
            let prompt = [1i32, 7, 3, 42, 9, 1, 7, 3];
            let step = |m: &Qwen35Model| {
                generate_step(m, &prompt, &config, &CancelFlag::new(), &mut |_| {}, None)
                    .unwrap()
                    .0
                    .tokens
            };
            let greedy = step(&host_model);
            assert_eq!(step(&dev_model), greedy, "{what}: step driver");
            let spec = |m: &Qwen35Model| {
                generate_speculative(
                    m,
                    &mut NgramProposer { max_ngram: 3 },
                    SpeculativePrompt::Tokens(&prompt),
                    &config,
                    3,
                    &CancelFlag::new(),
                    &mut |_| {},
                    None,
                )
                .unwrap()
                .output
                .tokens
            };
            assert_eq!(spec(&dev_model), spec(&host_model), "{what}: speculative");
            assert_eq!(spec(&dev_model), greedy, "{what}: greedy-exact");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::device_positions_steps_match_the_host_path");
    }

    /// sc-24441: a replayed step's host side ([`DecodeCache::replay_advance`]) leaves the cache
    /// exactly where the forward it stands for does — lengths, the restorable window and the live
    /// ring views — and refuses where a replay could not be correct (no device positions, or no
    /// live state to read at position zero).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn replay_advance_does_the_forwards_bookkeeping() {
        let (_, mut model) = text_model();
        model.set_device_positions(true);
        let mut forward = model.new_cache_for(32, 3).unwrap();
        let mut replayed = model.new_cache_for(32, 3).unwrap();
        assert!(
            DecodeCache::replay_advance(&mut replayed, 1).is_err(),
            "nothing to replay from at position zero"
        );
        for c in [&mut forward, &mut replayed] {
            model
                .forward_step(c, StepRequest::last(&[1, 7, 3, 42]))
                .unwrap();
        }
        for n in [1usize, 4, 1] {
            let tokens = vec![5i32; n];
            model
                .forward_step(&mut forward, StepRequest::all(&tokens))
                .unwrap();
            DecodeCache::stage_positions(&mut replayed).unwrap();
            DecodeCache::replay_advance(&mut replayed, n).unwrap();
            assert_eq!(forward.offset(), replayed.offset());
            assert_eq!(forward.checkpoint_offsets(), replayed.checkpoint_offsets());
            let views = |c: &Qwen35Cache| -> Vec<usize> {
                c.recurrent_states()
                    .iter()
                    .flat_map(|(conv, ssm)| {
                        [conv.unwrap(), ssm.unwrap()]
                            .map(|t| crate::primitives::storage_address(t).unwrap())
                    })
                    .collect()
            };
            let rings = |c: &Qwen35Cache| c.recurrent_ring_addresses().unwrap();
            // The live views sit at the same slot offsets of each cache's own ring.
            let offsets = |c: &Qwen35Cache| -> Vec<usize> {
                let base: Vec<usize> = rings(c).iter().flat_map(|(a, b)| [*a, *b]).collect();
                views(c).iter().zip(&base).map(|(v, b)| v - b).collect()
            };
            assert_eq!(offsets(&forward), offsets(&replayed));
        }
        let mut host = {
            model.set_device_positions(false);
            model.new_cache_for(32, 3).unwrap()
        };
        model
            .forward_step(&mut host, StepRequest::last(&[1, 7]))
            .unwrap();
        assert!(DecodeCache::replay_advance(&mut host, 1).is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::replay_advance_does_the_forwards_bookkeeping");
    }

    /// **E6.** The static cache is bounded by the request and the model: a capacity of zero is a
    /// plain error (not a capacity bound), one past `max_position_embeddings` is the typed
    /// `KvCapacityExceeded` — both refused before allocation; a step that would run past the
    /// capacity is refused **before** any layer runs, leaving the cache (and its checkpoints)
    /// exactly as they were; the step driver surfaces the same typed error for an over-budget
    /// request.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn static_kv_capacity_is_bounded_and_fails_closed() {
        use crate::decode::{generate_step, CancelFlag, GenerationConfig};
        let (cfg, model) = text_model();
        assert_eq!(cfg.max_position_embeddings, 128);
        let zero = model.new_static_cache(0, 0).unwrap_err();
        assert!(
            matches!(&zero, Error::Msg(m) if m.contains("at least one position")),
            "{zero}"
        );
        assert!(matches!(
            model.new_static_cache(129, 0),
            Err(Error::KvCapacityExceeded {
                requested: 129,
                capacity: 128
            })
        ));
        assert_eq!(
            model.new_static_cache(128, 0).unwrap().kv_capacity(),
            Some(128)
        );

        let mut cache = model.new_static_cache(6, STEP_MAX_CHECKPOINTS).unwrap();
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3, 42]))
            .unwrap();
        let checkpoints = cache.checkpoint_offsets();
        let memory = cache.memory();
        let err = model
            .forward_step(&mut cache, StepRequest::last(&[9, 2, 11]))
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::KvCapacityExceeded {
                    requested: 7,
                    capacity: 6
                }
            ),
            "{err}"
        );
        assert_eq!(cache.len(), 4, "a refused step does not advance");
        assert_eq!(cache.checkpoint_offsets(), checkpoints);
        assert_eq!(cache.memory(), memory);
        model
            .forward_step(&mut cache, StepRequest::last(&[9, 2]))
            .unwrap();
        assert_eq!(cache.len(), 6);

        // Through the driver: prompt + budget past the model bound.
        let over = GenerationConfig {
            max_new_tokens: 200,
            seed: Some(1),
            ..Default::default()
        };
        let err = generate_step(
            &model,
            &[1, 7, 3],
            &over,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::KvCapacityExceeded {
                    requested: 203,
                    capacity: 128
                }
            ),
            "{err}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::static_kv_capacity_is_bounded_and_fails_closed");
    }

    /// **E6.** The preallocation is what the cache reports as live bytes from its first step, and
    /// [`Qwen35Model::static_kv_bytes`] is that exact number (the term admission charges).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn static_kv_preallocation_is_priced_exactly() {
        let (cfg, model) = text_model();
        let capacity = 40usize;
        let cache = model.new_static_cache(capacity, 0).unwrap();
        let expected = attention_layer_count(&cfg)
            * 2
            * (cfg.num_kv_heads as usize)
            * (cfg.head_dim as usize)
            * capacity
            * model.compute_dtype().size_in_bytes();
        assert_eq!(model.static_kv_bytes(capacity), expected);
        assert_eq!(
            cache.memory().live_bytes,
            expected,
            "an empty static cache already holds its whole preallocation"
        );
        let mut cache = cache;
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        assert!(cache.memory().live_bytes >= expected);
        assert_eq!(
            cache.memory().live_bytes - expected,
            cache.recurrent_bytes(),
            "past the preallocation only the recurrent state is live"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::static_kv_preallocation_is_priced_exactly");
    }

    /// **E6, a static cache with a checkpoint ring** — the CPU twin of the real-weight AC3 memory
    /// assertion (`tests/static_kv_parity.rs`, corrected in sc-24140's terminal run): from its
    /// creation to its last step the cache holds exactly the KV preallocation
    /// ([`Qwen35Model::static_kv_bytes`]) plus the per-token checkpoint ring (sc-24131) admission
    /// prices for it ([`Qwen35Model::recurrent_state_bytes`]`(1 + max_checkpoints)`) — one ring
    /// slot counted live, the rest as checkpoints — and neither decoding nor a rollback grows it or
    /// moves the KV buffers.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn ringed_static_cache_holds_exactly_what_admission_prices() {
        let (_cfg, model) = text_model();
        let (capacity, max_checkpoints) = (40usize, 4usize);
        let mut cache = model.new_static_cache(capacity, max_checkpoints).unwrap();
        let kv_bytes = model.static_kv_bytes(capacity);
        let one_state = model.recurrent_state_bytes(1);
        let ring_bytes = model.recurrent_state_bytes(1 + max_checkpoints);
        assert!(one_state > 0 && ring_bytes == 5 * one_state);
        let preallocated = cache.memory();
        assert_eq!(
            cache.recurrent_bytes(),
            ring_bytes,
            "the rings, from creation"
        );
        assert_eq!(
            preallocated.total_bytes() - cache.recurrent_bytes(),
            kv_bytes,
            "the KV component is exactly the static preallocation"
        );
        assert_eq!(preallocated.total_bytes(), kv_bytes + ring_bytes);
        assert_eq!(
            preallocated,
            CacheMemory {
                live_bytes: kv_bytes + one_state,
                checkpoint_bytes: ring_bytes - one_state,
            }
        );
        let addresses = cache.static_kv_addresses().unwrap();
        model
            .forward_step(&mut cache, StepRequest::last(&[1, 7, 3]))
            .unwrap();
        for token in [42, 5, 9, 11, 2] {
            model
                .forward_step(&mut cache, StepRequest::last(&[token]))
                .unwrap();
        }
        assert_eq!(cache.memory(), preallocated, "nothing grew while decoding");
        let n = *cache.checkpoint_offsets().first().unwrap();
        cache.rollback_to(n).unwrap();
        assert_eq!(cache.len(), n);
        assert_eq!(cache.memory(), preallocated, "nor on a rollback");
        assert_eq!(cache.static_kv_addresses().unwrap(), addresses);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::ringed_static_cache_holds_exactly_what_admission_prices");
    }

    fn test_lora_fixture(
        cfg_val: &Value,
        targets: &[(usize, QwenLoraProjection)],
        dtype: DType,
    ) -> (ValidatedLlmAdapter, Weights) {
        use core_llm::adapter::{
            AdapterIdentity, QwenAdapterGeometry, ResolvedLoraProjection, SafetensorsDType,
        };
        let geometry = QwenAdapterGeometry::from_json_value(cfg_val).unwrap();
        let rank = 2usize;
        let lora_alpha = 4.0f64;
        let scale = lora_alpha / rank as f64;
        let st_dtype = match dtype {
            DType::BF16 => SafetensorsDType::BF16,
            DType::F16 => SafetensorsDType::F16,
            _ => SafetensorsDType::F32,
        };
        let mut projections = Vec::with_capacity(targets.len());
        let mut tensors = HashMap::new();
        for (idx, &(layer, proj)) in targets.iter().enumerate() {
            let (out_features, in_features) = proj.projection_shape(&geometry).unwrap();
            let a_key = format!(
                "base_model.model.model.layers.{layer}.{}.lora_A.weight",
                proj.peft_suffix()
            );
            let b_key = format!(
                "base_model.model.model.layers.{layer}.{}.lora_B.weight",
                proj.peft_suffix()
            );
            let a_data: Vec<f32> = (0..rank * in_features)
                .map(|k| (((k + idx * 7) % 13) as f32 - 6.0) * 0.03)
                .collect();
            let b_data: Vec<f32> = (0..out_features * rank)
                .map(|k| (((k + idx * 11) % 17) as f32 - 8.0) * 0.02)
                .collect();
            tensors.insert(
                a_key.clone(),
                Tensor::from_vec(a_data, (rank, in_features), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap(),
            );
            tensors.insert(
                b_key.clone(),
                Tensor::from_vec(b_data, (out_features, rank), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap(),
            );
            projections.push(ResolvedLoraProjection {
                layer,
                projection: proj,
                lora_a_key: a_key,
                lora_b_key: b_key,
                dtype: st_dtype,
                rank: rank as u32,
                lora_alpha,
                scale,
                in_features,
                out_features,
            });
        }
        let adapter = ValidatedLlmAdapter {
            identity: AdapterIdentity {
                adapter_digest: "sha256:test".into(),
                config_sha256: "test-cfg".into(),
                weights_sha256: "test-weights".into(),
                base_config_sha256: "test-base-cfg".into(),
                base_model_name_or_path: "Qwen/Qwen3.8-27B".into(),
                peft_type: "LORA".into(),
                default_rank: rank as u32,
                default_lora_alpha: lora_alpha,
                use_rslora: false,
                default_scale: scale,
                target_modules: projections
                    .iter()
                    .map(|p| p.projection.short_name().to_string())
                    .collect(),
                mapped_projection_count: projections.len(),
                tensor_count: projections.len() * 2,
                adapter_weight_bytes: 0,
            },
            weights_path: std::path::PathBuf::from("adapter_model.safetensors"),
            config_path: std::path::PathBuf::from("adapter_config.json"),
            geometry,
            projections,
        };
        (adapter, Weights::from_map(tensors, Device::Cpu))
    }

    #[test]
    fn horizontal_fusion_lora_zero_copy_and_fallback_contract() {
        use crate::primitives::kv_cache::storage_address;

        let cfg_val = cfg_json();
        let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
        let weights = synthetic_weights(&cfg);
        let mut model =
            Qwen35Model::from_weights(&weights, "model.language_model", cfg.clone()).unwrap();
        let unfused = with_unfused_projections(|| {
            Qwen35Model::from_weights(&weights, "model.language_model", cfg.clone()).unwrap()
        });
        assert_eq!(model.weight_census().projections.dense.count, 17);
        assert_eq!(unfused.weight_census().projections.dense.count, 32);
        assert_eq!(
            model.weight_census().total().params,
            unfused.weight_census().total().params
        );
        assert!(
            model
                .lora_projection(0, QwenLoraProjection::LinearAttnInProjQkv)
                .is_none(),
            "fused linear group has no individual projection handle until adapted"
        );
        assert!(
            model
                .lora_projection(3, QwenLoraProjection::SelfAttnQProj)
                .is_none(),
            "fused attention group has no individual projection handle until adapted"
        );

        let proj_weight = |p: &Projection| -> Tensor {
            match p {
                Projection::Dense(l) => l.weight().clone(),
                Projection::Adapted(a) => a.dense_base().unwrap().weight().clone(),
                _ => panic!("expected dense or dense-adapted projection"),
            }
        };

        #[cfg(feature = "test-support")]
        {
            let frozen = model.frozen_training_tensors().unwrap();
            let unfused_frozen = unfused.frozen_training_tensors().unwrap();
            let params = |ts: &[Tensor]| ts.iter().map(|t| t.elem_count()).sum::<usize>();
            assert_eq!(params(&frozen), params(&unfused_frozen));
        }

        // Atomic validation failure before any group is unfused leaves census & groups intact.
        let targets = [
            (0, QwenLoraProjection::LinearAttnInProjQkv),
            (0, QwenLoraProjection::LinearAttnInProjA),
            (3, QwenLoraProjection::SelfAttnQProj),
            (3, QwenLoraProjection::MlpGateProj),
        ];
        let (mut bad_adapter, bad_weights) = test_lora_fixture(&cfg_val, &targets, DType::F32);
        bad_adapter.projections.last_mut().unwrap().in_features += 8;
        assert!(model
            .apply_qwen_lora_adapter(&bad_adapter, &bad_weights)
            .is_err());
        assert_eq!(model.weight_census().projections.dense.count, 17);
        assert!(model
            .lora_projection(0, QwenLoraProjection::LinearAttnInProjQkv)
            .is_none());

        // Valid apply unfuses ONLY the targeted groups, sharing the base buffer with zero copies.
        let (adapter, adapter_weights) = test_lora_fixture(&cfg_val, &targets, DType::F32);
        model
            .apply_qwen_lora_adapter(&adapter, &adapter_weights)
            .unwrap();
        assert!(matches!(
            model
                .lora_projection(0, QwenLoraProjection::LinearAttnInProjQkv)
                .unwrap(),
            Projection::Adapted(_)
        ));
        assert!(matches!(
            model
                .lora_projection(0, QwenLoraProjection::LinearAttnInProjZ)
                .unwrap(),
            Projection::Dense(_)
        ));
        // Layer 1 (linear) & layers 0/1/2 MLP were not targeted -> stay fused (total = 17 - 1 + 3 - 1 + 1 + 3 - 1 + 1 = 23).
        assert_eq!(model.weight_census().projections.dense.count, 23);

        let q_w = proj_weight(
            model
                .lora_projection(3, QwenLoraProjection::SelfAttnQProj)
                .unwrap(),
        );
        let k_w = proj_weight(
            model
                .lora_projection(3, QwenLoraProjection::SelfAttnKProj)
                .unwrap(),
        );
        let v_w = proj_weight(
            model
                .lora_projection(3, QwenLoraProjection::SelfAttnVProj)
                .unwrap(),
        );
        let q_base = storage_address(&q_w).unwrap();
        let cols = cfg.hidden_size as usize;
        let q_rows = (cfg.num_heads * cfg.head_dim * 2) as usize;
        let kv_rows = (cfg.num_kv_heads * cfg.head_dim) as usize;
        assert_eq!(storage_address(&k_w).unwrap(), q_base + q_rows * cols * 4);
        assert_eq!(
            storage_address(&v_w).unwrap(),
            q_base + (q_rows + kv_rows) * cols * 4
        );

        // Clearing adapters coalesces dense slices cleanly back into horizontally fused groups.
        model.clear_qwen_lora_adapter().unwrap();
        assert_eq!(model.weight_census().projections.dense.count, 17);
        assert!(model
            .lora_projection(3, QwenLoraProjection::SelfAttnQProj)
            .is_none());

        #[cfg(feature = "test-support")]
        {
            let refuse_frozen = model.frozen_training_tensors().unwrap();
            let unfused_frozen = unfused.frozen_training_tensors().unwrap();
            let params = |ts: &[Tensor]| ts.iter().map(|t| t.elem_count()).sum::<usize>();
            assert_eq!(params(&refuse_frozen), params(&unfused_frozen));
        }

        // Fallback rules: MLX-affine `.scales` companion or ModelOpt disables group fusion cleanly.
        let mut affine_map: HashMap<String, Tensor> = weights
            .keys()
            .map(|k| (k.to_string(), weights.get(k).unwrap().clone()))
            .collect();
        affine_map.insert(
            "model.language_model.layers.3.self_attn.q_proj.scales".into(),
            Tensor::ones(
                (cfg.num_heads as usize * cfg.head_dim as usize * 2, 1),
                DType::F32,
                &Device::Cpu,
            )
            .unwrap(),
        );
        let with_scales = Qwen35Model::from_weights(
            &Weights::from_map(affine_map, Device::Cpu),
            "model.language_model",
            cfg.clone(),
        )
        .unwrap();
        assert_eq!(
            with_scales.weight_census().projections.dense.count,
            19,
            "layer 3 attention skips fusion when `.scales` is present while other groups still fuse"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn horizontal_fused_matches_unfused_across_dense_quantized_lora_and_tree_verify() {
        use crate::decode::step::{StepModel, TreeVerify};
        use crate::primitives::paged_kv_cache::BlockPool;

        {
            let dtype = DType::F32;
            let mut cfg_val = cfg_json();
            cfg_val["text_config"]["mtp_num_hidden_layers"] = json!(1);
            cfg_val["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
            let cfg = Qwen35Config::from_json(&cfg_val).unwrap();
            let w = synthetic_weights(&cfg);
            let mut fused = Qwen35Model::from_weights_dtype(
                &w,
                "model.language_model",
                cfg.clone(),
                None,
                dtype,
            )
            .unwrap();
            let mut unfused = with_unfused_projections(|| {
                Qwen35Model::from_weights_dtype(
                    &w,
                    "model.language_model",
                    cfg.clone(),
                    None,
                    dtype,
                )
                .unwrap()
            });

            // 1. Prefill + decode parity
            let mut cf = fused.new_cache();
            let mut cu = unfused.new_cache();
            let lf = fused.forward(&ids(&[1, 7, 3]), &mut cf, 0).unwrap();
            let lu = unfused.forward(&ids(&[1, 7, 3]), &mut cu, 0).unwrap();
            let tol = 2e-5;
            assert!(
                max_abs_diff(&lf, &lu) < tol,
                "{dtype:?} prefill diff {}",
                max_abs_diff(&lf, &lu)
            );
            let df = fused.forward(&ids(&[9]), &mut cf, 3).unwrap();
            let du = unfused.forward(&ids(&[9]), &mut cu, 3).unwrap();
            assert!(
                max_abs_diff(&df, &du) < tol,
                "{dtype:?} decode diff {}",
                max_abs_diff(&df, &du)
            );

            // 2. Continuous batching (`decode_logits_per_seq`) parity
            let pool_f = BlockPool::new(16);
            let pool_u = BlockPool::new(16);
            let mut bf0 = fused.new_paged_cache(pool_f.clone());
            let mut bf1 = fused.new_paged_cache(pool_f);
            let mut bu0 = unfused.new_paged_cache(pool_u.clone());
            let mut bu1 = unfused.new_paged_cache(pool_u);
            let batch_ids =
                Tensor::from_vec(vec![1u32, 7, 3, 2, 5, 9], (2, 3), &Device::Cpu).unwrap();
            let pos = [0i32, 1, 2, 0, 1, 2];
            let lbf = fused
                .decode_logits_per_seq(&batch_ids, &mut [&mut bf0, &mut bf1], &pos)
                .unwrap();
            let lbu = unfused
                .decode_logits_per_seq(&batch_ids, &mut [&mut bu0, &mut bu1], &pos)
                .unwrap();
            assert!(
                max_abs_diff(&lbf, &lbu) < tol,
                "{dtype:?} batch prefill diff {}",
                max_abs_diff(&lbf, &lbu)
            );

            // 3. Tree verify parity
            let base = cf.offset();
            let mut tree = core_llm::DraftTree::new();
            tree.push(0, 4, None).unwrap();
            tree.push(1, 8, None).unwrap();
            tree.push(0, 5, None).unwrap();
            let tv = TreeVerify {
                tree: &tree,
                anchor: 9,
                want_hidden: true,
            };
            let tf = StepModel::forward_tree(&fused, &mut cf, &tv).unwrap();
            let tu = StepModel::forward_tree(&unfused, &mut cu, &tv).unwrap();
            assert!(
                max_abs_diff(&tf.step.logits, &tu.step.logits) < tol,
                "{dtype:?} tree logits diff {}",
                max_abs_diff(&tf.step.logits, &tu.step.logits)
            );
            assert!(
                max_abs_diff(
                    tf.step.hidden.as_ref().unwrap(),
                    tu.step.hidden.as_ref().unwrap(),
                ) < tol
            );
            cf.abort_tree(base).unwrap();
            cu.abort_tree(base).unwrap();

            // 4. MTP head parity
            let mtp_f = Qwen35Mtp::from_weights_with(&w, &fused, None).unwrap();
            let mtp_u = with_unfused_projections(|| {
                Qwen35Mtp::from_weights_with(&w, &unfused, None).unwrap()
            });
            let prev =
                Tensor::zeros((1, 1, cfg.hidden_size as usize), dtype, &Device::Cpu).unwrap();
            let (mdf, _) = mtp_f.step(2, &prev, 0, 0, &mut mtp_f.new_cache()).unwrap();
            let (mdu, _) = mtp_u.step(2, &prev, 0, 0, &mut mtp_u.new_cache()).unwrap();
            assert!(
                max_abs_diff(&mdf, &mdu) < tol,
                "{dtype:?} mtp diff {}",
                max_abs_diff(&mdf, &mdu)
            );

            // 5. LoRA apply parity + clear restoration (F32)
            if dtype == DType::F32 {
                let targets = [
                    (0, QwenLoraProjection::LinearAttnInProjQkv),
                    (0, QwenLoraProjection::LinearAttnInProjA),
                    (3, QwenLoraProjection::SelfAttnQProj),
                    (3, QwenLoraProjection::MlpGateProj),
                ];
                let (adapter, adapter_weights) = test_lora_fixture(&cfg_val, &targets, DType::F32);
                fused
                    .apply_qwen_lora_adapter(&adapter, &adapter_weights)
                    .unwrap();
                unfused
                    .apply_qwen_lora_adapter(&adapter, &adapter_weights)
                    .unwrap();

                let laf = fused
                    .forward(&ids(&[1, 7, 3]), &mut fused.new_cache(), 0)
                    .unwrap();
                let lau = unfused
                    .forward(&ids(&[1, 7, 3]), &mut unfused.new_cache(), 0)
                    .unwrap();
                assert!(max_abs_diff(&laf, &lau) < 2e-5);
                assert!(max_abs_diff(&laf, &lf) > 1e-4, "adapter changed outputs");

                let p_laf = BlockPool::new(16);
                let p_lau = BlockPool::new(16);
                let mut b_af0 = fused.new_paged_cache(p_laf.clone());
                let mut b_af1 = fused.new_paged_cache(p_laf);
                let mut b_au0 = unfused.new_paged_cache(p_lau.clone());
                let mut b_au1 = unfused.new_paged_cache(p_lau);
                let b_laf = fused
                    .decode_logits_per_seq(&batch_ids, &mut [&mut b_af0, &mut b_af1], &pos)
                    .unwrap();
                let b_lau = unfused
                    .decode_logits_per_seq(&batch_ids, &mut [&mut b_au0, &mut b_au1], &pos)
                    .unwrap();
                assert!(max_abs_diff(&b_laf, &b_lau) < 2e-5);

                fused.clear_qwen_lora_adapter().unwrap();
                let restored = fused
                    .forward(&ids(&[1, 7, 3]), &mut fused.new_cache(), 0)
                    .unwrap();
                assert!(
                    max_abs_diff(&restored, &lf) < 1e-6,
                    "clear_qwen_lora_adapter restored base logits"
                );
            }
        }

        // 6. Quantized Q8/Q4 load-time horizontal fusion parity
        let mut qcfg_val = synthetic_cfg_json();
        qcfg_val["text_config"]["linear_value_head_dim"] = json!(8);
        let qcfg = Qwen35Config::from_json(&qcfg_val).unwrap();
        let qw = synthetic_snapshot_weights(&qcfg);
        for spec in [QuantSpec::q8(), QuantSpec::q4()] {
            let fmt = ProjectionFormat::from(spec);
            let qf = Qwen35Model::from_weights_format(
                &qw,
                "model.language_model",
                qcfg.clone(),
                Some(&fmt),
            )
            .unwrap();
            let qu = with_unfused_projections(|| {
                Qwen35Model::from_weights_format(
                    &qw,
                    "model.language_model",
                    qcfg.clone(),
                    Some(&fmt),
                )
                .unwrap()
            });
            assert!(
                qf.weight_census().projections.ggml.count
                    < qu.weight_census().projections.ggml.count
            );
            let lqf = qf
                .forward(&ids(&[1, 7, 3]), &mut qf.new_cache(), 0)
                .unwrap();
            let lqu = qu
                .forward(&ids(&[1, 7, 3]), &mut qu.new_cache(), 0)
                .unwrap();
            assert!(
                max_abs_diff(&lqf, &lqu) < 1e-4,
                "{spec:?} quantized fused vs unfused diff {}",
                max_abs_diff(&lqf, &lqu)
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::qwen35::tests::horizontal_fused_matches_unfused_across_dense_quantized_lora_and_tree_verify");
    }

    #[test]
    fn qwen4_single_row_target_requires_installed_adapter() {
        assert!(!Qwen35Model::should_serialize_qwen4_rows(false, false));
        assert!(!Qwen35Model::should_serialize_qwen4_rows(false, true));
        // Unadapted Qwen4 on CUDA BF16 must stay batched (`single_row_target == false`).
        assert!(!Qwen35Model::should_serialize_qwen4_rows(true, false));
        // Adapted Qwen4 on CUDA BF16 serializes verify rows to match exact prefill.
        assert!(Qwen35Model::should_serialize_qwen4_rows(true, true));
    }
}
