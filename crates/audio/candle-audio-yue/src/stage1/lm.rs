//! The production stage 1: the YuE `LlamaForCausalLM` driven through candle-llm's primitives — the
//! Llama decoder ([`CausalLm`], GQA, bf16/q8/q4 projections), its preallocated [`StaticKvCache`],
//! the batched masked forward attending un-expanded ([`CausalLm::decode_logits_masked_gqa`]) and
//! the host reference sampler ([`sample_row_host`] with its `allowed` mask and the seeded
//! [`SplitMix64`] stream).
//!
//! ## Per-step cost
//!
//! A decode step does O(1) work beyond attention itself (which reads the whole cache, inherently
//! O(position)): the KV cache is allocated once per render at the render's bound (see
//! [`crate::stage1::render_positions`], capped at the context limit) and written in
//! place (no per-step `cat` of the history), attention reads the cache's un-expanded K/V views
//! directly (no per-step `repeat_kv` of every cached position, no transposed-key copy), and the
//! CFG step mask is a narrowed view of a per-segment mask (no per-step host build and upload).
//! The growing cache's per-step copies made a 3000-token segment quadratic (sc-19373).
//!
//! ## Reference semantics
//!
//! One render is one sequence: every segment's prompt block, its generated tokens and the `<EOA>`
//! that closed it, in order (the reference `raw_output`). Per segment, with the reference
//! `generate` arguments as defaults ([`DecodeConfig`]):
//!
//! 1. **Context.** If the whole sequence outgrows `context_limit − max_new_tokens − 1`, the "smart
//!    context" ([`shorten_context`]) drops the oldest `[start_of_segment]` blocks, falling back to
//!    the last tokens when fewer than three segments are left; the KV cache is then rebuilt from
//!    the shortened window. Otherwise only the tokens the cache has not seen are prefilled.
//! 2. **CFG** (Hugging Face `UnbatchedClassifierFreeGuidanceLogitsProcessor`, run here as one
//!    batch-of-2 forward): row 0 is the conditional stream; row 1 is the unconditional stream,
//!    which sees only the segment prompt's last token (`<xcodec>`) and what is generated after it —
//!    every earlier cache column is masked out of row 1 and its RoPE positions restart at 0. The
//!    scores are `scale · (log_softmax(cond) − log_softmax(uncond)) + log_softmax(uncond)`. A scale
//!    of exactly 1 is no guidance (the raw conditional logits, as `generate` skips the processor)
//!    and, like guidance off, runs batch-of-1.
//! 3. **Shaping and draw**: the repetition penalty (once per distinct id in the window + generated
//!    tokens, Hugging Face's CTRL form), the allow-list `[EOA] + [CODEC_OFFSET, STAGE1_ALLOW_MAX]`
//!    (with `<EOA>` also barred until `min_new_tokens` tokens are out), temperature, top-k, top-p and
//!    the inverse-CDF draw from the render's single seeded stream.
//! 4. **End**: a sampled `<EOA>` ends the segment; when the engine's budget ends it instead,
//!    [`Stage1Model::end_segment`] appends the forced `<EOA>`.

use std::cell::Cell;
use std::path::Path;

use candle_audio::candle_core::{DType, Device, DeviceLocation, Tensor};
use candle_audio::cuda_graph::{
    plan_cuda_graph_decode, resolve_cuda_graph_budget, CudaGraphGeometry, CudaGraphPlan,
    CudaGraphPlanRequest, CudaGraphPolicy,
};
use candle_audio::gen_core;
use candle_llm::core_llm;
use candle_llm::decode::{
    cuda_graphs_default_for, cuda_graphs_scope, GraphRunner, GraphState, StepModel, StepOutput,
    StepRequest,
};
use candle_llm::primitives::decode_cache::{CacheMemory, DecodeCache};
use candle_llm::primitives::kv_cache::{storage_address, KvCache, KvCacheKind, StaticKvCache};
use candle_llm::primitives::projection::QuantSpec;
use candle_llm::primitives::sampler::{
    logits_rows_host, sample_row_host, SamplingParams, SplitMix64,
};
use candle_llm::primitives::step_kv_cache::SendStaticStepKvCache;
use candle_llm::primitives::weights::Weights;
use candle_llm::{CausalLm, EncoderLoadOptions, LlamaProvider, ModelConfig};

use super::{SegmentStart, Stage1Model, Stage1Step};
use crate::config::Tier;
use crate::tokenizer::shorten_context;
use crate::tokens::{CODEC_OFFSET, EOA, STAGE1_ALLOW_MAX};

/// Additive-mask fill for a blocked attention column (candle-llm's batched-decode convention: a
/// large finite negative, representable in bf16, so a fully blocked row stays NaN-free).
const MASK_NEG: f32 = -1e30;
/// Query columns per prefill forward. Bounds the `[batch, 1, chunk, keys]` mask a long prefill
/// (a rebuilt 16k-token window) would otherwise materialise at once.
const PREFILL_CHUNK: usize = 512;

fn llm_err(what: &str) -> impl Fn(candle_llm::Error) -> gen_core::Error + '_ {
    move |e| gen_core::Error::Msg(format!("candle-audio-yue stage 1: {what}: {e}"))
}

fn llm_load_error(e: candle_llm::Error) -> gen_core::Error {
    match e {
        candle_llm::Error::Unsupported(m) => gen_core::Error::Unsupported(m),
        candle_llm::Error::Canceled => gen_core::Error::Canceled,
        other => gen_core::Error::backend(other),
    }
}

fn tensor_err(what: &str) -> impl Fn(candle_audio::candle_core::Error) -> gen_core::Error + '_ {
    move |e| gen_core::Error::Msg(format!("candle-audio-yue stage 1: {what}: {e}"))
}

/// Decoder layer residency policy for the YuE stage-1 7B Llama (`OPT-20`).
///
/// - [`LayerResidency::Resident`] keeps all 32 decoder layers on the compute device.
/// - [`LayerResidency::HostStreamed`] keeps all decoder layers (including packed GGML Q8/Q4
///   blocks) and the embedding table on `Device::Cpu` and streams `window` layers at a time onto
///   the compute device during every prefill/decode forward (both B=1 unguided and B=2 CFG).
///   Peak device weight residency drops to `trunk_device_bytes + window × layer_bytes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayerResidency {
    /// Every decoder layer stays resident on the compute device.
    #[default]
    Resident,
    /// Decoder layers stay on host RAM (`Device::Cpu`) and stream `window` layers at a time onto
    /// the compute device.
    HostStreamed {
        /// Number of decoder layers simultaneously staged on the compute device (`>= 1`).
        window: usize,
    },
}

impl LayerResidency {
    /// Default bounded-window streaming: one decoder layer staged on device at a time.
    pub const SINGLE_LAYER: Self = Self::HostStreamed { window: 1 };

    /// Construct a host-streamed residency policy, refusing `window == 0`.
    pub fn host_streamed(window: usize) -> gen_core::Result<Self> {
        if window == 0 {
            return Err(gen_core::Error::Unsupported(
                "candle-audio-yue stage 1: host-streamed layer window must be >= 1".into(),
            ));
        }
        Ok(Self::HostStreamed { window })
    }

    /// Active host-stream window (`None` when resident).
    pub const fn window(self) -> Option<usize> {
        match self {
            Self::Resident => None,
            Self::HostStreamed { window } => Some(window),
        }
    }

    /// `true` when layers stream from host memory instead of staying device-resident.
    pub const fn is_host_streamed(self) -> bool {
        matches!(self, Self::HostStreamed { .. })
    }
}

/// Weight residency accounting for the YuE stage-1 Llama decoder (`OPT-20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1WeightResidency {
    /// Trunk weights resident on the compute device (`embed_tokens` + `norm` + untied `lm_head`
    /// when resident; `norm` + untied `lm_head` when host-streamed).
    pub trunk_device_bytes: u64,
    /// Trunk weights kept in host RAM (`0` when resident; `embed_tokens` when host-streamed).
    pub trunk_host_bytes: u64,
    /// Total storage bytes across all decoder layers.
    pub all_layers_bytes: u64,
    /// Peak decoder-layer bytes simultaneously materialized on the compute device
    /// (`all_layers_bytes` when resident; `min(window, num_layers) × single_layer_bytes` when
    /// host-streamed).
    pub peak_window_layer_bytes: u64,
    /// Peak compute-device weight residency (`trunk_device_bytes + peak_window_layer_bytes`).
    pub peak_device_bytes: u64,
    /// Total host weight residency (`trunk_host_bytes + all_layers_bytes` when host-streamed; `0`
    /// when resident).
    pub host_bytes: u64,
    /// Active streaming window (`None` when resident).
    pub stream_window: Option<usize>,
    /// Number of decoder layers accounted for.
    pub num_layers: usize,
}

fn dense_bytes(elems: u64, dtype: DType) -> u64 {
    elems.saturating_mul(dtype.size_in_bytes() as u64)
}

fn projection_bytes(out_dim: usize, in_dim: usize, tier: Tier, dtype: DType) -> u64 {
    let elems = (out_dim as u64).saturating_mul(in_dim as u64);
    let quant = match tier {
        Tier::Bf16 => None,
        Tier::Q8 => Some(QuantSpec::q8()),
        Tier::Q4 => Some(QuantSpec::q4()),
    };
    match quant {
        None => dense_bytes(elems, dtype),
        Some(spec) => {
            let gd = spec.dtype_for_in_dim(in_dim);
            elems
                .div_ceil(gd.block_size() as u64)
                .saturating_mul(gd.type_size() as u64)
        }
    }
}

fn trunk_bytes_for_config(cfg: &ModelConfig, dtype: DType) -> (u64, u64, u64) {
    let h = u64::try_from(cfg.hidden_size).unwrap_or(0);
    let vocab = u64::try_from(cfg.vocab_size).unwrap_or(0);
    let embed_bytes = dense_bytes(vocab.saturating_mul(h), dtype);
    let norm_bytes = dense_bytes(h, dtype);
    let untied_head_bytes = if cfg.tie_word_embeddings {
        0
    } else {
        dense_bytes(vocab.saturating_mul(h), dtype)
    };
    (embed_bytes, norm_bytes, untied_head_bytes)
}

fn assemble_stage1_residency(
    embed_bytes: u64,
    norm_bytes: u64,
    untied_head_bytes: u64,
    all_layers_bytes: u64,
    num_layers: usize,
    residency: LayerResidency,
) -> gen_core::Result<Stage1WeightResidency> {
    match residency {
        LayerResidency::Resident => {
            let trunk_device_bytes = embed_bytes
                .saturating_add(norm_bytes)
                .saturating_add(untied_head_bytes);
            Ok(Stage1WeightResidency {
                trunk_device_bytes,
                trunk_host_bytes: 0,
                all_layers_bytes,
                peak_window_layer_bytes: all_layers_bytes,
                peak_device_bytes: trunk_device_bytes.saturating_add(all_layers_bytes),
                host_bytes: 0,
                stream_window: None,
                num_layers,
            })
        }
        LayerResidency::HostStreamed { window } => {
            if window == 0 {
                return Err(gen_core::Error::Unsupported(
                    "candle-audio-yue stage 1: host-streamed layer window must be >= 1".into(),
                ));
            }
            let trunk_device_bytes = norm_bytes.saturating_add(untied_head_bytes);
            let trunk_host_bytes = embed_bytes;
            let eff_window = window.min(num_layers);
            let peak_window_layer_bytes = if num_layers == 0 {
                0
            } else {
                let per_layer = all_layers_bytes.div_ceil(num_layers as u64);
                per_layer
                    .saturating_mul(eff_window as u64)
                    .min(all_layers_bytes)
            };
            Ok(Stage1WeightResidency {
                trunk_device_bytes,
                trunk_host_bytes,
                all_layers_bytes,
                peak_window_layer_bytes,
                peak_device_bytes: trunk_device_bytes.saturating_add(peak_window_layer_bytes),
                host_bytes: trunk_host_bytes.saturating_add(all_layers_bytes),
                stream_window: Some(window),
                num_layers,
            })
        }
    }
}

/// Weights-free weight-residency accounting for a Llama-family YuE stage-1 configuration (`OPT-20`).
///
/// Mirrors [`CausalLm::from_weights_host_streamed`]: under [`LayerResidency::HostStreamed`],
/// `embed_tokens` and all `num_layers` decoder layers stay host-resident (`Device::Cpu`), `norm`
/// and an untied `lm_head` stay on the compute device, and at most `min(window, num_layers)`
/// layers are staged onto the compute device simultaneously.
pub fn stage1_weight_residency_for_config(
    cfg: &ModelConfig,
    tier: Tier,
    device_dtype: DType,
    residency: LayerResidency,
) -> gen_core::Result<Stage1WeightResidency> {
    let h = usize::try_from(cfg.hidden_size).unwrap_or(0);
    let inter = usize::try_from(cfg.intermediate_size).unwrap_or(0);
    let head_dim = usize::try_from(cfg.head_dim).unwrap_or(0);
    let q_out = usize::try_from(cfg.num_heads)
        .unwrap_or(0)
        .saturating_mul(head_dim);
    let kv_out = usize::try_from(cfg.num_kv_heads)
        .unwrap_or(0)
        .saturating_mul(head_dim);
    let single_layer_bytes = dense_bytes((h as u64).saturating_mul(2), device_dtype)
        .saturating_add(projection_bytes(q_out, h, tier, device_dtype))
        .saturating_add(projection_bytes(kv_out, h, tier, device_dtype))
        .saturating_add(projection_bytes(kv_out, h, tier, device_dtype))
        .saturating_add(projection_bytes(h, q_out, tier, device_dtype))
        .saturating_add(projection_bytes(inter, h, tier, device_dtype))
        .saturating_add(projection_bytes(inter, h, tier, device_dtype))
        .saturating_add(projection_bytes(h, inter, tier, device_dtype));
    let all_layers_bytes = single_layer_bytes.saturating_mul(cfg.num_layers as u64);
    let (embed_bytes, norm_bytes, untied_head_bytes) = trunk_bytes_for_config(cfg, device_dtype);
    assemble_stage1_residency(
        embed_bytes,
        norm_bytes,
        untied_head_bytes,
        all_layers_bytes,
        cfg.num_layers,
        residency,
    )
}

/// Synchronizes the actual load device on failure or unwind after any partially constructed model
/// tensors have dropped, without masking the primary load error.
struct LoadFailureFence<F: FnOnce() -> candle_audio::candle_core::Result<()>> {
    fence: Option<F>,
}

impl<F: FnOnce() -> candle_audio::candle_core::Result<()>> LoadFailureFence<F> {
    fn new(fence: F) -> Self {
        Self { fence: Some(fence) }
    }

    fn disarm(&mut self) {
        self.fence = None;
    }
}

impl<F: FnOnce() -> candle_audio::candle_core::Result<()>> Drop for LoadFailureFence<F> {
    fn drop(&mut self) {
        if let Some(fence) = self.fence.take() {
            if let Err(error) = fence() {
                eprintln!(
                    "candle-audio-yue stage 1 partial-load synchronization failed; original load \
                     error preserved: {error}"
                );
            }
        }
    }
}

fn is_frozen_qwen38_config(config: &candle_audio::serde_json::Value) -> bool {
    use candle_audio::serde_json::Value;

    let text = config.get("text_config").and_then(Value::as_object);
    config.get("model_type").and_then(Value::as_str) == Some("qwen3_5")
        && config
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|architectures| {
                architectures.iter().any(|architecture| {
                    architecture.as_str() == Some("Qwen3_5ForConditionalGeneration")
                })
            })
        && text.is_some_and(|text| {
            text.get("model_type").and_then(Value::as_str) == Some("qwen3_5_text")
                && text.get("hidden_size").and_then(Value::as_u64) == Some(5120)
                && text.get("num_hidden_layers").and_then(Value::as_u64) == Some(64)
                && text.get("vocab_size").and_then(Value::as_u64) == Some(248_320)
                && text.get("mtp_num_hidden_layers").and_then(Value::as_u64) == Some(1)
        })
}

fn requires_accelerator(source: &Path) -> bool {
    use candle_audio::serde_json::Value;

    let path = source.join("config.json");
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(config) = candle_audio::serde_json::from_str::<Value>(&text) else {
        return false;
    };
    config.get("model_type").and_then(Value::as_str) == Some("prism_hadamard_qwen35")
        || is_frozen_qwen38_config(&config)
}

fn ensure_supported_device(source: &Path, device: &Device) -> core_llm::Result<()> {
    if device.is_cpu() && requires_accelerator(source) {
        return Err(core_llm::Error::Load(
            "Qwen3.8 and Prism/Bonsai require an accelerator; Candle CPU inference is unsupported"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Per-thread operational load budget override for parallel unit tests (mirrors
    /// `candle_llm::provider::admission::LOAD_BUDGET` so tests do not race on the process-wide
    /// `SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES` env var).
    static LOAD_BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn with_load_budget<R>(budget: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_BUDGET.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(LOAD_BUDGET.with(|b| b.replace(Some(budget))));
    f()
}

fn load_memory_budget() -> core_llm::Result<Option<u64>> {
    #[cfg(test)]
    if let Some(budget) = LOAD_BUDGET.with(std::cell::Cell::get) {
        return Ok(Some(budget));
    }
    core_llm::operational_memory_override()
}

fn host_load_budget(cuda: bool, budget: Option<u64>) -> Option<u64> {
    (!cuda).then_some(budget).flatten()
}

#[cfg(any(feature = "cuda", test))]
fn cuda_usable_memory_bytes(
    driver_free: u64,
    device_total: u64,
    pool_usage: Option<(u64, u64)>,
) -> Option<u64> {
    if driver_free > device_total {
        return None;
    }
    let Some((reserved, used)) = pool_usage else {
        return Some(driver_free);
    };
    if used > reserved || reserved > device_total {
        return None;
    }
    let free_plus_reserved = driver_free.checked_add(reserved)?;
    if free_plus_reserved > device_total {
        return None;
    }
    free_plus_reserved.checked_sub(used)
}

#[cfg(feature = "cuda")]
fn cuda_pool_usage(
    context: &candle_audio::candle_core::cuda_backend::cudarc::driver::CudaContext,
) -> Option<(u64, u64)> {
    use candle_audio::candle_core::cuda_backend::cudarc::driver::{result, sys};

    context.bind_to_thread().ok()?;
    // SAFETY: the live context is bound to this thread, `cu_device` belongs to it, `get_mem_pool`
    // returns its live current pool, and both output pointers have the u64 type required by these
    // two CUDA attributes.
    unsafe {
        let pool = result::device::get_mem_pool(context.cu_device()).ok()?;
        let mut reserved = 0_u64;
        result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            (&mut reserved as *mut u64).cast(),
        )
        .ok()?;
        let mut used = 0_u64;
        result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            (&mut used as *mut u64).cast(),
        )
        .ok()?;
        Some((reserved, used))
    }
}

fn available_device_memory_bytes(device: &Device, budget: Option<u64>) -> core_llm::Result<u64> {
    let capacity = if device.is_cuda() {
        #[cfg(feature = "cuda")]
        {
            device
                .synchronize()
                .map_err(|e| core_llm::Error::Load(format!("CUDA sync before admission: {e}")))?;
            device.as_cuda_device().ok().and_then(|d| {
                let stream = d.cuda_stream();
                let context = stream.context();
                context.bind_to_thread().ok()?;
                let (free, total) = context.mem_get_info().ok()?;
                let pool_usage = if context.has_async_alloc() {
                    Some(cuda_pool_usage(context)?)
                } else {
                    None
                };
                cuda_usable_memory_bytes(free as u64, total as u64, pool_usage)
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    } else {
        core_llm::available_host_memory_bytes()
    };
    core_llm::effective_memory_budget(capacity, budget)
}

fn admit_stage1_residency_with_budgets(
    residency: Stage1WeightResidency,
    is_cuda: bool,
    host_available: u64,
    device_available: u64,
) -> core_llm::Result<()> {
    let (host_required, device_required) = if is_cuda {
        (residency.host_bytes, residency.peak_device_bytes)
    } else {
        // CPU and Metal share one unified host-memory domain: both host-resident layers/embeddings
        // and device-resident trunk/window tensors allocate from it.
        (
            residency
                .host_bytes
                .saturating_add(residency.peak_device_bytes),
            residency.peak_device_bytes,
        )
    };
    core_llm::admit_load_memory(host_required, host_available)?;
    core_llm::admit_load_memory(device_required, device_available)?;
    Ok(())
}

fn admit_stage1_load_memory(
    residency: Stage1WeightResidency,
    device: &Device,
) -> core_llm::Result<()> {
    let budget = load_memory_budget()?;
    let host_available = core_llm::effective_memory_budget(
        core_llm::available_host_memory_bytes(),
        host_load_budget(device.is_cuda(), budget),
    )?;
    let device_available = available_device_memory_bytes(device, budget)?;
    admit_stage1_residency_with_budgets(
        residency,
        device.is_cuda(),
        host_available,
        device_available,
    )
}

fn ensure_cpu_stack_for_host_streaming(location: DeviceLocation) -> gen_core::Result<()> {
    if !matches!(location, DeviceLocation::Cpu) {
        return Err(gen_core::Error::Unsupported(format!(
            "candle-audio-yue stage 1: with_host_streaming requires a CPU-loaded stack (current \
             device is {location:?}); load via Stage1Lm::load_with_residency or \
             Stage1Lm::load_with_residency_on_device instead"
        )));
    }
    Ok(())
}

/// The per-segment decode state.
struct Segment {
    /// CFG scale; `None` = no guidance.
    scale: Option<f32>,
    params: SamplingParams,
    min_new_tokens: usize,
    generated: usize,
    /// `<EOA>` was sampled (the segment is over).
    ended: bool,
    /// Last-position logits of the most recent forward, `[batch, vocab]`, not yet sampled from.
    logits: Option<Tensor>,
}

/// [`StepModel`] adapter driving `B=1` [`CausalLm`] decode over a `Send` [`SendStaticStepKvCache`]
/// through `candle-llm`'s [`GraphRunner`].
pub(crate) struct Stage1B1GraphModel<'a>(pub(crate) &'a CausalLm);

impl StepModel for Stage1B1GraphModel<'_> {
    type Cache = SendStaticStepKvCache;

    fn new_cache(&self) -> SendStaticStepKvCache {
        let cache = self
            .0
            .new_static_cache(1)
            .expect("minimum stage-1 B=1 static cache");
        SendStaticStepKvCache::try_new(cache).expect("static cache is non-paged")
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.0.graph_support()
    }

    fn device(&self) -> &Device {
        self.0.device()
    }

    fn vocab_size(&self) -> usize {
        usize::try_from(self.0.config().vocab_size).unwrap_or(0)
    }

    fn forward_step(
        &self,
        cache: &mut SendStaticStepKvCache,
        request: StepRequest<'_>,
    ) -> candle_llm::error::Result<StepOutput> {
        cache.with_step_mut(|inner| self.0.forward_step(inner, request))
    }
}

/// Batched `B=2` CFG [`DecodeCache`] for YuE stage-1 CUDA-graph AR decode (`OPT-19`, `SW-7446`),
/// pairing one `B=1` conditional [`SendStaticStepKvCache`] (`pos`) with one `B=1` unconditional
/// [`SendStaticStepKvCache`] (`neg`, reset at each segment boundary to attend only
/// `window[uncond_start..]`) plus a fixed-address `[2]` `f32` device RoPE-position pair staged
/// outside capture.
pub(crate) struct Stage1CfgGraphCache {
    pub(crate) pos: SendStaticStepKvCache,
    pub(crate) neg: SendStaticStepKvCache,
    pub(crate) cfg_rope_pos: Tensor,
    staged_cfg_rope: Cell<Option<(i32, i32)>>,
}

impl Stage1CfgGraphCache {
    pub(crate) fn new(
        pos: SendStaticStepKvCache,
        neg: SendStaticStepKvCache,
        device: &Device,
    ) -> candle_llm::error::Result<Self> {
        Ok(Self {
            pos,
            neg,
            cfg_rope_pos: Tensor::zeros(2, DType::F32, device)?,
            staged_cfg_rope: Cell::new(None),
        })
    }
}

impl DecodeCache for Stage1CfgGraphCache {
    fn len(&self) -> i32 {
        self.pos.len()
    }

    fn rollback_to(&mut self, n: i32) -> candle_llm::error::Result<()> {
        let pos_len = self.pos.len();
        if n < 0 || n > pos_len {
            return Err(candle_llm::error::Error::Msg(format!(
                "Stage1CfgGraphCache: cannot roll back positive cache to {n} from {pos_len}"
            )));
        }
        let delta = pos_len - n;
        let neg_len = self.neg.len();
        let neg_target = neg_len - delta;
        if neg_target < 0 {
            return Err(candle_llm::error::Error::Msg(format!(
                "Stage1CfgGraphCache: cannot roll back negative cache by {delta} from {neg_len}"
            )));
        }
        self.pos.rollback_to(n)?;
        self.neg.rollback_to(neg_target)?;
        Ok(())
    }

    fn reset(&mut self) {
        DecodeCache::reset(&mut self.pos);
        DecodeCache::reset(&mut self.neg);
        self.staged_cfg_rope.set(None);
    }

    fn memory(&self) -> CacheMemory {
        let pm = self.pos.memory();
        let nm = self.neg.memory();
        CacheMemory {
            live_bytes: pm
                .live_bytes
                .saturating_add(nm.live_bytes)
                .saturating_add(8),
            checkpoint_bytes: pm.checkpoint_bytes.saturating_add(nm.checkpoint_bytes),
        }
    }

    fn kv_kind(&self) -> KvCacheKind {
        KvCacheKind::Static
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.pos.graph_support()?;
        self.neg.graph_support()
    }

    fn stage_positions(&mut self) -> candle_llm::error::Result<()> {
        if candle_llm::decode::graph::capturing() {
            return Ok(());
        }
        let pos_len = self.pos.len();
        let neg_len = self.neg.len();
        self.pos.stage_positions()?;
        self.neg.stage_positions()?;
        if self.staged_cfg_rope.get() != Some((pos_len, neg_len)) {
            self.staged_cfg_rope.set(None);
            let pair = Tensor::from_vec(
                vec![pos_len as f32, neg_len as f32],
                2,
                self.cfg_rope_pos.device(),
            )?;
            self.cfg_rope_pos.slice_set(&pair, 0, 0)?;
            self.staged_cfg_rope.set(Some((pos_len, neg_len)));
        }
        Ok(())
    }

    fn replay_advance(&mut self, n: usize) -> candle_llm::error::Result<()> {
        if let Some(cap) = self.pos.kv_capacity() {
            if self.pos.len() as usize + n > cap {
                return Err(candle_llm::error::Error::KvCapacityExceeded {
                    requested: self.pos.len() as usize + n,
                    capacity: cap,
                });
            }
        }
        if let Some(cap) = self.neg.kv_capacity() {
            if self.neg.len() as usize + n > cap {
                return Err(candle_llm::error::Error::KvCapacityExceeded {
                    requested: self.neg.len() as usize + n,
                    capacity: cap,
                });
            }
        }
        self.pos.replay_advance(n)?;
        self.neg.replay_advance(n)?;
        Ok(())
    }

    fn graph_identity(&self) -> usize {
        let mut id = self as *const Self as usize;
        id = id.rotate_left(7) ^ self.pos.graph_identity();
        id = id.rotate_left(7) ^ self.neg.graph_identity();
        if let Ok(addr) = storage_address(&self.cfg_rope_pos) {
            id = id.rotate_left(7) ^ addr;
        }
        id
    }
}

/// [`StepModel`] adapter driving batched `B=2` CFG [`CausalLm::decode_logits_cfg_device_step`]
/// through `candle-llm`'s [`GraphRunner`].
pub(crate) struct Stage1CfgGraphModel<'a>(pub(crate) &'a CausalLm);

impl StepModel for Stage1CfgGraphModel<'_> {
    type Cache = Stage1CfgGraphCache;

    fn new_cache(&self) -> Stage1CfgGraphCache {
        let pos = SendStaticStepKvCache::try_new(
            self.0
                .new_static_cache(1)
                .expect("minimum stage-1 positive static cache"),
        )
        .expect("static cache is non-paged");
        let neg = SendStaticStepKvCache::try_new(
            self.0
                .new_static_cache(1)
                .expect("minimum stage-1 negative static cache"),
        )
        .expect("static cache is non-paged");
        Stage1CfgGraphCache::new(pos, neg, self.0.device()).expect("stage-1 CFG device positions")
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.0.graph_support()
    }

    fn device(&self) -> &Device {
        self.0.device()
    }

    fn vocab_size(&self) -> usize {
        usize::try_from(self.0.config().vocab_size).unwrap_or(0)
    }

    fn forward_step(
        &self,
        cache: &mut Stage1CfgGraphCache,
        request: StepRequest<'_>,
    ) -> candle_llm::error::Result<StepOutput> {
        if request.len()? != 1 {
            return Err(candle_llm::error::Error::Msg(format!(
                "Stage1CfgGraphModel expects 1 token per step, got {}",
                request.len()?
            )));
        }
        cache.stage_positions()?;
        let ids = request.tokens.ids(self.0.device())?.repeat((2, 1))?;
        let cfg_rope_pos = &cache.cfg_rope_pos;
        let Stage1CfgGraphCache { pos, neg, .. } = cache;
        let logits = pos.with_step_mut(|pos_step| {
            neg.with_step_mut(|neg_step| {
                self.0
                    .decode_logits_cfg_device_step(&ids, pos_step, neg_step, cfg_rope_pos)
            })
        })?;
        Ok(StepOutput {
            logits,
            hidden: None,
        })
    }
}

fn effective_cuda_graph_budget(
    device: &Device,
    explicit: Option<u64>,
    pending_kv_bytes: u64,
) -> Option<u64> {
    if explicit.is_some() {
        return explicit;
    }
    let override_bytes = load_memory_budget().ok().flatten();
    #[cfg(feature = "cuda")]
    let live_free = if device.is_cuda() {
        device.as_cuda_device().ok().and_then(|d| {
            let stream = d.cuda_stream();
            let context = stream.context();
            context.bind_to_thread().ok()?;
            let (free, _total) = context.mem_get_info().ok()?;
            Some(free as u64)
        })
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let live_free: Option<u64> = {
        let _ = device;
        None
    };
    resolve_cuda_graph_budget(explicit, override_bytes, live_free, pending_kv_bytes)
}

/// The candle-llm driven stage 1 (see the module docs).
pub struct Stage1Lm {
    model: Box<CausalLm>,
    /// Positions the model's context holds (`max_position_embeddings`).
    context_limit: usize,
    vocab: usize,
    rng: SplitMix64,
    /// The render's whole sequence (the reference `raw_output`).
    history: Vec<u32>,
    /// The sequence the KV cache represents: `history`, or its smart-context shortening. The cache
    /// holds `window[..cache.offset()]`; the rest is fed on the next forward.
    window: Vec<u32>,
    /// `window` as the sampler's `i32` ids — the repetition-penalty window (the sampler penalises
    /// each distinct id once). Kept in step with `window` so no step rebuilds it.
    penalty_window: Vec<i32>,
    /// Preallocated for [`Self::capacity`] positions and reused across the render's segments; a
    /// smart-context rebuild only rewinds it. Reallocated only when the row count or the
    /// capacity changes.
    cache: Option<StaticKvCache>,
    /// E11 droppable-rung CUDA-graph policy (`OPT-19`, `SW-7446`).
    cuda_graphs: CudaGraphPolicy,
    /// Optional explicit VRAM headroom override for droppable-rung graph planning (tests /
    /// admission).
    cuda_graph_budget_bytes: Option<u64>,
    /// Most recent E11 CUDA-graph plan settled for the open segment.
    last_graph_plan: Option<CudaGraphPlan>,
    /// Device-positions `B=1` KV cache used ONLY when CUDA-graph AR decode is engaged.
    graph_b1_cache: Option<SendStaticStepKvCache>,
    /// Device-positions `B=2` CFG KV caches used ONLY when CUDA-graph AR decode is engaged.
    graph_cfg_cache: Option<Stage1CfgGraphCache>,
    /// Persistent `candle-llm` `GraphRunner` state (`None` whenever CUDA graphs are skipped -> 0
    /// workspace bytes).
    graph_state: Option<GraphState>,
    /// The render's KV capacity: `min(max_positions, context_limit)` from
    /// [`Stage1Model::begin_render`]. The window never outgrows it — the whole sequence stays
    /// within the engine's render bound, a shortened window is shorter than the sequence, and the
    /// smart context keeps every window within `context_limit − max_new_tokens − 1` before a
    /// segment's budget — and [`Stage1Model::begin_segment`] refuses a segment that could.
    capacity: usize,
    /// Rows in `cache` (1 without guidance, 2 with).
    batch: usize,
    /// First cache column the unconditional row attends (the segment prompt's last token).
    uncond_start: usize,
    /// The CFG decode step's additive mask for the open segment, `[2, 1, 1, capacity]` in the
    /// compute dtype: row 0 attends every column, row 1 only columns `>= uncond_start`. A step
    /// attends a narrowed view of it, so no step builds or uploads a mask.
    step_mask: Option<Tensor>,
    allowed: Vec<bool>,
    allowed_no_eoa: Vec<bool>,
    segment: Option<Segment>,
    /// Test hook: the scores each segment's first draw shapes (CFG-mixed log-probabilities, or the
    /// raw conditional logits), before the penalty and the masks.
    #[cfg(test)]
    pub(crate) first_scores: Vec<Vec<f32>>,
    /// Test hook (CUDA proof): when enabled, record every decode step's pre-sampler scores.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) record_step_scores: bool,
    /// Test hook (CUDA proof): every decode step's pre-sampler scores when `record_step_scores`.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) step_scores: Vec<Vec<f32>>,
    /// Test hook: attention masks built on the host (per prefill chunk and per segment step mask;
    /// never per decode step).
    #[cfg(test)]
    pub(crate) host_mask_builds: usize,
}

impl std::fmt::Debug for Stage1Lm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stage1Lm")
            .field("context_limit", &self.context_limit)
            .field("vocab", &self.vocab)
            .field("history", &self.history.len())
            .finish_non_exhaustive()
    }
}

impl Stage1Lm {
    /// Load the stage-1 LM from `root` — a snapshot directory, or a tiered repo root whose
    /// `bf16/` / `q8/` / `q4/` directory the tier picks — through [`LlamaProvider::load`]
    /// — the shared `LoadSpec` path: memory admission, device selection, and a prepared q8/q4
    /// snapshot's stored GGML blocks. `tier` asserts Q8/Q4 (quantizing a dense snapshot on load,
    /// refusing a snapshot stored at a different tier); `None` loads whatever tier is staged.
    pub fn load(root: &std::path::Path, tier: Option<Tier>) -> gen_core::Result<Self> {
        Self::load_with_cancel(root, tier, candle_llm::core_llm::active_load_cancel())
    }

    /// Cooperative-cancel counterpart to [`Self::load`], threading `cancel` straight into
    /// `candle-llm`'s `LoadSpec` so an in-flight cancel aborts before or during weight reads.
    pub fn load_with_cancel(
        root: &std::path::Path,
        tier: Option<Tier>,
        cancel: Option<gen_core::CancelFlag>,
    ) -> gen_core::Result<Self> {
        Self::load_with_cancel_and_policy(root, tier, cancel, CudaGraphPolicy::Auto)
    }

    /// [`Self::load`] with an explicit E11 droppable-rung [`CudaGraphPolicy`] (`OPT-19`).
    pub fn load_with_policy(
        root: &std::path::Path,
        tier: Option<Tier>,
        cuda_graphs: CudaGraphPolicy,
    ) -> gen_core::Result<Self> {
        Self::load_with_cancel_and_policy(
            root,
            tier,
            candle_llm::core_llm::active_load_cancel(),
            cuda_graphs,
        )
    }

    /// Cooperative-cancel counterpart to [`Self::load_with_policy`], passing `cuda_graphs` into
    /// `candle-llm`'s `LoadSpec` so disabled loads stay on the legacy stream with zero param-cache
    /// reservation.
    pub fn load_with_cancel_and_policy(
        root: &std::path::Path,
        tier: Option<Tier>,
        cancel: Option<gen_core::CancelFlag>,
        cuda_graphs: CudaGraphPolicy,
    ) -> gen_core::Result<Self> {
        if let Some(flag) = &cancel {
            flag.check()?;
        }
        let (dir, _stored) = crate::snapshot::resolve_tier_dir(root, tier, "stage-1")?;
        let spec = crate::snapshot::lm_load_spec_with_options(
            &dir,
            tier,
            cancel,
            if cuda_graphs.is_disabled() {
                Some(false)
            } else {
                None
            },
        );
        let provider = LlamaProvider::load(&spec).map_err(crate::snapshot::lm_load_error)?;
        let model = provider.into_causal_lm().ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "candle-audio-yue stage 1: {} is not a Llama-family checkpoint",
                dir.display()
            ))
        })?;
        Ok(Self::from_model(model)?.with_cuda_graphs(cuda_graphs))
    }

    /// Load the stage-1 LM under an explicit [`LayerResidency`] policy (`OPT-20`).
    ///
    /// - [`LayerResidency::Resident`] delegates to [`Self::load`].
    /// - [`LayerResidency::HostStreamed`] loads all decoder layers and embeddings onto
    ///   `Device::Cpu` (preserving packed GGML `QTensor` blocks for Q8/Q4) and configures
    ///   [`CausalLm::from_weights_host_streamed`] targeting the default compute device so at most
    ///   `window` layers are materialized on device at once.
    pub fn load_with_residency(
        root: &std::path::Path,
        tier: Option<Tier>,
        residency: LayerResidency,
    ) -> gen_core::Result<Self> {
        Self::load_with_residency_cancel(
            root,
            tier,
            residency,
            candle_llm::core_llm::active_load_cancel(),
        )
    }

    /// Load the stage-1 LM under an explicit [`LayerResidency`] (`OPT-20`) and E11 droppable-rung
    /// [`CudaGraphPolicy`] (`OPT-19`). Host-streamed residency always forces
    /// [`CudaGraphPolicy::Disabled`].
    pub fn load_with_residency_and_policy(
        root: &std::path::Path,
        tier: Option<Tier>,
        residency: LayerResidency,
        cuda_graphs: CudaGraphPolicy,
    ) -> gen_core::Result<Self> {
        Self::load_with_residency_cancel_and_policy(
            root,
            tier,
            residency,
            candle_llm::core_llm::active_load_cancel(),
            cuda_graphs,
        )
    }

    /// Cooperative-cancel counterpart to [`Self::load_with_residency`].
    pub fn load_with_residency_cancel(
        root: &std::path::Path,
        tier: Option<Tier>,
        residency: LayerResidency,
        cancel: Option<gen_core::CancelFlag>,
    ) -> gen_core::Result<Self> {
        Self::load_with_residency_cancel_and_policy(
            root,
            tier,
            residency,
            cancel,
            CudaGraphPolicy::Auto,
        )
    }

    /// Cooperative-cancel counterpart to [`Self::load_with_residency_and_policy`].
    pub fn load_with_residency_cancel_and_policy(
        root: &std::path::Path,
        tier: Option<Tier>,
        residency: LayerResidency,
        cancel: Option<gen_core::CancelFlag>,
        cuda_graphs: CudaGraphPolicy,
    ) -> gen_core::Result<Self> {
        match residency {
            LayerResidency::Resident => {
                Self::load_with_cancel_and_policy(root, tier, cancel, cuda_graphs)
            }
            LayerResidency::HostStreamed { .. } => {
                // Optimized composition (`HostStreamed`) excludes droppable CUDA graphs: open the
                // legacy CUDA stream with zero graph workspace/param-cache overhead.
                let _no_graphs = cuda_graphs_scope(Some(false));
                let device = candle_llm::select_device().map_err(llm_load_error)?;
                Ok(
                    Self::load_with_residency_on_device(root, tier, residency, &device, cancel)?
                        .with_cuda_graphs(CudaGraphPolicy::Disabled),
                )
            }
        }
    }

    /// Load the stage-1 LM under `residency` targeting an explicit compute `device`.
    ///
    /// Validates device support, prices host/device weight residency from `config.json` via
    /// [`stage1_weight_residency_for_config`], and enforces [`core_llm::admit_load_memory`]
    /// against effective host and device memory budgets before opening any safetensors weights.
    /// Wraps weight materialization in a [`LoadFailureFence`] so partial allocations are
    /// synchronized on failure.
    pub fn load_with_residency_on_device(
        root: &std::path::Path,
        tier: Option<Tier>,
        residency: LayerResidency,
        device: &Device,
        cancel: Option<gen_core::CancelFlag>,
    ) -> gen_core::Result<Self> {
        if let LayerResidency::HostStreamed { window: 0 } = residency {
            return Err(gen_core::Error::Unsupported(
                "candle-audio-yue stage 1: host-streamed layer window must be >= 1".into(),
            ));
        }
        if let Some(flag) = &cancel {
            flag.check()?;
        }
        ensure_supported_device(root, device).map_err(crate::snapshot::lm_load_error)?;
        let (dir, _stored) = crate::snapshot::resolve_tier_dir(root, tier, "stage-1")?;
        ensure_supported_device(&dir, device).map_err(crate::snapshot::lm_load_error)?;
        let cfg = ModelConfig::from_dir(&dir).map_err(llm_load_error)?;
        if residency.is_host_streamed() && cfg.moe.is_some() {
            return Err(gen_core::Error::Unsupported(
                "candle-audio-yue stage 1: host-streamed layer residency is not supported for \
                 Mixture-of-Experts models"
                    .into(),
            ));
        }
        let quant = match tier {
            Some(Tier::Q8) => Some(QuantSpec::q8()),
            Some(Tier::Q4) => Some(QuantSpec::q4()),
            Some(Tier::Bf16) | None => cfg.quantization,
        };
        let effective_tier = match quant.map(|q| q.bits()) {
            None => Tier::Bf16,
            Some(8) => Tier::Q8,
            Some(_) => Tier::Q4,
        };
        let dtype = candle_llm::compute_dtype(device);
        let weight_residency =
            stage1_weight_residency_for_config(&cfg, effective_tier, dtype, residency)?;
        admit_stage1_load_memory(weight_residency, device)
            .map_err(crate::snapshot::lm_load_error)?;

        let fence_device = device.clone();
        let mut failed_load_fence = LoadFailureFence::new(move || fence_device.synchronize());
        let weights = Weights::from_dir_with_cancel(&dir, &Device::Cpu, cancel.as_ref())
            .map_err(llm_load_error)?;
        let model = match residency {
            LayerResidency::Resident => {
                CausalLm::from_weights_on_device_dtype(&weights, "", cfg, quant, dtype, device)
                    .map_err(llm_load_error)?
            }
            LayerResidency::HostStreamed { window } => CausalLm::from_weights_host_streamed(
                &weights,
                "",
                cfg,
                quant,
                dtype,
                device,
                window,
                &EncoderLoadOptions::full(),
            )
            .map_err(llm_load_error)?,
        };
        let stage1 = Self::from_model(model)?;
        failed_load_fence.disarm();
        Ok(stage1)
    }

    /// Drive an already-built decoder (e.g. on an explicitly chosen device).
    pub fn from_model(model: CausalLm) -> gen_core::Result<Self> {
        let model = Box::new(model);
        let cfg = model.config();
        let vocab = usize::try_from(cfg.vocab_size).unwrap_or(0);
        let context_limit = usize::try_from(cfg.max_position_embeddings).unwrap_or(0);
        if vocab <= STAGE1_ALLOW_MAX as usize {
            return Err(gen_core::Error::Msg(format!(
                "candle-audio-yue stage 1: vocabulary of {vocab} does not reach the stage-1 \
                 allow-list (ids up to {STAGE1_ALLOW_MAX}); not a YuE stage-1 checkpoint"
            )));
        }
        let mut allowed = vec![false; vocab];
        allowed[EOA as usize] = true;
        for slot in &mut allowed[CODEC_OFFSET as usize..=STAGE1_ALLOW_MAX as usize] {
            *slot = true;
        }
        let mut allowed_no_eoa = allowed.clone();
        allowed_no_eoa[EOA as usize] = false;
        let cuda_graphs = if model.host_stream_window().is_some() {
            CudaGraphPolicy::Disabled
        } else {
            CudaGraphPolicy::Auto
        };
        Ok(Self {
            model,
            context_limit,
            vocab,
            rng: SplitMix64::new(0),
            history: Vec::new(),
            window: Vec::new(),
            penalty_window: Vec::new(),
            cache: None,
            cuda_graphs,
            cuda_graph_budget_bytes: None,
            last_graph_plan: None,
            graph_b1_cache: None,
            graph_cfg_cache: None,
            graph_state: None,
            capacity: 0,
            batch: 1,
            uncond_start: 0,
            step_mask: None,
            allowed,
            allowed_no_eoa,
            segment: None,
            #[cfg(test)]
            first_scores: Vec::new(),
            #[cfg(all(test, feature = "cuda"))]
            record_step_scores: false,
            #[cfg(all(test, feature = "cuda"))]
            step_scores: Vec::new(),
            #[cfg(test)]
            host_mask_builds: 0,
        })
    }

    /// Override the context the smart-context rule budgets against (default: the checkpoint's
    /// `max_position_embeddings`, 16 384 for YuE).
    pub fn with_context_limit(mut self, positions: usize) -> Self {
        self.context_limit = positions;
        self
    }

    /// Transition a CPU-loaded stage-1 decoder into host-streamed layer residency targeting
    /// `device` (`OPT-20`).
    ///
    /// Refused with [`gen_core::Error::Unsupported`] unless the decoder's stack is currently
    /// loaded on `Device::Cpu`, because [`CausalLm::prepare_host_streamed`] requires an already
    /// host-resident layer stack and embedding table and does not migrate GPU-resident weights
    /// back to host memory. Use [`Self::load_with_residency`] or
    /// [`Self::load_with_residency_on_device`] to load directly into host-streamed mode.
    pub fn with_host_streaming_on_device(
        mut self,
        device: &Device,
        window: usize,
    ) -> gen_core::Result<Self> {
        let _ = LayerResidency::host_streamed(window)?;
        ensure_cpu_stack_for_host_streaming(self.model.device().location())?;
        self.model
            .prepare_host_streamed(device, window)
            .map_err(llm_err("host streaming"))?;
        self.cuda_graphs = CudaGraphPolicy::Disabled;
        self.clear_cuda_graph_state();
        Ok(self)
    }

    /// Transition a CPU-loaded stage-1 decoder into host-streamed layer residency targeting its
    /// current compute device (`Device::Cpu`) (`OPT-20`).
    ///
    /// Refused with [`gen_core::Error::Unsupported`] when `!self.model.device().is_cpu()`; use
    /// [`Self::with_host_streaming_on_device`] for a CPU-loaded model targeting an accelerator, or
    /// [`Self::load_with_residency`] / [`Self::load_with_residency_on_device`] to load directly
    /// into host-streamed mode.
    pub fn with_host_streaming(self, window: usize) -> gen_core::Result<Self> {
        let device = self.model.device().clone();
        self.with_host_streaming_on_device(&device, window)
    }

    /// Update the active host-streaming window size on a host-streamed stage-1 decoder.
    pub fn set_host_stream_window(&mut self, window: usize) -> gen_core::Result<()> {
        let _ = LayerResidency::host_streamed(window)?;
        if self.model.host_stream_window().is_none() {
            return Err(gen_core::Error::Unsupported(
                "candle-audio-yue stage 1: cannot set host-stream window on a resident stack"
                    .into(),
            ));
        }
        self.model.set_host_stream_window(window);
        Ok(())
    }

    /// Active layer residency policy of the underlying [`CausalLm`].
    pub fn residency(&self) -> LayerResidency {
        match self.model.host_stream_window() {
            Some(window) => LayerResidency::HostStreamed { window },
            None => LayerResidency::Resident,
        }
    }

    /// Active host-stream window (`None` when all layers are device-resident).
    pub fn stream_window(&self) -> Option<usize> {
        self.model.host_stream_window()
    }

    /// Configure the E11 droppable-rung [`CudaGraphPolicy`] (`OPT-19`, `SW-7446`).
    pub fn with_cuda_graphs(mut self, policy: CudaGraphPolicy) -> Self {
        self.set_cuda_graphs(policy);
        self
    }

    /// Update the E11 droppable-rung [`CudaGraphPolicy`], dropping any captured graphs when
    /// disabled.
    pub fn set_cuda_graphs(&mut self, policy: CudaGraphPolicy) {
        self.cuda_graphs = policy;
        if policy.is_disabled() {
            self.clear_cuda_graph_state();
        }
    }

    /// Active E11 droppable-rung [`CudaGraphPolicy`].
    pub fn cuda_graphs(&self) -> CudaGraphPolicy {
        self.cuda_graphs
    }

    /// Override the VRAM headroom budget used by [`Self::cuda_graph_plan_for`] (tests / admission).
    pub fn with_cuda_graph_budget(mut self, budget_bytes: Option<u64>) -> Self {
        self.cuda_graph_budget_bytes = budget_bytes;
        self
    }

    /// Geometry of one YuE stage-1 AR decode session for E11 CUDA-graph workspace pricing.
    pub fn cuda_graph_geometry(&self, capacity: usize, batch: usize) -> CudaGraphGeometry {
        let cfg = self.model.config();
        CudaGraphGeometry {
            num_layers: cfg.num_layers,
            hidden_size: u64::try_from(cfg.hidden_size).unwrap_or(0),
            intermediate_size: u64::try_from(cfg.intermediate_size).unwrap_or(0),
            query_heads: u64::try_from(cfg.num_heads).unwrap_or(0),
            head_dim: u64::try_from(cfg.head_dim).unwrap_or(0),
            vocab_size: u64::try_from(cfg.vocab_size).unwrap_or(0),
            staged_vocab_size: u64::try_from(cfg.vocab_size).unwrap_or(0),
            element_bytes: self.model.compute_dtype().size_in_bytes() as u64,
            capacity: capacity as u64,
            batch_rows_per_shape: batch.max(1) as u64,
            captured_shapes: 1,
        }
    }

    /// Pending static KV allocation (in bytes) if CUDA graphs engage for `(capacity, batch)` and
    /// the matching graph KV cache is not already resident and reusable.
    pub(crate) fn pending_graph_kv_bytes(&self, capacity: usize, batch: usize) -> u64 {
        let batch = batch.max(1);
        let reuse = capacity == self.capacity
            && batch == self.batch
            && if batch == 1 {
                self.graph_b1_cache.is_some()
            } else {
                self.graph_cfg_cache.is_some()
            };
        if reuse {
            0
        } else {
            (self.model.static_kv_bytes(capacity) as u64).saturating_mul(batch as u64)
        }
    }

    /// Evaluate the E11 droppable-rung CUDA-graph plan for a segment with KV `capacity` and
    /// `batch` (`1` unguided or `2` CFG).
    pub fn cuda_graph_plan_for(&self, capacity: usize, batch: usize) -> CudaGraphPlan {
        let on_cuda = cfg!(feature = "cuda") && self.model.device().is_cuda();
        let process_switch_enabled = cuda_graphs_default_for(on_cuda);
        let pending_kv_bytes = self.pending_graph_kv_bytes(capacity, batch);
        let budget = effective_cuda_graph_budget(
            self.model.device(),
            self.cuda_graph_budget_bytes,
            pending_kv_bytes,
        );
        self.cuda_graph_plan_for_target(capacity, batch, on_cuda, process_switch_enabled, budget)
    }

    pub(crate) fn cuda_graph_plan_for_target(
        &self,
        capacity: usize,
        batch: usize,
        on_cuda: bool,
        process_switch_enabled: bool,
        available_budget_bytes: Option<u64>,
    ) -> CudaGraphPlan {
        let model_blocker = if on_cuda && self.model.device().is_cuda() {
            self.model.graph_support().err()
        } else if on_cuda {
            if self.residency().is_host_streamed() {
                Some("host_streamed")
            } else {
                None
            }
        } else {
            self.model.graph_support().err()
        };
        plan_cuda_graph_decode(&CudaGraphPlanRequest {
            policy: self.cuda_graphs,
            on_cuda,
            optimized_composition: self.residency().is_host_streamed(),
            process_switch_enabled,
            model_blocker,
            available_budget_bytes,
            geometry: self.cuda_graph_geometry(capacity, batch),
        })
    }

    /// The E11 CUDA-graph plan settled for the most recent segment.
    pub fn last_cuda_graph_plan(&self) -> Option<CudaGraphPlan> {
        self.last_graph_plan
    }

    /// Live device workspace bytes held by the `GraphRunner` state (`0` whenever skipped).
    pub fn cuda_graph_workspace_bytes(&self) -> usize {
        self.graph_state
            .as_ref()
            .map_or(0, |s| s.workspace().total_bytes())
    }

    /// Number of verified CUDA graphs currently held by this stage-1 driver (`0` when skipped).
    pub fn captured_cuda_graphs(&self) -> usize {
        self.graph_state
            .as_ref()
            .map_or(0, GraphState::captured_graphs)
    }

    fn clear_cuda_graph_state(&mut self) {
        self.graph_b1_cache = None;
        self.graph_cfg_cache = None;
        self.graph_state = None;
    }

    /// Weight residency accounting for this loaded stage-1 decoder (`OPT-20`).
    pub fn weight_residency(&self) -> Stage1WeightResidency {
        let cfg = self.model.config();
        let dtype = self.model.compute_dtype();
        let census = self.model.weight_census();
        let (embed_bytes, norm_bytes, untied_head_bytes) = trunk_bytes_for_config(cfg, dtype);
        let trunk_total = embed_bytes
            .saturating_add(norm_bytes)
            .saturating_add(untied_head_bytes);
        let all_layers_bytes = census.total().resident_bytes.saturating_sub(trunk_total);
        assemble_stage1_residency(
            embed_bytes,
            norm_bytes,
            untied_head_bytes,
            all_layers_bytes,
            self.model.loaded_layers(),
            self.residency(),
        )
        .expect("live CausalLm host_stream_window is always >= 1 when set")
    }

    /// The render's whole stage-1 sequence so far (every prompt block, generated token and closing
    /// `<EOA>`) — the reference `raw_output`.
    pub fn sequence(&self) -> &[u32] {
        &self.history
    }

    /// Rows the KV cache runs (1 without effective guidance, 2 with).
    #[cfg(test)]
    pub(crate) fn cache_rows(&self) -> usize {
        self.batch
    }

    /// The KV cache, once a segment has created it.
    #[cfg(test)]
    pub(crate) fn kv_cache(&self) -> Option<&StaticKvCache> {
        self.cache.as_ref()
    }

    /// Allocate the KV cache for `self.batch` rows at the render's `capacity`, unless one of that
    /// row count is already held (then it is kept, possibly rewound by the caller).
    fn ensure_cache(&mut self) -> gen_core::Result<()> {
        if self.cache.is_some() {
            return Ok(());
        }
        let cfg = self.model.config();
        let cache = StaticKvCache::new(
            cfg.num_layers,
            self.batch,
            usize::try_from(cfg.num_kv_heads).unwrap_or(0),
            usize::try_from(cfg.head_dim).unwrap_or(0),
            self.capacity,
            self.model.compute_dtype(),
            self.model.device(),
        )
        .map_err(llm_err("KV cache"))?;
        self.cache = Some(cache);
        Ok(())
    }

    /// The open segment's CFG step mask `[2, 1, 1, capacity]` (see the `step_mask` field).
    fn build_step_mask(&mut self) -> gen_core::Result<Tensor> {
        #[cfg(test)]
        {
            self.host_mask_builds += 1;
        }
        let cols = self.capacity;
        let mut mask = vec![0f32; 2 * cols];
        for m in &mut mask[cols..cols + self.uncond_start.min(cols)] {
            *m = MASK_NEG;
        }
        Tensor::from_vec(mask, (2, 1, 1, cols), self.model.device())
            .and_then(|m| m.to_dtype(self.model.compute_dtype()))
            .map_err(tensor_err("step mask"))
    }

    /// Feed every window token the cache has not seen, in chunks, returning the last position's
    /// logits `[batch, vocab]`. `prefill` is `true` on `begin_segment` (always eager) and `false`
    /// on single-token decode steps (CUDA-graph eligible).
    fn feed(&mut self, prefill: bool) -> gen_core::Result<Tensor> {
        if self.graph_b1_cache.is_some() || self.graph_cfg_cache.is_some() {
            return self.feed_graphed(prefill);
        }
        let lm: &CausalLm = &self.model;
        let device = lm.device().clone();
        let cache = self
            .cache
            .as_mut()
            .expect("the cache is created before any feed");
        #[cfg(test)]
        let host_mask_builds = &mut self.host_mask_builds;
        let mut start = cache.offset() as usize;
        let end = self.window.len();
        if start >= end {
            return Err(gen_core::Error::Msg(
                "candle-audio-yue stage 1: nothing to feed (internal sequencing defect)".into(),
            ));
        }
        let mut logits = None;
        while start < end {
            let stop = (start + PREFILL_CHUNK).min(end);
            let n = stop - start;
            let tokens = &self.window[start..stop];
            logits = Some(if self.batch == 1 {
                let ids = Tensor::from_vec(tokens.to_vec(), (1, n), &device)
                    .map_err(tensor_err("input ids"))?;
                lm.decode_logits(&ids, cache, start as i32)
                    .map_err(llm_err("forward"))?
            } else {
                let step_mask = self
                    .step_mask
                    .as_ref()
                    .expect("a CFG segment builds its step mask before any feed");
                let mask = if n == 1 {
                    // The decode step: a view of the segment's mask, nothing built or uploaded.
                    step_mask
                        .narrow(3, 0, stop)
                        .map_err(tensor_err("step mask view"))?
                } else {
                    #[cfg(test)]
                    {
                        *host_mask_builds += 1;
                    }
                    prefill_cfg_mask(lm, &device, n, start, self.uncond_start)?
                };
                forward_cfg(lm, cache, &device, tokens, start, self.uncond_start, &mask)?
            });
            start = stop;
        }
        Ok(logits.expect("at least one chunk"))
    }

    /// CUDA-graph-enabled feed path (engaged ONLY when the E11 droppable-rung plan permits it):
    /// prefills run eagerly via `StepModel::forward_step` (`as_prefill()`); single-token decode
    /// steps run through `candle-llm`'s `GraphRunner` (`B=1` on `CausalLm`, `B=2` CFG on
    /// `Stage1CfgGraphModel`).
    fn feed_graphed(&mut self, prefill: bool) -> gen_core::Result<Tensor> {
        let lm: &CausalLm = &self.model;
        let end = self.window.len();
        if self.batch == 1 {
            let cache = self
                .graph_b1_cache
                .as_mut()
                .expect("B=1 graph cache exists when graphed");
            let mut start = cache.len() as usize;
            if start >= end {
                return Err(gen_core::Error::Msg(
                    "candle-audio-yue stage 1: nothing to feed (internal sequencing defect)".into(),
                ));
            }
            if !prefill && end - start == 1 && start > 0 {
                let _scope = cuda_graphs_scope(Some(true));
                let tok = [self.window[start] as i32];
                let b1_model = Stage1B1GraphModel(lm);
                let state = self.graph_state.take().unwrap_or_default();
                let runner = GraphRunner::from_state(&b1_model, state);
                let out = runner.forward_step(cache, StepRequest::last(&tok));
                self.graph_state = Some(runner.into_state());
                return out.map(|o| o.logits).map_err(llm_err("CUDA graph forward"));
            }
            let mut logits = None;
            while start < end {
                let stop = (start + PREFILL_CHUNK).min(end);
                let toks: Vec<i32> = self.window[start..stop].iter().map(|&t| t as i32).collect();
                let out = cache
                    .with_step_mut(|inner| {
                        lm.forward_step(inner, StepRequest::last(&toks).as_prefill())
                    })
                    .map_err(llm_err("prefill"))?;
                logits = Some(out.logits);
                start = stop;
            }
            return Ok(logits.expect("at least one chunk"));
        }

        let cfg_cache = self
            .graph_cfg_cache
            .as_mut()
            .expect("B=2 CFG graph cache exists when graphed");
        let mut start = cfg_cache.pos.len() as usize;
        if start >= end {
            return Err(gen_core::Error::Msg(
                "candle-audio-yue stage 1: nothing to feed (internal sequencing defect)".into(),
            ));
        }
        if !prefill && end - start == 1 && start > 0 && cfg_cache.neg.len() > 0 {
            let _scope = cuda_graphs_scope(Some(true));
            let tok = [self.window[start] as i32];
            let cfg_model = Stage1CfgGraphModel(lm);
            let state = self.graph_state.take().unwrap_or_default();
            let runner = GraphRunner::from_state(&cfg_model, state);
            let out = runner.forward_step(cfg_cache, StepRequest::last(&tok));
            self.graph_state = Some(runner.into_state());
            return out
                .map(|o| o.logits)
                .map_err(llm_err("CUDA graph CFG forward"));
        }
        // Segment start prefill: advance `pos` over the uncached window chunks, reset `neg`, and
        // prefill only `window[uncond_start]` into `neg` (position 0).
        let mut pos_logits = None;
        while start < end {
            let stop = (start + PREFILL_CHUNK).min(end);
            let toks: Vec<i32> = self.window[start..stop].iter().map(|&t| t as i32).collect();
            let out = cfg_cache
                .pos
                .with_step_mut(|inner| {
                    lm.forward_step(inner, StepRequest::last(&toks).as_prefill())
                })
                .map_err(llm_err("CFG positive prefill"))?;
            pos_logits = Some(out.logits);
            start = stop;
        }
        DecodeCache::reset(&mut cfg_cache.neg);
        cfg_cache.staged_cfg_rope.set(None);
        let uncond_tok = [self.window[self.uncond_start] as i32];
        let neg_out = cfg_cache
            .neg
            .with_step_mut(|inner| {
                lm.forward_step(inner, StepRequest::last(&uncond_tok).as_prefill())
            })
            .map_err(llm_err("CFG negative prefill"))?;
        let pos_logits = pos_logits.expect("at least one positive prefill chunk");
        Tensor::cat(&[&pos_logits, &neg_out.logits], 0).map_err(tensor_err("CFG prefill logits"))
    }

    /// The scores the draw shapes: CFG-mixed log-probabilities, or the raw conditional logits.
    fn scores(&self, logits: &Tensor, scale: Option<f32>) -> gen_core::Result<Vec<f32>> {
        let mut rows = logits_rows_host(logits).map_err(llm_err("read logits"))?;
        match scale {
            Some(s) if self.batch == 2 && s != 1.0 => {
                let uncond = log_softmax(&rows[1]);
                let mut cond = log_softmax(&rows[0]);
                for (c, u) in cond.iter_mut().zip(&uncond) {
                    *c = s * (*c - u) + u;
                }
                Ok(cond)
            }
            _ => Ok(rows.swap_remove(0)),
        }
    }
}

/// Numerically stable `log_softmax` over one row. The normalizer is accumulated in f64: an f32
/// running sum over an 84k-token row drifts by ~1e-5 relative, which shifts every score by that
/// much (measured against torch's reduction on the parity fixture).
fn log_softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&x| f64::from((x - max).exp())).sum();
    let log_z = max + sum.ln() as f32;
    row.iter().map(|&x| x - log_z).collect()
}

/// One batch-of-2 CFG forward over `tokens` (the window columns `start..start + tokens.len()`):
/// both rows are fed the same ids; row 0 attends causally over every column at its absolute
/// position, row 1 only columns `>= uncond_start` with positions shifted to start at 0 — which
/// `mask` (`[2, 1, tokens.len(), start + tokens.len()]`, possibly a view) encodes. Attention reads
/// the cache's K/V un-expanded ([`CausalLm::decode_logits_masked_gqa`]).
fn forward_cfg(
    lm: &CausalLm,
    cache: &mut dyn KvCache,
    device: &Device,
    tokens: &[u32],
    start: usize,
    uncond_start: usize,
    mask: &Tensor,
) -> gen_core::Result<Tensor> {
    let n = tokens.len();
    let keys = start + n;
    let ids: Vec<u32> = tokens.iter().chain(tokens).copied().collect();
    let ids = Tensor::from_vec(ids, (2, n), device).map_err(tensor_err("input ids"))?;
    let mut positions = Vec::with_capacity(2 * n);
    positions.extend((start..keys).map(|c| c as i32));
    positions.extend((start..keys).map(|c| c.saturating_sub(uncond_start) as i32));
    let tables = lm
        .rope_tables(&positions, 2, n as i32)
        .map_err(llm_err("rope tables"))?;
    lm.decode_logits_masked_gqa(&ids, cache, &tables, mask)
        .map_err(llm_err("CFG forward"))
}

/// The additive CFG mask of an `n`-column prefill chunk at `start` (see [`forward_cfg`]),
/// `[2, 1, n, start + n]` in the compute dtype. Built once per prefill chunk, never per decode step.
fn prefill_cfg_mask(
    lm: &CausalLm,
    device: &Device,
    n: usize,
    start: usize,
    uncond_start: usize,
) -> gen_core::Result<Tensor> {
    let keys = start + n;
    let mut mask = vec![MASK_NEG; 2 * n * keys];
    for q in 0..n {
        let col = start + q;
        for k in 0..=col {
            mask[q * keys + k] = 0.0;
            if k >= uncond_start {
                mask[(n + q) * keys + k] = 0.0;
            }
        }
    }
    Tensor::from_vec(mask, (2, 1, n, keys), device)
        .and_then(|m| m.to_dtype(lm.compute_dtype()))
        .map_err(tensor_err("attention mask"))
}

impl Stage1Model for Stage1Lm {
    fn begin_render(&mut self, seed: u64, max_positions: usize) -> gen_core::Result<()> {
        self.rng = SplitMix64::new(candle_audio::execution::seed(
            "yue-stage1",
            "splitmix64",
            seed,
        ));
        candle_audio::execution::runtime(self.model.device(), self.model.compute_dtype());
        candle_audio::execution::policy(
            "stage1-kv",
            candle_audio::execution::json!({"capacity":max_positions.min(self.context_limit),"context_limit":self.context_limit}),
        );
        let wr = self.weight_residency();
        candle_audio::execution::policy(
            "stage1-residency",
            candle_audio::execution::json!({
                "mode": if wr.stream_window.is_some() { "host_streamed" } else { "resident" },
                "stream_window": wr.stream_window,
                "peak_device_bytes": wr.peak_device_bytes,
                "host_bytes": wr.host_bytes,
                "num_layers": wr.num_layers,
            }),
        );
        self.history.clear();
        self.window.clear();
        // Size the KV cache to this render, never past the model context. Production loads a
        // fresh `Stage1Lm` per render (and drops it before stage 2), so this allocates once; a
        // caller that holds one `Stage1Lm` across renders (tests, the bench) keeps the buffers
        // when the next render's capacity matches and only rewinds them.
        let capacity = max_positions.min(self.context_limit);
        if capacity != self.capacity {
            self.cache = None;
            self.clear_cuda_graph_state();
            self.capacity = capacity;
        }
        if let Some(cache) = self.cache.as_mut() {
            cache.reset();
        }
        if let Some(cache) = self.graph_b1_cache.as_mut() {
            DecodeCache::reset(cache);
        }
        if let Some(cache) = self.graph_cfg_cache.as_mut() {
            DecodeCache::reset(cache);
        }
        self.last_graph_plan = None;
        self.step_mask = None;
        self.segment = None;
        #[cfg(test)]
        self.first_scores.clear();
        #[cfg(all(test, feature = "cuda"))]
        self.step_scores.clear();
        Ok(())
    }

    fn begin_segment(&mut self, segment: &SegmentStart<'_>) -> gen_core::Result<()> {
        if segment.prompt.is_empty() {
            return Err(gen_core::Error::Msg(format!(
                "candle-audio-yue stage 1: segment {} has an empty prompt block",
                segment.index
            )));
        }
        if let Some(&bad) = segment.prompt.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(gen_core::Error::Msg(format!(
                "candle-audio-yue stage 1: prompt token {bad} is outside the {}-token vocabulary",
                self.vocab
            )));
        }
        let d = segment.decode;
        let max_new = d.max_new_tokens as usize;
        let max_context = self
            .context_limit
            .checked_sub(max_new + 1)
            .filter(|&m| m > 0)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "candle-audio-yue stage 1: max_new_tokens {max_new} leaves no prompt room in \
                     the {}-position context",
                    self.context_limit
                ))
            })?;
        self.segment = None;
        self.history.extend_from_slice(segment.prompt);
        // A scale of exactly 1 is no guidance (the raw conditional logits), so the unconditional
        // row would be computed only to be discarded: run batch-of-1.
        let batch = match segment.guidance_scale {
            Some(s) if s != 1.0 => 2,
            _ => 1,
        };
        let shortened =
            (self.history.len() > max_context).then(|| shorten_context(&self.history, max_context));
        // The positions this segment can write: its window plus the budget (the last sampled
        // token and the closing `<EOA>` are never fed within the segment). Within the engine's
        // render bound this always fits — the unshortened window is the whole sequence, a
        // shortened one is shorter — so exceeding it means the caller's `max_positions` did not
        // cover the segments it runs: refuse before touching the cache.
        let window_len = shortened
            .as_ref()
            .map_or(self.window.len() + segment.prompt.len(), Vec::len);
        if window_len + max_new > self.capacity {
            self.history
                .truncate(self.history.len() - segment.prompt.len());
            return Err(gen_core::Error::Msg(format!(
                "candle-audio-yue stage 1: segment {} needs {} KV positions ({window_len} in the \
                 window + {max_new} to generate) but the render was sized for {} (the \
                 begin_render bound must cover every segment the render runs)",
                segment.index,
                window_len + max_new,
                self.capacity
            )));
        }
        if let Some(window) = shortened {
            self.window = window;
            // The shortened window is a different sequence: rebuild the cache from position 0
            // (a rewind of the preallocated buffers, which the next feed overwrites).
            if let Some(cache) = self.cache.as_mut() {
                cache.reset();
            }
            if let Some(cache) = self.graph_b1_cache.as_mut() {
                cache.reset();
            }
            if let Some(cache) = self.graph_cfg_cache.as_mut() {
                cache.reset();
            }
        } else {
            self.window.extend_from_slice(segment.prompt);
        }
        if batch != self.batch {
            // A different row count is a different buffer shape; the next feed rebuilds the whole
            // window into it.
            self.cache = None;
            self.clear_cuda_graph_state();
            self.batch = batch;
        }
        self.uncond_start = self.window.len() - 1;
        // Release any stale mismatched graph KV cache before measuring live CUDA free VRAM so
        // `cuda_graph_plan_for` sees the true pre-allocation free memory and accounts accurately
        // for `pending_graph_kv_bytes`.
        if self.batch == 1 {
            self.graph_cfg_cache = None;
        } else {
            self.graph_b1_cache = None;
        }
        let graph_plan = self.cuda_graph_plan_for(self.capacity, self.batch);
        self.last_graph_plan = Some(graph_plan);
        candle_audio::execution::policy("stage1-cuda-graph", graph_plan.to_json());
        if graph_plan.engaged() {
            self.cache = None;
            self.step_mask = None;
            if self.batch == 1 {
                self.graph_cfg_cache = None;
                if self.graph_b1_cache.is_none() {
                    let cache = self
                        .model
                        .new_static_cache(self.capacity)
                        .and_then(SendStaticStepKvCache::try_new)
                        .map_err(llm_err("KV cache"))?;
                    self.graph_b1_cache = Some(cache);
                }
            } else {
                self.graph_b1_cache = None;
                if self.graph_cfg_cache.is_none() {
                    let pos = self
                        .model
                        .new_static_cache(self.capacity)
                        .and_then(SendStaticStepKvCache::try_new)
                        .map_err(llm_err("CFG positive KV cache"))?;
                    let neg = self
                        .model
                        .new_static_cache(self.capacity)
                        .and_then(SendStaticStepKvCache::try_new)
                        .map_err(llm_err("CFG negative KV cache"))?;
                    let cfg_cache = Stage1CfgGraphCache::new(pos, neg, self.model.device())
                        .map_err(llm_err("CFG device positions"))?;
                    self.graph_cfg_cache = Some(cfg_cache);
                }
            }
        } else {
            self.clear_cuda_graph_state();
            self.ensure_cache()?;
            self.step_mask = if batch == 2 {
                Some(self.build_step_mask()?)
            } else {
                None
            };
        }
        self.penalty_window.clear();
        self.penalty_window
            .extend(self.window.iter().map(|&t| t as i32));
        let logits = self.feed(true)?;
        candle_audio::execution::sampling(
            "yue-stage1",
            candle_audio::execution::json!({"temperature_bits":d.temperature.to_bits(),"top_p_bits":d.top_p.to_bits(),"top_k":d.top_k,"repetition_penalty_bits":d.repetition_penalty.to_bits(),"min_new_tokens":d.min_new_tokens,"cfg_bits":segment.guidance_scale.map(f32::to_bits)}),
        );
        self.segment = Some(Segment {
            scale: segment.guidance_scale,
            params: SamplingParams {
                temperature: d.temperature,
                top_p: d.top_p,
                top_k: d.top_k as usize,
                repetition_penalty: d.repetition_penalty,
                repetition_context: usize::MAX,
                presence_penalty: 0.0,
                presence_penalty_generated_only: false,
                presence_penalty_prompt_len: 0,
            },
            min_new_tokens: d.min_new_tokens as usize,
            generated: 0,
            ended: false,
            logits: Some(logits),
        });
        Ok(())
    }

    fn step(&mut self) -> gen_core::Result<Stage1Step> {
        let (scale, logits) = match self.segment.as_mut() {
            Some(s) if !s.ended => (s.scale, s.logits.take()),
            _ => {
                return Err(gen_core::Error::Msg(
                    "candle-audio-yue stage 1: step outside an open segment".into(),
                ))
            }
        };
        let logits = match logits {
            Some(l) => l,
            None => self.feed(false)?,
        };
        let scores = self.scores(&logits, scale)?;
        #[cfg(test)]
        if self.segment.as_ref().is_some_and(|s| s.generated == 0) {
            self.first_scores.push(scores.clone());
        }
        #[cfg(all(test, feature = "cuda"))]
        if self.record_step_scores {
            self.step_scores.push(scores.clone());
        }
        let seg = self.segment.as_mut().expect("checked above");
        let allowed = if seg.generated < seg.min_new_tokens {
            &self.allowed_no_eoa
        } else {
            &self.allowed
        };
        let token = sample_row_host(
            scores,
            &self.penalty_window,
            &seg.params,
            &mut self.rng,
            Some(allowed),
        ) as u32;
        seg.generated += 1;
        self.history.push(token);
        self.window.push(token);
        self.penalty_window.push(token as i32);
        if token == EOA {
            self.segment.as_mut().expect("open").ended = true;
            Ok(Stage1Step::EndOfAudio)
        } else {
            Ok(Stage1Step::Token(token))
        }
    }

    fn end_segment(&mut self) -> gen_core::Result<()> {
        let seg = self.segment.take().ok_or_else(|| {
            gen_core::Error::Msg("candle-audio-yue stage 1: end_segment without a segment".into())
        })?;
        if !seg.ended {
            // The budget, not the model, ended the segment: close it with `<EOA>` as the reference
            // does, so the next segment's context carries the terminator.
            self.history.push(EOA);
            self.window.push(EOA);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::candle_core::DType;

    fn yue_7b_stage1_config() -> ModelConfig {
        ModelConfig::from_json(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "num_key_value_heads": 8,
            "vocab_size": 84160,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 16384,
            "tie_word_embeddings": false
        }))
        .unwrap()
    }

    #[test]
    fn layer_residency_validates_window_bounds() {
        assert_eq!(LayerResidency::default(), LayerResidency::Resident);
        assert_eq!(LayerResidency::Resident.window(), None);
        assert!(!LayerResidency::Resident.is_host_streamed());

        assert_eq!(LayerResidency::SINGLE_LAYER.window(), Some(1));
        assert!(LayerResidency::SINGLE_LAYER.is_host_streamed());

        assert_eq!(
            LayerResidency::host_streamed(2).unwrap(),
            LayerResidency::HostStreamed { window: 2 }
        );
        assert!(matches!(
            LayerResidency::host_streamed(0),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn yue_7b_stage1_residency_accounting_drops_device_peak_to_one_layer_plus_trunk() {
        let cfg = yue_7b_stage1_config();
        for tier in [Tier::Bf16, Tier::Q8, Tier::Q4] {
            let resident = stage1_weight_residency_for_config(
                &cfg,
                tier,
                DType::BF16,
                LayerResidency::Resident,
            )
            .unwrap();
            let streamed_1 = stage1_weight_residency_for_config(
                &cfg,
                tier,
                DType::BF16,
                LayerResidency::SINGLE_LAYER,
            )
            .unwrap();
            let streamed_2 = stage1_weight_residency_for_config(
                &cfg,
                tier,
                DType::BF16,
                LayerResidency::HostStreamed { window: 2 },
            )
            .unwrap();
            let streamed_4 = stage1_weight_residency_for_config(
                &cfg,
                tier,
                DType::BF16,
                LayerResidency::HostStreamed { window: 4 },
            )
            .unwrap();

            assert_eq!(resident.num_layers, 32);
            assert_eq!(resident.stream_window, None);
            assert_eq!(resident.host_bytes, 0);
            assert_eq!(
                resident.peak_device_bytes,
                resident.trunk_device_bytes + resident.all_layers_bytes
            );

            assert_eq!(streamed_1.all_layers_bytes, resident.all_layers_bytes);
            assert_eq!(streamed_1.stream_window, Some(1));
            assert_eq!(
                streamed_1.peak_window_layer_bytes * 32,
                streamed_1.all_layers_bytes,
                "{tier:?}: 1-layer window equals exactly 1/32 of stack bytes"
            );
            assert_eq!(
                streamed_1.peak_device_bytes,
                streamed_1.trunk_device_bytes + streamed_1.peak_window_layer_bytes
            );
            assert!(
                streamed_1.peak_device_bytes < resident.peak_device_bytes,
                "{tier:?}: streamed peak {} must be strictly below resident {}",
                streamed_1.peak_device_bytes,
                resident.peak_device_bytes
            );
            assert_eq!(
                streamed_1.host_bytes,
                streamed_1.trunk_host_bytes + streamed_1.all_layers_bytes
            );
            assert_eq!(
                streamed_2.peak_window_layer_bytes,
                streamed_1.peak_window_layer_bytes * 2
            );
            assert_eq!(
                streamed_4.peak_window_layer_bytes,
                streamed_1.peak_window_layer_bytes * 4
            );
        }

        // Exact BF16 sanity bounds for YuE-s1-7B (GQA 32/8 heads, H=4096, inter=11008, V=84160):
        // trunk_device = norm (8 KB) + lm_head (689 MB)
        // 1 layer ≈ 354 MB; 32 layers ≈ 11.34 GB; resident ≈ 12.72 GB; window=1 ≈ 1.04 GB.
        let bf16_res = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::BF16,
            LayerResidency::Resident,
        )
        .unwrap();
        let bf16_w1 = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::BF16,
            LayerResidency::SINGLE_LAYER,
        )
        .unwrap();
        assert!(bf16_res.peak_device_bytes > 12_500_000_000);
        assert!(bf16_w1.peak_device_bytes < 1_100_000_000);
        assert!(matches!(
            stage1_weight_residency_for_config(
                &cfg,
                Tier::Bf16,
                DType::BF16,
                LayerResidency::HostStreamed { window: 0 }
            ),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn stage1_lm_weight_residency_matches_weights_free_accounting_without_inference() {
        let vocab = STAGE1_ALLOW_MAX as usize + 64;
        let cfg = ModelConfig::from_json(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": false
        }))
        .unwrap();
        let (h, inter) = (16usize, 32usize);
        let mut map = std::collections::HashMap::new();
        let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
        map.insert("model.embed_tokens.weight".into(), zeros(&[vocab, h]));
        for l in 0..4 {
            let p = format!("model.layers.{l}");
            map.insert(format!("{p}.input_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.self_attn.q_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.k_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.v_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.o_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.post_attention_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.mlp.gate_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.up_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.down_proj.weight"), zeros(&[h, inter]));
        }
        map.insert("model.norm.weight".into(), zeros(&[h]));
        map.insert("lm_head.weight".into(), zeros(&[vocab, h]));

        let weights = Weights::from_map(map, Device::Cpu);
        let res_lm = Stage1Lm::from_model(
            CausalLm::from_weights_dtype(&weights, "", cfg.clone(), None, DType::F32).unwrap(),
        )
        .unwrap();
        let stream_lm = Stage1Lm::from_model(
            CausalLm::from_weights_host_streamed(
                &weights,
                "",
                cfg.clone(),
                None,
                DType::F32,
                &Device::Cpu,
                1,
                &EncoderLoadOptions::full(),
            )
            .unwrap(),
        )
        .unwrap();

        let expected_res = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::F32,
            LayerResidency::Resident,
        )
        .unwrap();
        let expected_stream = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::F32,
            LayerResidency::SINGLE_LAYER,
        )
        .unwrap();
        assert_eq!(res_lm.residency(), LayerResidency::Resident);
        assert_eq!(stream_lm.residency(), LayerResidency::SINGLE_LAYER);
        assert_eq!(res_lm.weight_residency(), expected_res);
        assert_eq!(stream_lm.weight_residency(), expected_stream);
        assert!(
            stream_lm.weight_residency().peak_device_bytes
                < res_lm.weight_residency().peak_device_bytes
        );
    }

    #[test]
    fn load_with_residency_on_device_refuses_tight_budget_before_opening_weights() {
        let dir = tempfile::tempdir().unwrap();
        // Write ONLY `config.json` (no safetensors files at all): if pre-load admission did not
        // gate before `Weights::from_dir_with_cancel`, loading would fail with a missing-weights
        // error instead of a boxed `core_llm::Error::InvalidRequest("load admission: ...")`.
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_attention_heads": 32,
                "num_hidden_layers": 32,
                "num_key_value_heads": 8,
                "vocab_size": 84160,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 16384,
                "tie_word_embeddings": false
            })
            .to_string(),
        )
        .unwrap();

        with_load_budget(1_048_576, || {
            for residency in [LayerResidency::SINGLE_LAYER, LayerResidency::Resident] {
                let err = Stage1Lm::load_with_residency_on_device(
                    dir.path(),
                    None,
                    residency,
                    &Device::Cpu,
                    None,
                )
                .unwrap_err();
                let gen_core::Error::Backend(boxed) = err else {
                    panic!("{residency:?}: expected boxed admission refusal, got {err:?}");
                };
                assert!(
                    matches!(
                        boxed.downcast_ref::<core_llm::Error>(),
                        Some(core_llm::Error::InvalidRequest(msg)) if msg.contains("load admission:")
                    ),
                    "{residency:?}: unexpected boxed error: {boxed}"
                );
            }
        });
    }

    #[test]
    fn stage1_admission_enforces_discrete_cuda_host_and_device_budgets() {
        let cfg = yue_7b_stage1_config();
        let bf16_resident = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::BF16,
            LayerResidency::Resident,
        )
        .unwrap();
        let bf16_streamed = stage1_weight_residency_for_config(
            &cfg,
            Tier::Bf16,
            DType::BF16,
            LayerResidency::SINGLE_LAYER,
        )
        .unwrap();

        let gib = 1024_u64 * 1024 * 1024;
        // 4 GiB VRAM + 32 GiB host: resident (12.7 GB) refused on VRAM, 1-layer streamed (1.04 GB
        // VRAM, 12.0 GB host) admitted.
        assert!(matches!(
            admit_stage1_residency_with_budgets(bf16_resident, true, 32 * gib, 4 * gib),
            Err(core_llm::Error::InvalidRequest(msg)) if msg.contains("load admission:")
        ));
        admit_stage1_residency_with_budgets(bf16_streamed, true, 32 * gib, 4 * gib).unwrap();
        // 4 GiB VRAM + 8 GiB host: 1-layer streamed refused on host budget.
        assert!(matches!(
            admit_stage1_residency_with_budgets(bf16_streamed, true, 8 * gib, 4 * gib),
            Err(core_llm::Error::InvalidRequest(msg)) if msg.contains("load admission:")
        ));
        // Unified memory (CPU/Metal): both host and device share one pool.
        assert!(matches!(
            admit_stage1_residency_with_budgets(bf16_streamed, false, 8 * gib, 8 * gib),
            Err(core_llm::Error::InvalidRequest(msg)) if msg.contains("load admission:")
        ));
        admit_stage1_residency_with_budgets(bf16_streamed, false, 16 * gib, 16 * gib).unwrap();
        // CUDA usable-memory pool math credits idle reserved pool bytes and fails closed on
        // inconsistent driver/pool counts.
        assert_eq!(
            cuda_usable_memory_bytes(4 * gib, 16 * gib, None),
            Some(4 * gib)
        );
        assert_eq!(
            cuda_usable_memory_bytes(4 * gib, 16 * gib, Some((3 * gib, gib))),
            Some(6 * gib)
        );
        assert_eq!(
            cuda_usable_memory_bytes(4 * gib, 16 * gib, Some((gib, 2 * gib))),
            None
        );
    }

    #[test]
    fn load_with_residency_on_device_refuses_accelerator_only_checkpoint_on_cpu_before_weights() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "model_type": "prism_hadamard_qwen35",
                "hidden_size": 64
            })
            .to_string(),
        )
        .unwrap();
        let err = Stage1Lm::load_with_residency_on_device(
            dir.path(),
            None,
            LayerResidency::SINGLE_LAYER,
            &Device::Cpu,
            None,
        )
        .unwrap_err();
        let gen_core::Error::Backend(boxed) = err else {
            panic!("expected boxed device refusal, got {err:?}");
        };
        assert!(
            matches!(
                boxed.downcast_ref::<core_llm::Error>(),
                Some(core_llm::Error::Load(msg)) if msg.contains("require an accelerator")
            ),
            "unexpected boxed error: {boxed}"
        );
    }

    #[test]
    fn load_failure_fence_syncs_only_when_not_disarmed() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let calls = Arc::new(AtomicUsize::new(0));
        {
            let c = Arc::clone(&calls);
            let _armed = LoadFailureFence::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        {
            let c = Arc::clone(&calls);
            let mut disarmed = LoadFailureFence::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
            disarmed.disarm();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn with_host_streaming_guards_non_cpu_stack_and_supports_cpu_stack() {
        ensure_cpu_stack_for_host_streaming(DeviceLocation::Cpu).unwrap();
        for non_cpu in [
            DeviceLocation::Metal { gpu_id: 0 },
            DeviceLocation::Cuda { gpu_id: 0 },
        ] {
            let err = ensure_cpu_stack_for_host_streaming(non_cpu).unwrap_err();
            assert!(
                matches!(err, gen_core::Error::Unsupported(ref msg) if msg.contains("CPU-loaded stack")),
                "{non_cpu:?}: unexpected error {err:?}"
            );
        }

        // Verify CPU-loaded `Stage1Lm` transitions cleanly via both `with_host_streaming` and
        // `with_host_streaming_on_device`, and still refuses `window == 0`.
        let vocab = STAGE1_ALLOW_MAX as usize + 64;
        let cfg = ModelConfig::from_json(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 64,
            "tie_word_embeddings": false
        }))
        .unwrap();
        let (h, inter) = (16usize, 32usize);
        let mut map = std::collections::HashMap::new();
        let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
        map.insert("model.embed_tokens.weight".into(), zeros(&[vocab, h]));
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            map.insert(format!("{p}.input_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.self_attn.q_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.k_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.v_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.o_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.post_attention_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.mlp.gate_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.up_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.down_proj.weight"), zeros(&[h, inter]));
        }
        map.insert("model.norm.weight".into(), zeros(&[h]));
        map.insert("lm_head.weight".into(), zeros(&[vocab, h]));
        let weights = Weights::from_map(map, Device::Cpu);

        let build = || {
            Stage1Lm::from_model(
                CausalLm::from_weights_dtype(&weights, "", cfg.clone(), None, DType::F32).unwrap(),
            )
            .unwrap()
        };
        assert!(matches!(
            build().with_host_streaming(0),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            build().with_host_streaming_on_device(&Device::Cpu, 0),
            Err(gen_core::Error::Unsupported(_))
        ));
        let streamed = build().with_host_streaming(1).unwrap();
        assert_eq!(streamed.residency(), LayerResidency::SINGLE_LAYER);
        let streamed_explicit = build()
            .with_host_streaming_on_device(&Device::Cpu, 2)
            .unwrap();
        assert_eq!(
            streamed_explicit.residency(),
            LayerResidency::HostStreamed { window: 2 }
        );
    }

    /// OPT-19 (SW-7446) AC2 weights-free contract test: Stage 1 E11 droppable-rung planning
    /// engages in CUDA resident mode when budget covers workspace, and skips cleanly with zero
    /// workspace bytes under `HostStreamed`, tight budget, explicit opt-out, process switch off,
    /// and off-CUDA; `Stage1CfgGraphCache` preserves rollback/replay_advance/identity contracts.
    #[test]
    fn stage1_cuda_graph_plan_engages_resident_cuda_and_skips_streamed_budget_and_off_cuda() {
        use candle_audio::cuda_graph::CudaGraphSkipReason;

        let vocab = STAGE1_ALLOW_MAX as usize + 64;
        let cfg = ModelConfig::from_json(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 64,
            "tie_word_embeddings": false
        }))
        .unwrap();
        let (h, inter) = (16usize, 32usize);
        let mut map = std::collections::HashMap::new();
        let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
        map.insert("model.embed_tokens.weight".into(), zeros(&[vocab, h]));
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            map.insert(format!("{p}.input_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.self_attn.q_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.k_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.v_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.self_attn.o_proj.weight"), zeros(&[h, h]));
            map.insert(format!("{p}.post_attention_layernorm.weight"), zeros(&[h]));
            map.insert(format!("{p}.mlp.gate_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.up_proj.weight"), zeros(&[inter, h]));
            map.insert(format!("{p}.mlp.down_proj.weight"), zeros(&[h, inter]));
        }
        map.insert("model.norm.weight".into(), zeros(&[h]));
        map.insert("lm_head.weight".into(), zeros(&[vocab, h]));
        let weights = Weights::from_map(map, Device::Cpu);
        let build = || {
            Stage1Lm::from_model(
                CausalLm::from_weights_dtype(&weights, "", cfg.clone(), None, DType::F32).unwrap(),
            )
            .unwrap()
        };

        let resident = build();
        assert_eq!(resident.cuda_graphs(), CudaGraphPolicy::Auto);
        assert_eq!(resident.cuda_graph_workspace_bytes(), 0);
        assert_eq!(resident.captured_cuda_graphs(), 0);

        // Live CPU always skips with zero workspace bytes.
        let live_cpu = resident.cuda_graph_plan_for(64, 2);
        assert!(!live_cpu.engaged());
        assert_eq!(live_cpu.workspace_bytes(), 0);
        assert_eq!(live_cpu.skip_reason(), Some(CudaGraphSkipReason::OffCuda));

        for batch in [1usize, 2] {
            let engaged =
                resident.cuda_graph_plan_for_target(64, batch, true, true, Some(256 * 1024 * 1024));
            assert!(engaged.engaged(), "batch={batch}");
            let required = engaged.workspace_bytes();
            assert!(required > 0);

            let tight =
                resident.cuda_graph_plan_for_target(64, batch, true, true, Some(required - 1));
            assert!(!tight.engaged());
            assert_eq!(tight.workspace_bytes(), 0);
            assert_eq!(
                tight.skip_reason(),
                Some(CudaGraphSkipReason::InsufficientBudget {
                    required_bytes: required,
                    available_bytes: required - 1,
                })
            );

            let switch_off = resident.cuda_graph_plan_for_target(
                64,
                batch,
                true,
                false,
                Some(256 * 1024 * 1024),
            );
            assert!(!switch_off.engaged());
            assert_eq!(switch_off.workspace_bytes(), 0);
            assert_eq!(
                switch_off.skip_reason(),
                Some(CudaGraphSkipReason::ProcessSwitchDisabled)
            );
        }

        let disabled = build().with_cuda_graphs(CudaGraphPolicy::Disabled);
        let disabled_plan =
            disabled.cuda_graph_plan_for_target(64, 2, true, true, Some(256 * 1024 * 1024));
        assert!(!disabled_plan.engaged());
        assert_eq!(disabled_plan.workspace_bytes(), 0);
        assert_eq!(
            disabled_plan.skip_reason(),
            Some(CudaGraphSkipReason::ExplicitlyDisabled)
        );

        let streamed = build().with_host_streaming(1).unwrap();
        assert_eq!(streamed.cuda_graphs(), CudaGraphPolicy::Disabled);
        let streamed_default_plan =
            streamed.cuda_graph_plan_for_target(64, 2, true, true, Some(256 * 1024 * 1024));
        assert!(!streamed_default_plan.engaged());
        assert_eq!(streamed_default_plan.workspace_bytes(), 0);
        // Even if a caller forces `CudaGraphPolicy::Auto` back on while host-streamed, E11
        // optimized composition still skips cleanly with zero workspace bytes.
        let streamed_auto = streamed.with_cuda_graphs(CudaGraphPolicy::Auto);
        let streamed_plan =
            streamed_auto.cuda_graph_plan_for_target(64, 2, true, true, Some(256 * 1024 * 1024));
        assert!(!streamed_plan.engaged());
        assert_eq!(streamed_plan.workspace_bytes(), 0);
        assert_eq!(
            streamed_plan.skip_reason(),
            Some(CudaGraphSkipReason::OptimizedComposition)
        );

        // `Stage1CfgGraphCache` metadata contract (zero forward compute).
        let pos = SendStaticStepKvCache::try_new(
            resident
                .model
                .new_static_cache(16)
                .unwrap()
                .with_device_positions()
                .unwrap(),
        )
        .unwrap();
        let neg = SendStaticStepKvCache::try_new(
            resident
                .model
                .new_static_cache(16)
                .unwrap()
                .with_device_positions()
                .unwrap(),
        )
        .unwrap();
        let mut cfg_cache = Stage1CfgGraphCache::new(pos, neg, &Device::Cpu).unwrap();
        let id = cfg_cache.graph_identity();
        cfg_cache.pos.replay_advance(5).unwrap();
        cfg_cache.neg.replay_advance(1).unwrap();
        cfg_cache.stage_positions().unwrap();
        cfg_cache.replay_advance(2).unwrap();
        assert_eq!(cfg_cache.pos.len(), 7);
        assert_eq!(cfg_cache.neg.len(), 3);
        cfg_cache.rollback_to(5).unwrap();
        assert_eq!(cfg_cache.pos.len(), 5);
        assert_eq!(cfg_cache.neg.len(), 1);
        assert_eq!(cfg_cache.graph_identity(), id);
        assert!(cfg_cache.replay_advance(12).is_err());

        // `lm_load_spec_with_options` threads explicit `Some(false)` into `LoadSpec::cuda_graphs`.
        let spec_off = crate::snapshot::lm_load_spec_with_options(
            std::path::Path::new("/tmp"),
            None,
            None,
            Some(false),
        );
        assert_eq!(spec_off.cuda_graphs, Some(false));

        // Pending KV cache allocation reduces live CUDA headroom before planning and drops CUDA
        // graphs cleanly when post-KV free VRAM falls below the required workspace.
        use candle_audio::cuda_graph::CUDA_GRAPH_FREE_RESERVE_BYTES;
        for batch in [1usize, 2] {
            let pending_kv = resident.pending_graph_kv_bytes(64, batch);
            assert_eq!(
                pending_kv,
                (resident.model.static_kv_bytes(64) as u64) * (batch as u64)
            );
            assert!(pending_kv > 0);
            let required = resident
                .cuda_graph_plan_for_target(64, batch, true, true, Some(256 * 1024 * 1024))
                .workspace_bytes();
            let exact_free = CUDA_GRAPH_FREE_RESERVE_BYTES + pending_kv + required;
            let fits = resolve_cuda_graph_budget(None, None, Some(exact_free), pending_kv);
            assert!(
                resident
                    .cuda_graph_plan_for_target(64, batch, true, true, fits)
                    .engaged(),
                "batch={batch}: exact post-KV headroom should engage"
            );
            let short = resolve_cuda_graph_budget(None, None, Some(exact_free - 1), pending_kv);
            let dropped = resident.cuda_graph_plan_for_target(64, batch, true, true, short);
            assert!(
                !dropped.engaged(),
                "batch={batch}: post-KV headroom 1 byte short must drop CUDA graphs"
            );
            assert_eq!(dropped.workspace_bytes(), 0);
            assert_eq!(
                dropped.skip_reason(),
                Some(CudaGraphSkipReason::InsufficientBudget {
                    required_bytes: required,
                    available_bytes: required - 1,
                })
            );
        }

        // Once the matching graph KV cache is resident and reusable, pending KV drops to 0.
        let mut resident_reused = build();
        resident_reused.capacity = 64;
        resident_reused.batch = 1;
        resident_reused.graph_b1_cache = Some(
            SendStaticStepKvCache::try_new(resident_reused.model.new_static_cache(64).unwrap())
                .unwrap(),
        );
        assert_eq!(resident_reused.pending_graph_kv_bytes(64, 1), 0);
        assert_eq!(
            resident_reused.pending_graph_kv_bytes(64, 2),
            (resident_reused.model.static_kv_bytes(64) as u64) * 2
        );
    }
}
