//! Glimmer-specific seams of the ordinary causal provider. The tokenizer
//! expands media into absolute token ranges before admission; the decoder
//! consumes those ranges one frame pair at a time, within the same KV cache.
use super::*;
use crate::decode::batch::{BatchRequest, LanePrompts, PrefilledWave};
use crate::decode::{PrefixEntry, PrefixPrefill, PrefixSnapshot};
use crate::models::llama::{PromptTiles, GLIMMER_BLOCK};
use core_llm::glimmer as g;
use g::draft::{DraftPlan, DraftTier};

/// The pool of a CUDA device as a request has it, until the value drops.
///
/// It keeps the memory that the request frees. It otherwise hands that back at every device wait, so
/// that each decode step maps its buffers again. And it does not reuse memory opportunistically.
///
/// Admission accepts a request whose price is at most the memory that the driver has, after the pool
/// has handed back the idle memory that it can ([`LlamaProvider::request_memory`]). The idle memory
/// that stays lies between live tensors, as stored prefixes, and is in pieces: when admission counted
/// it, the 30B build needed 56 MB more than its price for a second long prompt.
///
/// The price counts live memory, and the pool can need more: how much depends on where it puts what.
/// With opportunistic reuse that differed between equal requests in two cases of five generated
/// layers, sometimes beyond the price, and in a pool of no more than admission asks for 2 of 30
/// processes ran out of memory. Without it each case had one peak in 8 processes, within the price.
/// That holds for a request or a group that runs alone, because one thread makes all its calls. Two
/// requests that overlap on the device do not repeat: the order in which their threads allocate and
/// free differs between runs, and with it their common peak, of live memory too. In three runs two
/// plain prompts for five generated layers took 98, 99 and 105 blocks of 32 MiB, with a price of 110.
/// A driver that refuses to turn this reuse off leaves requests with that risk.
///
/// That the price covers the pool is a measurement and no guarantee. With streamed layers
/// `tests/streamed.rs` compares the two for the prefill of five generated layers,
/// `tests/streamed/edge.rs` repeats some of those with the least memory that admission accepts, and
/// `tests/streamed_price.rs` for requests to the 30B builds: short and long text without and with
/// a draft, long texts beside the prefixes of earlier ones, two at the same time, one group of two
/// long prompts and one prompt with an image. For resident layers the kernel probe
/// (`glimmer_kernel_probe.py`) compares them, but its readings are from before opportunistic reuse
/// was turned off. An allocation that fails anyway ends a request to streamed layers with a typed
/// error, see [`LlamaProvider::shortage_error`].
#[cfg(feature = "cuda")]
pub(super) struct RequestPool {
    // Fields drop in this order: the memory goes back before reuse is on again.
    _kept: candle_quant_kernels::cuda_mempool::PoolRetention,
    _ordered: Option<candle_quant_kernels::cuda_mempool::ReuseInOrder>,
}

/// Open the [`RequestPool`] of `device`. `None` off CUDA and when the driver cannot keep memory.
#[cfg(feature = "cuda")]
pub(super) fn keep_pool(device: &Device) -> Option<RequestPool> {
    #[cfg(all(test, feature = "model-inference-proof"))]
    if crate::glimmer_phases::pool_released() {
        return None;
    }
    let pool = candle_quant_kernels::cuda_mempool::retain(device).map(|kept| RequestPool {
        _kept: kept,
        _ordered: candle_quant_kernels::cuda_mempool::reuse_in_order(device),
    });
    if device.is_cuda() && pool.as_ref().is_none_or(|pool| pool._ordered.is_none()) {
        static REFUSED: std::sync::Once = std::sync::Once::new();
        REFUSED.call_once(|| {
            tracing::warn!(
                "the CUDA driver refused a setting of the memory pool; \
                 Glimmer requests can run out of memory after admission"
            )
        });
    }
    pool
}
#[cfg(not(feature = "cuda"))]
pub(super) fn keep_pool(_: &Device) -> Option<()> {
    None
}

/// Check release admission and draft geometry using only metadata, before
/// validating adapter weights, opening a device or pricing a checkpoint.
pub(super) fn preflight(
    spec: &LoadSpec,
    raw: &Value,
    requested: Option<GlimmerMode>,
) -> CoreResult<(GlimmerPackage, GlimmerMode, Option<LoadMemoryEstimate>)> {
    let package = GlimmerPackage::parse(raw)?;
    let mode = crate::models::glimmer_source::qualified_mode(spec, package, requested)?;
    let draft = spec
        .draft_source
        .as_deref()
        .or(spec.block_draft_source.as_deref())
        .map(|path| draft_estimate(spec, Path::new(path), raw, true))
        .transpose()?;
    Ok((package, mode, draft))
}

/// Public estimates price the requested combination. The loader admits the
/// target and optional draft separately so it can report a capacity refusal.
pub(super) fn requested_estimate(
    mut target: LoadMemoryEstimate,
    draft: Option<LoadMemoryEstimate>,
) -> CoreResult<LoadMemoryEstimate> {
    let Some(draft) = draft else {
        return Ok(target);
    };
    let add = |a: u64, b| {
        a.checked_add(b)
            .ok_or_else(|| CoreError::Load("Glimmer combined load size overflow".into()))
    };
    target.host_required_bytes = add(target.host_required_bytes, draft.host_required_bytes)?;
    let (Some(device), Some(extra)) = (target.device_required_bytes, draft.device_required_bytes)
    else {
        return Err(CoreError::Load("missing Glimmer CUDA load estimate".into()));
    };
    target.device_required_bytes = Some(add(device, extra)?);
    target.payload_bytes = add(target.payload_bytes, draft.payload_bytes)?;
    target.source_bytes = add(target.source_bytes, draft.source_bytes)?;
    // DFlash2 is eager and shares the target's prefix cache budget.
    Ok(target)
}

pub(super) fn draft_estimate(
    spec: &LoadSpec,
    path: &Path,
    target: &Value,
    cuda: bool,
) -> CoreResult<LoadMemoryEstimate> {
    if !cuda
        || spec.draft_quantize.is_some()
        || spec.draft_lm_head_quantize.is_some()
        || (spec.draft_source.is_some() && spec.block_draft_source.is_some())
    {
        return Err(CoreError::Unsupported(
            "Glimmer requires one original DFlash2 draft on CUDA without requantization or a shadow head".into()
        ));
    }
    let variant = GlimmerPackage::parse(target)?.variant();
    let plan = g::draft::probe_draft(variant, core_llm::DecodeBackend::CandleCuda, path)?;
    draft_price(&plan)
}

fn draft_price(plan: &DraftPlan) -> CoreResult<LoadMemoryEstimate> {
    let device = crate::models::BlockDraft::glimmer_load_bytes(plan)
        .ok_or_else(|| CoreError::Load("Glimmer draft memory overflow".into()))?;
    Ok(LoadMemoryEstimate {
        payload_bytes: plan.payload_bytes(),
        // The original mapping and at most two copies of one import group.
        host_required_bytes: plan.load_bytes(),
        device_required_bytes: Some(device),
        source_bytes: plan.payload_bytes(),
        cast_copy_bytes: 0,
        quantized_copy_bytes: 0,
        graph_param_cache_bytes: 0,
        prefix_cache_bytes: 0,
    })
}

impl LlamaProvider {
    pub(super) fn attach_glimmer_draft(
        &mut self,
        spec: &LoadSpec,
        path: &Path,
        dedicated: bool,
    ) -> CoreResult<()> {
        let source = path.to_string_lossy().into_owned();
        let base = self
            .glimmer_base()
            .ok_or_else(|| CoreError::Load("missing sealed Glimmer source".into()))?;
        let verified =
            g::draft::verify_draft(spec, base, core_llm::DecodeBackend::CandleCuda, path)?;
        let model = crate::models::BlockDraft::load_glimmer(&verified, self.model.device())
            .map_err(|e| CoreError::Load(e.to_string()))?;
        let precision = match verified.plan().tier() {
            DraftTier::Bf16 => "bf16",
            DraftTier::Int4 => "int4-w4a16",
            DraftTier::Nvfp4 => "nvfp4-w4a16",
        };
        let draft = ResidentBlockDraft {
            glimmer: Some(verified),
            model,
            shadow_head: None,
            report: core_llm::DecodeDraft {
                source: source.clone(),
                format: "dflash2".into(),
                precision: precision.into(),
            },
        };
        self.record_block_draft(source, dedicated, Ok(draft));
        Ok(())
    }
}

/// Every resident v4 gate/up matrix owns its CUDA GGML padding. The streamed
/// window is priced separately by wave_bytes at its larger dense BF16 bound.
fn w8a16_overhead(matrices: usize) -> u64 {
    let padding = ggml_device_bytes(0, candle_core::quantized::GgmlDType::Q8_0)
        .expect("fixed CUDA GGML row padding fits u64");
    matrices as u64 * padding
}

fn w8a16_resident_overhead(resident_matrices: usize) -> u64 {
    // Staging removes resident projections, never the device's workspace.
    w8a16_overhead(resident_matrices) + crate::device::W8A16_WORKSPACE_BYTES as u64
}

/// The verified layout contains only source payload. Add CUDA-specific
/// scale padding, one shared workspace and bounded import copies here.
pub(super) fn packed_estimate(
    spec: &LoadSpec,
    plan: &g::source::Plan,
    adapter: Option<&ValidatedAdapter>,
) -> CoreResult<LoadMemoryEstimate> {
    use crate::modelopt::glimmer as nv;
    use g::source::Weights;
    let layout = plan.layout();
    let mut storage = layout.residency(spec, 1)?;
    if spec.layer_residency.is_sequential() && storage.staged_vision == 0 {
        storage.resident -= layout.vision;
        storage.staged_vision = layout.vision;
    }
    let (held, extra, copy) = match plan.weights() {
        Weights::Q8(map) => {
            let max = map.matrices().map(|m| m.packed_bytes()).max().unwrap_or(0);
            // Host U8 input, contiguous block copy and QTensor conversion.
            let resident = if spec.layer_residency.is_sequential() {
                0
            } else {
                map.matrices().count()
            };
            (3 * max, w8a16_resident_overhead(resident), max)
        }
        Weights::Int4(_) => (64 << 20, 0, 64 << 20),
        Weights::Nvfp4(map) => {
            let mut padding = 0;
            for (_, m) in map.matrices() {
                let (n, k) = m.dims();
                let raw = match m.format() {
                    core_llm::modelopt::glimmer::Format::MxFp8 => n * k + n * (k / 32),
                    _ => n * (k / 2) + n * (k / 16),
                };
                padding += nv::resident_bytes(m).saturating_sub(raw) as u64;
            }
            (64 << 20, padding + nv::WORKSPACE_BYTES as u64, 64 << 20)
        }
        _ => {
            return Err(CoreError::Unsupported(
                "expected packed Glimmer weights".into(),
            ))
        }
    };
    let overflow = || CoreError::Load("Glimmer load size overflow".into());
    let (host, source, cast) = adapter
        .map(|a| adapter_load_memory_bytes(a, true))
        .transpose()?
        .unwrap_or_default();
    let staging = plan
        .base()
        .shards()
        .map(|p| {
            std::fs::metadata(p)
                .map(|m| m.len())
                .map_err(CoreError::backend)
        })
        .collect::<CoreResult<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    let mut working = LoadWorkingSet::resident_payload(
        (storage.resident + extra)
            .checked_add(source)
            .ok_or_else(overflow)?,
        cast.checked_add((5 * 4 * g::NUM_LAYERS * g::HIDDEN_SIZE) as u64)
            .ok_or_else(overflow)?,
        copy,
        false,
    );
    working.held = host.checked_add(held).ok_or_else(overflow)?;
    let payload = layout.payload_bytes();
    let (host_required_bytes, device_required_bytes) =
        load_memory_requirements(payload, staging, 0, true, working).ok_or_else(overflow)?;
    Ok(LoadMemoryEstimate {
        payload_bytes: payload,
        host_required_bytes,
        device_required_bytes,
        prefix_cache_bytes: core_llm::requested_prefix_cache_bytes(
            core_llm::DecodeBackend::CandleCuda,
            spec.prefix_cache_bytes,
        ),
        source_bytes: working.source,
        cast_copy_bytes: working.cast,
        quantized_copy_bytes: working.copy,
        graph_param_cache_bytes: 0,
    })
}

pub(super) fn validate_snapshot(
    v: &Value,
    dir: &Path,
    cuda: bool,
    quantize: bool,
) -> CoreResult<g::Config> {
    let cfg = g::Config::parse(v)?;
    if !cuda || cfg.tier() != g::Tier::Bf16 || quantize {
        return Err(CoreError::Unsupported(
            "Glimmer requires its pinned BF16 checkpoint on CUDA".into(),
        ));
    }
    let read = |name: &str| {
        read_json(dir, name)
            .ok_or_else(|| CoreError::Load(format!("Glimmer missing or invalid {name}")))
    };
    g::Config::validate_generation(&read("generation_config.json")?)?;
    g::Config::validate_processor(&read("processor_config.json")?)?;
    let headers = admission::snapshot_tensor_headers_strict(dir)?;
    cfg.validate_tensors(headers.iter().map(|(name, header)| {
        (
            name.as_str(),
            header.dtype.as_str(),
            header.shape.as_slice(),
        )
    }))?;
    Ok(cfg)
}

impl LlamaProvider {
    /// Verified source identity, including the exact Q8 conversion when present.
    pub fn glimmer_base(&self) -> Option<&core_llm::adapter::glimmer::Base> {
        self.glimmer_vision
            .as_ref()
            .map(vision_tower::GlimmerTower::base)
    }

    /// Exact recipe selected by the loaded decoder.
    pub fn glimmer_mode(&self) -> Option<GlimmerMode> {
        match &self.model {
            Decoder::Causal(model) if self.architecture == Architecture::Glimmer => {
                Some(model.glimmer_mode())
            }
            _ => None,
        }
    }

    /// Effective layer and vision policies. Streaming the decoder also
    /// releases the vision tower after media projection.
    pub fn glimmer_residency(&self) -> Option<(core_llm::LayerResidency, core_llm::OffloadPolicy)> {
        let Decoder::Causal(model) = &self.model else {
            return None;
        };
        self.glimmer_vision.as_ref()?;
        Some(if model.is_sequential() {
            (
                core_llm::LayerResidency::Sequential,
                core_llm::OffloadPolicy::Sequential,
            )
        } else {
            (core_llm::LayerResidency::Resident, self.offload_policy)
        })
    }
    /// Transfer only the frozen text decoder and the seal that selected its shards.
    /// Drop all serving state before creating training buffers.
    pub(crate) fn into_glimmer_training_base(
        self,
    ) -> CoreResult<(CausalLm, core_llm::adapter::glimmer::Base)> {
        let (Decoder::Causal(model), Some(tower)) = (self.model, self.glimmer_vision) else {
            return Err(CoreError::Unsupported(
                "expected sealed Glimmer decoder".into(),
            ));
        };
        tower.ensure_unchanged()?;
        Ok((model, tower.base().clone()))
    }
}

/// The static cache reserves the requested generation plus the whole
/// speculative overrun. Leave room for the anchor in a local verification
/// block, and never reject a valid context just to reserve optional drafts.
pub(super) fn fit_decode_route(
    route: DecodeRoute,
    ceiling: u32,
    prompt: usize,
    max_new: u32,
) -> (DecodeRoute, u32) {
    let DecodeRoute::Engine { proposer, drafts } = route else {
        return (route, 0);
    };
    let spare = g::MAX_POSITION_EMBEDDINGS
        .saturating_sub(prompt.saturating_add(max_new as usize))
        .min(GLIMMER_BLOCK - 1);
    let limit = ceiling.min(spare as u32);
    if limit == 0 || drafts == 0 {
        return (DecodeRoute::PLAIN_ENGINE, 0);
    }
    (
        DecodeRoute::Engine {
            proposer,
            drafts: drafts.min(limit),
        },
        limit,
    )
}

// Each BF16 block has Q, gate, O, K, V, three MLP projections and
// four norms. While folding the last norm the raw layer, four FP32
// outputs and a temporary cast can coexist. The window is shared by
// all lanes, just like the staged vision tower.
const LAYER_BYTES: usize = 2
    * g::HIDDEN_SIZE
    * (3 * g::NUM_HEADS * g::HEAD_DIM
        + 2 * g::KV_HEADS * g::HEAD_DIM
        + 3 * g::INTERMEDIATE_SIZE
        + 4);

/// The five post-layer rows of a drafted prefill coexist with their concatenation until their tile
/// is committed to the draft ring.
const TAPPED_ROW_BYTES: usize = 2 * 5 * g::HIDDEN_SIZE * 2;
/// The FP32 rows of all heads that a layer's attention uses, and the FP32 rows that its MLP uses,
/// for each row of a tile.
const ATTENTION_ROW_BYTES: usize = 4 * 6 * g::NUM_HEADS * g::HEAD_DIM;
const MLP_ROW_BYTES: usize = 4 * 5 * g::INTERMEDIATE_SIZE;

fn wave_bytes(row: u64, lanes: usize, vision: u64, window: Option<usize>) -> Option<u64> {
    let active = window.unwrap_or(0).min(g::NUM_LAYERS);
    let staging = active * (LAYER_BYTES + 5 * 4 * g::HIDDEN_SIZE);
    row.checked_mul(lanes as u64)?
        .checked_add(vision)?
        .checked_add(staging as u64)
}

pub(super) fn request_bytes(
    model: &CausalLm,
    route: DecodeRoute,
    prompt: usize,
    max_new: u32,
    vision: u64,
) -> Option<u64> {
    wave_bytes(
        row_bytes(model, route, prompt, max_new)?,
        1,
        vision,
        model.host_stream_window(),
    )
}

/// A conservative upper bound on one live block. Folded GQA clamps the
/// score tile independently of context. Its mask is built in f32, then
/// cast; count four f32 score-sized buffers for mask, scores and softmax.
/// Only a wrapped local K/V view needs reassembly. Charge the residual and
/// FP32 norm temporaries beside gate/up, attention, logits, and vision even
/// though these operations execute serially.
///
/// Continuations need less than this: beside their output, their weight products hold at most
/// one copy of their input, as eight-bit activation codes or padded to 16 rows. A LoRA residual
/// stays within the factors' own per-row workspace, and [`attention_bytes`] or
/// [`packed_step_bytes`] covers their attention.
fn row_bytes(model: &CausalLm, route: DecodeRoute, prompt: usize, max_new: u32) -> Option<u64> {
    let step = route.drafts() as usize + 1;
    let total = prompt
        .checked_add(max_new as usize)?
        .checked_add(step - 1)?;
    let rows = prompt.min(GLIMMER_BLOCK).max(step);
    let attention = if model.packed_glimmer_cache().is_some() {
        packed_attention_bytes(rows, step, total)?
    } else {
        attention_bytes(rows, total, total)?
    };
    let scratch = rows * (4 * 12 * g::HIDDEN_SIZE + ATTENTION_ROW_BYTES + MLP_ROW_BYTES)
        + 4 * (step + 4) * g::VOCAB_SIZE;
    let tapped = if route.proposer() == ProposerKind::BlockDraft {
        rows * TAPPED_ROW_BYTES
    } else {
        0
    };
    let wrapped = (g::SLIDING_WINDOW - 1 + GLIMMER_BLOCK) * g::KV_HEADS * g::HEAD_DIM * 2 * 2;
    let bytes = model
        .static_kv_bytes(total)
        .checked_add(scratch)?
        .checked_add(attention)?
        .checked_add(wrapped)?
        .checked_add(tapped)?;
    // Factors stay resident even as base layers stream. Only the largest
    // per-projection scratch is live, once per concurrent row.
    (bytes as u64)
        .checked_add(model.glimmer_scratch)?
        .checked_add(
            model
                .glimmer_lora_workspace_per_row
                .checked_mul(rows as u64)?,
        )
}

/// The bytes that a pass over streamed layers holds between two layers for a tile of `rows` rows:
/// its hidden states, the outputs of `taps` layers for the draft, and its RoPE tables.
fn held_bytes(rows: usize, taps: usize) -> usize {
    rows * (2 * g::HIDDEN_SIZE * (1 + taps) + 2 * 4 * g::HEAD_DIM)
}

/// The bytes of [`row_bytes`] that are free while a layer runs, so that a pass may hold rows in
/// them. A layer finishes its attention before its MLP starts, and the price counts both. The MLP
/// rows are the smaller part. The tapped rows are free too: a pass counts them as held. A prompt
/// shorter than a tile has room for all of its rows.
fn free_bytes(drafted: bool) -> usize {
    let tapped = if drafted { TAPPED_ROW_BYTES } else { 0 };
    GLIMMER_BLOCK * (MLP_ROW_BYTES + tapped)
}

/// The bytes of [`batch_bytes`] that a pass may hold rows of each request in. The price has the
/// packed rows of the longest prompt for each request, and a wave never packs them.
fn free_wave_bytes(longest: usize) -> usize {
    2 * g::HIDDEN_SIZE * longest + free_bytes(false)
}

/// One layer's attention over `keys` of `total` positions: FP32 K and V,
/// including a possible contiguous materialization of strided batched views,
/// and four score tiles.
fn attention_bytes(rows: usize, keys: usize, total: usize) -> Option<usize> {
    let scores = (rows * g::NUM_HEADS)
        .checked_mul(keys)?
        .min((32 << 20).max(total.checked_mul(g::NUM_HEADS)?));
    keys.checked_mul(4 * g::KV_HEADS * g::HEAD_DIM)?
        .checked_add(scores * 4)?
        .checked_mul(4)
}

/// The larger of a prompt tile's attention, whose local layers see a window and whose global
/// layers decode one tile at a time, and [`packed_step_bytes`].
fn packed_attention_bytes(rows: usize, step: usize, total: usize) -> Option<usize> {
    let keys = total.min(g::SLIDING_WINDOW - 1 + GLIMMER_BLOCK);
    Some(attention_bytes(rows, keys, total)?.max(packed_step_bytes(step, total)?))
}

/// A continuation of `step` rows over a packed global cache of `total` positions holds the partial
/// states of one launch. It reads the cache in place.
fn packed_step_bytes(step: usize, total: usize) -> Option<usize> {
    // Left padding moves a sequence's chunks by at most one.
    let keys = total.checked_add(candle_quant_kernels::decode_attention::DECODE_ATTN_CHUNK - 1)?;
    let rows = step.min(candle_quant_kernels::block_gemv::MAX_ROWS);
    Some(candle_quant_kernels::decode_attention_workspace_bytes(
        1,
        g::NUM_HEADS,
        rows,
        keys,
        g::HEAD_DIM,
    ))
}

impl LlamaProvider {
    pub(super) fn glimmer_workspace(
        &self,
        prompt: &g::Prompt<'_>,
        req: &TextLlmRequest,
    ) -> CoreResult<u64> {
        let Some(n) = prompt
            .media
            .iter()
            .map(|m| m.grid.height * m.grid.width)
            .max()
        else {
            return Ok(0);
        };
        let tower = self
            .glimmer_vision
            .as_ref()
            .ok_or_else(|| CoreError::Load("Glimmer missing vision encoder".into()))?;
        // One pair at a time, including both FP32 bilinear gather tensors
        // [patches,4,D], projection and expansion, and the bounded score tile.
        // Four FP32 expansion rows cover the BF16 residual intermediates,
        // FP32 GELU input/output, and matmul plus bias (these run serially).
        // Include the largest temporary FP32 weight/bias once per tower.
        let scores = (n * g::VISION_HEADS * n.min(GLIMMER_BLOCK)).min(32 << 20);
        let elements = n
            * (16 * g::VISION_HIDDEN_SIZE
                + 4 * g::VISION_INTERMEDIATE_SIZE
                + 2 * g::PATCH_FEATURES
                + g::HIDDEN_SIZE);
        Ok(tower
            .load_bytes()
            .saturating_add(crate::models::glimmer_vision::PROJECTION_SCRATCH_BYTES)
            .saturating_add(request_media_workspace_bytes(&req.messages)?)
            .saturating_add(((elements + 4 * scores) * 4) as u64))
    }

    /// The prefill of one request over its [`Tiles`], capturing `planned`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn glimmer_prefill(
        &self,
        model: &CausalLm,
        cache: &mut StepKvCache,
        restored: PrefixRestoreOutcome,
        ids: &[i32],
        prompt: &g::Prompt<'_>,
        planned: &[PlannedBoundary],
        want_hidden: bool,
        mut draft: Option<&mut BlockDraftProposer<'_>>,
    ) -> CoreResult<PrefixPrefill> {
        let reused = restored.restored.as_ref().map_or(0, |r| r.reused);
        if let Some(bd) = draft.as_mut() {
            bd.begin_glimmer_prefill(
                reused,
                restored
                    .restored
                    .as_ref()
                    .and_then(|r| r.block_draft.as_ref()),
            )
            .map_err(to_core)?;
        }
        #[cfg(test)]
        if let Some(ctx) = draft.as_ref().and_then(|b| b.context()) {
            crate::glimmer_witness::update(|c| {
                c.restored = (cache.offset(), ctx.next_position(), ctx.rows())
            });
        }
        let tower = if prompt.media.is_empty() {
            None
        } else {
            self.glimmer_vision.as_ref()
        };
        let guard = tower
            .filter(|_| self.offload_policy.is_sequential() || model.is_sequential())
            .map(|t| t.release_guard(model.device()));
        let vision = tower.map(|t| t.get_glimmer()).transpose()?;
        let (logits, hidden, boundaries, capture_time) = prefill(
            model,
            cache,
            reused,
            ids,
            &prompt.media,
            vision.as_deref(),
            planned,
            want_hidden,
            None,
            draft,
        )?;
        drop(vision);
        if let Some(guard) = guard {
            guard.finish()?;
        }
        Ok(PrefixPrefill {
            logits,
            hidden,
            reused,
            fed_tokens: ids.len() - reused,
            mtp: None,
            block_draft: None,
            boundary: None,
            boundaries,
            matched_kind: restored.restored.map(|r| r.kind),
            proposer_skipped_longer: restored.proposer_skipped_longer,
            restore_time: restored.restore_time,
            capture_time,
        })
    }
}

/// The length of the text before the first image or video delimiter, including any
/// frame timestamp. The prefix cache never keys a visual state by placeholder IDs.
pub(super) fn pre_vision_len(ids: &[i32]) -> usize {
    ids.iter()
        .position(|&id| matches!(id as u32, g::IMAGE_START | g::VIDEO_START))
        .unwrap_or(0)
}

/// Near-tail snapshots, which stay on the tile grid ([`tile_boundaries`]).
pub(super) const TILE_NEAR_TAIL: NearTailConfig = NearTailConfig {
    min_span: 256,
    margin: 64,
    align: GLIMMER_BLOCK,
    window: 128,
};

/// The boundaries of a request, the bytes of a snapshot at each, and what admission made of them.
pub(super) type Admitted = (
    core_llm::BoundaryPlan,
    Vec<(PlannedBoundary, u64)>,
    core_llm::prefix::PlannedAdmission,
);

/// The admission of a request that stores no prefix, with what is available after the evictions for it.
pub(super) fn without_snapshots(available: u64) -> Admitted {
    let admission = core_llm::prefix::PlannedAdmission {
        admission: core_llm::PrefixAdmission {
            available,
            snapshot: false,
        },
        kept: Vec::new(),
        evicted_entries: 0,
        fallback: None,
    };
    (Default::default(), Vec::new(), admission)
}

/// Whether a request for `required` bytes gives up storing its snapshots: they do not fit beside it in
/// `available`, and it may not evict for them.
pub(super) fn gives_up<T>(
    evict: bool,
    required: u64,
    snapshots: &[(T, u64)],
    available: u64,
) -> bool {
    let bytes = snapshots.iter().map(|(_, bytes)| *bytes);
    !evict && bytes.fold(required, u64::saturating_add) > available
}

/// Admit a request for `required` bytes, beside the prefixes that it may store, with what the driver
/// has after evictions.
///
/// `admit` evicts prefixes for it and counts the bytes of their tensors as available. But a block of
/// the pool that another tensor also touches stays, so `measure` then reads what there is. If that is
/// too little, `admit` runs again with it: it evicts more, or gives up snapshots. Its second argument
/// is whether it may evict for snapshots.
///
/// Nothing is evicted when no eviction can make the request fit, as [`DriverMemory::most`] says. An
/// unchanged reading alone does not say that, because two prefixes can share a block. `admit` evicts
/// nothing either when all tensors together are smaller than the shortfall. Their blocks can still be
/// larger, so then `drop_all` drops every prefix.
pub(super) fn admit_measured(
    required: u64,
    admit: impl Fn(u64, bool) -> CoreResult<Admitted>,
    drop_all: impl Fn(),
    measure: impl Fn() -> CoreResult<DriverMemory>,
) -> CoreResult<Admitted> {
    let mut memory = measure()?;
    loop {
        let available = memory.available;
        if required > memory.most {
            return Ok(without_snapshots(available));
        }
        let mut admitted = admit(available, memory.rises)?;
        let (_, costs, admission) = &mut admitted;
        let promised = admission.admission.available;
        if promised == available {
            if required <= available {
                return Ok(admitted);
            }
            drop_all();
        }
        memory = measure()?;
        let kept = costs.iter().filter(|(b, _)| admission.kept.contains(b));
        let needed = kept.fold(required, |sum, (_, bytes)| sum.saturating_add(*bytes));
        if promised > available && memory.available >= needed {
            admission.admission.available = promised.min(memory.available);
            return Ok(admitted);
        }
    }
}

/// Move each prefix boundary down to a multiple of [`GLIMMER_BLOCK`], or drop it.
///
/// cuBLAS rounds by row count, so a prompt row's bits depend on the tile it is in. With
/// snapshots only between whole tiles, a prefill ends its [`Tiles`] at the same positions
/// whatever it captures or restores, and so does a wave, which neither reads nor fills the
/// prefix cache. A prompt reads up to 255 more tokens again than with exact boundaries.
pub(super) fn tile_boundaries(candidates: BoundaryCandidates) -> BoundaryCandidates {
    let floor = |at: Option<usize>| {
        at.map(|p| p / GLIMMER_BLOCK * GLIMMER_BLOCK)
            .filter(|&p| p > 0)
    };
    let shared_root = floor(candidates.shared_root);
    // The plan skips a shared root at the end of the conversation, as one of the only message.
    // One that merely shares its tile is still the protected root of other conversations.
    let conversation_end = floor(candidates.conversation_end).filter(|_| {
        candidates.shared_root == candidates.conversation_end
            || shared_root != floor(candidates.conversation_end)
    });
    BoundaryCandidates {
        document: floor(candidates.document),
        shared_root,
        prev_message: floor(candidates.prev_message),
        conversation_end,
        conversation_lasts: candidates.conversation_lasts,
    }
}

/// The first position at or after `end` where the draft context is read: the
/// next boundary [`prefill`] captures (none past `first`, the first media
/// token), else the end of the prompt.
fn draft_read_at(planned: &[PlannedBoundary], first: usize, end: usize, prompt: usize) -> usize {
    planned
        .iter()
        .map(|p| p.position)
        .filter(|p| (end..=first).contains(p))
        .min()
        .unwrap_or(prompt)
}

/// Where the tiles of one prompt end, in order.
///
/// Text before the first media item ends its tiles at multiples of [`GLIMMER_BLOCK`] and at
/// that item. Every later media item or run of text starts a tile of its own and is cut every
/// [`GLIMMER_BLOCK`] rows from there. No snapshot lies past the start of the first item, so
/// every prefill computes those rows itself. A captured or restored boundary also ends a tile,
/// but [`tile_boundaries`] puts all of them where one ends already, so the tiles depend on the
/// prompt alone.
#[derive(Clone)]
struct Cuts<'a> {
    prompt: usize,
    /// The items not yet reached.
    media: &'a [g::Media<'a>],
    /// Start of the first item, else the end of the prompt.
    first: usize,
    cursor: usize,
    /// End of the item that `cursor` is in.
    item: Option<usize>,
}

impl<'a> Cuts<'a> {
    fn new(prompt: usize, media: &'a [g::Media<'a>], cursor: usize) -> CoreResult<Self> {
        let first = media.first().map_or(prompt, |m| m.tokens.start);
        if cursor >= prompt || cursor > first {
            return Err(CoreError::InvalidRequest(
                "Glimmer invalid restored range".into(),
            ));
        }
        Ok(Self {
            prompt,
            media,
            first,
            cursor,
            item: None,
        })
    }

    /// The end of the next tile and the item that starts with it, or `None` after the last.
    fn next(
        &mut self,
        planned: &[PlannedBoundary],
    ) -> CoreResult<Option<(usize, Option<&'a g::Media<'a>>)>> {
        let start = self.cursor;
        if start == self.prompt {
            return if self.media.is_empty() {
                Ok(None)
            } else {
                Err(CoreError::InvalidRequest(
                    "Glimmer media outside prompt".into(),
                ))
            };
        }
        let mut begun = None;
        if let Some((m, rest)) = self
            .media
            .split_first()
            .filter(|(m, _)| self.item.is_none() && m.tokens.start == start)
        {
            if m.tokens.is_empty() || m.tokens.end > self.prompt {
                return Err(CoreError::InvalidRequest(
                    "Glimmer mismatched perception token count".into(),
                ));
            }
            self.item = Some(m.tokens.end);
            self.media = rest;
            begun = Some(m);
        }
        let end = if let Some(end) = self.item {
            let cut = end.min(start + GLIMMER_BLOCK);
            self.item = Some(end).filter(|&end| end > cut);
            cut
        } else {
            planned
                .iter()
                .map(|p| p.position)
                .filter(|&p| p > start && p <= self.first)
                .chain([self.prompt, start + GLIMMER_BLOCK])
                .chain(self.media.first().map(|m| m.tokens.start))
                .min()
                .unwrap_or(start)
        };
        if end <= start {
            return Err(CoreError::InvalidRequest(
                "Glimmer overlapping media ranges".into(),
            ));
        }
        self.cursor = end;
        Ok(Some((end, begun)))
    }

    /// How many of the next tiles one pass over the layers runs: as many as fit `free` bytes, each
    /// with the rows of `taps(its end)` layers beside it, but at least one. Zero after the last.
    fn pass(
        &self,
        planned: &[PlannedBoundary],
        free: usize,
        taps: impl Fn(usize) -> usize,
    ) -> CoreResult<usize> {
        let (mut ahead, mut tiles, mut held) = (self.clone(), 0, 0);
        loop {
            let start = ahead.cursor;
            let Some((end, _)) = ahead.next(planned)? else {
                return Ok(tiles);
            };
            held += held_bytes(end - start, taps(end));
            if tiles > 0 && held > free {
                return Ok(tiles);
            }
            tiles += 1;
        }
    }
}

/// The tiles of one prompt as embeddings, cut by [`Cuts`].
struct Tiles<'a> {
    ids: &'a [i32],
    cuts: Cuts<'a>,
    /// Rows of the item that the next tile is in.
    features: Option<Tensor>,
}

impl<'a> Tiles<'a> {
    fn new(ids: &'a [i32], media: &'a [g::Media<'a>], cursor: usize) -> CoreResult<Self> {
        Ok(Self {
            ids,
            cuts: Cuts::new(ids.len(), media, cursor)?,
            features: None,
        })
    }

    /// Embeddings `[1, rows, hidden]` of the next tile, or `None` after the last. An item is
    /// projected when its first tile is due, and its rows are kept until its last.
    fn next(
        &mut self,
        model: &CausalLm,
        vision: Option<&crate::models::glimmer_vision::Vision>,
        planned: &[PlannedBoundary],
        projections: Option<&mut Vec<Tensor>>,
    ) -> CoreResult<Option<Tensor>> {
        crate::decode::cancel::check_canceled().map_err(to_core)?;
        let start = self.cuts.cursor;
        let Some((end, begun)) = self.cuts.next(planned)? else {
            return Ok(None);
        };
        if let Some(m) = begun {
            let vision =
                vision.ok_or_else(|| CoreError::Load("Glimmer missing perception tower".into()))?;
            let features = vision.encode(m)?;
            if features.dims() != [m.tokens.len(), model.config().hidden_size as usize] {
                return Err(CoreError::InvalidRequest(
                    "Glimmer mismatched perception token count".into(),
                ));
            }
            if let Some(rows) = projections {
                rows.push(features.clone());
            }
            self.features = Some(features.unsqueeze(0).map_err(|e| to_core(e.into()))?);
        }
        if let Some(rows) = &self.features {
            // The rows of the item end where it ends.
            let left = self.cuts.item.unwrap_or(end) - start;
            let tile = rows
                .dim(1)
                .and_then(|all| rows.narrow(1, all - left, end - start))
                .map_err(|e| to_core(e.into()))?;
            if self.cuts.item.is_none() {
                self.features = None;
            }
            return Ok(Some(tile));
        }
        crate::primitives::input_ids(&self.ids[start..end], model.device())
            .and_then(|ids| model.embed(&ids))
            .map(Some)
            .map_err(to_core)
    }
}

/// What a prefill tile leaves: its rows after the last layer, the rows that a draft reads, and the
/// snapshot at its end.
struct RanTile {
    hidden: Tensor,
    taps: Option<Tensor>,
    snapshot: Option<PrefixEntry>,
}

/// Run consecutive tiles through the layers in one pass. `taps[t]` are the layers that a draft reads
/// of tile `t`, and `snapshots[t]` is the end of tile `t` if a prefix is captured there.
fn run_tiles(
    model: &CausalLm,
    cache: &mut StepKvCache,
    tiles: Vec<Tensor>,
    taps: &[&[usize]],
    snapshots: &[Option<usize>],
    capture: &mut Duration,
) -> crate::Result<Vec<RanTile>> {
    if let [tile] = &tiles[..] {
        let (hidden, taps) = if taps[0].is_empty() {
            (model.prefill_tile(tile, cache)?, None)
        } else {
            let (h, taps) = model.prefill_tapped_tile(tile, cache, taps[0])?;
            (h, Some(taps))
        };
        let started = std::time::Instant::now();
        let snapshot = snapshots[0].map(|end| cache.snapshot(end)).transpose()?;
        *capture += started.elapsed();
        return Ok(vec![RanTile {
            hidden,
            taps,
            snapshot,
        }]);
    }
    // While a later layer runs an earlier tile, the first layers have run past its end. So each
    // layer copies its part of a snapshot, and keeps its tapped rows, right after the tile.
    // The room for the snapshots exists from before the first layer on. Made between the layers it
    // would keep the CUDA pool from reusing the memory that a layer frees.
    let started = std::time::Instant::now();
    let mut rooms: Vec<_> = snapshots
        .iter()
        .map(|end| end.map(|end| cache.snapshot_room(end)).transpose())
        .collect::<crate::Result<_>>()?;
    *capture += started.elapsed();
    let mut tapped: Vec<Vec<Tensor>> = vec![Vec::new(); tiles.len()];
    let mut after = |layer: usize, t: usize, rows: &Tensor, cache: &StepKvCache| {
        if taps[t].contains(&layer) {
            tapped[t].push(rows.clone());
        }
        if let Some(room) = &mut rooms[t] {
            let started = std::time::Instant::now();
            cache.fill_snapshot_room(layer, &mut room[layer])?;
            *capture += started.elapsed();
        }
        Ok(())
    };
    let cancel = crate::decode::cancel::current_cancel().unwrap_or_default();
    let mut ran = model.prefill_tiles(vec![PromptTiles {
        tiles,
        cache: &mut *cache,
        cancel: &cancel,
        after: Some(&mut after),
    }])?;
    let hidden = ran.pop().expect("one prompt")?;
    let kept = tapped.into_iter().zip(rooms);
    let mut done = Vec::with_capacity(hidden.len());
    for (t, (hidden, (tapped, room))) in hidden.into_iter().zip(kept).enumerate() {
        done.push(RanTile {
            hidden,
            taps: (!tapped.is_empty())
                .then(|| Tensor::cat(&tapped, 2))
                .transpose()?,
            snapshot: room
                .zip(snapshots[t])
                .map(|(room, end)| cache.snapshot_of(room, end)),
        });
    }
    Ok(done)
}

/// Prefill `ids[cursor..]` in the tiles of [`Cuts`]. A resident decoder runs one tile per pass.
/// Streamed layers are read from disk in every pass, so a pass then takes as many tiles as the
/// price of the request holds the rows of.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prefill(
    model: &CausalLm,
    cache: &mut StepKvCache,
    cursor: usize,
    ids: &[i32],
    media: &[g::Media<'_>],
    vision: Option<&crate::models::glimmer_vision::Vision>,
    planned: &[PlannedBoundary],
    want_hidden: bool,
    projections: Option<&mut Vec<Tensor>>,
    draft: Option<&mut BlockDraftProposer<'_>>,
) -> CoreResult<(Tensor, Option<Tensor>, Vec<Boundary>, Duration)> {
    let free = if model.is_sequential() {
        free_bytes(draft.is_some())
    } else {
        0
    };
    prefill_within(
        free,
        model,
        cache,
        cursor,
        ids,
        media,
        vision,
        planned,
        want_hidden,
        projections,
        draft,
    )
}

/// [`prefill`] whose passes hold rows in at most `free` bytes, but always one tile.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prefill_within(
    free: usize,
    model: &CausalLm,
    cache: &mut StepKvCache,
    cursor: usize,
    ids: &[i32],
    media: &[g::Media<'_>],
    vision: Option<&crate::models::glimmer_vision::Vision>,
    planned: &[PlannedBoundary],
    want_hidden: bool,
    mut projections: Option<&mut Vec<Tensor>>,
    mut draft: Option<&mut BlockDraftProposer<'_>>,
) -> CoreResult<(Tensor, Option<Tensor>, Vec<Boundary>, Duration)> {
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let mut capture = Duration::ZERO;
    let mut snapshots = Vec::new();
    let mut hidden = Vec::new();
    let mut last = None;
    let mut tiles = Tiles::new(ids, media, cursor)?;
    let first = tiles.cuts.first;
    let tap_layers = draft
        .as_ref()
        .map_or(Vec::new(), |d| d.tap_layers().to_vec());
    loop {
        crate::decode::cancel::check_canceled().map_err(to_core)?;
        // The layers whose rows the draft reads of the tile that ends at `end`.
        let taps_at = |end: usize| match &draft {
            Some(d) if d.needs_glimmer_tile(end, draft_read_at(planned, first, end, ids.len())) => {
                &tap_layers[..]
            }
            _ => &[],
        };
        let count = tiles.cuts.pass(planned, free, |end| taps_at(end).len())?;
        if count == 0 {
            break;
        }
        let mut pass = Vec::with_capacity(count);
        let (mut spans, mut taps, mut boundaries) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..count {
            let start = tiles.cuts.cursor;
            let tile = tiles.next(model, vision, planned, projections.as_deref_mut())?;
            pass.push(tile.expect("a counted tile"));
            let end = tiles.cuts.cursor;
            spans.push(start..end);
            taps.push(taps_at(end));
            boundaries.push(planned.iter().find(|p| p.position == end && end <= first));
        }
        let ends: Vec<_> = boundaries.iter().map(|b| b.map(|p| p.position)).collect();
        let ran = run_tiles(model, cache, pass, &taps, &ends, &mut capture).map_err(to_core)?;
        for ((span, boundary), ran) in spans.into_iter().zip(boundaries).zip(ran) {
            if span.end == ids.len() {
                last = Some(model.last_position_logits(&ran.hidden).map_err(to_core)?);
            }
            if let Some(bd) = draft.as_mut() {
                #[cfg(test)]
                if span.end == ids.len() {
                    crate::glimmer_witness::update(|c| c.projected_tiles += 1);
                }
                let read_at = draft_read_at(planned, first, span.end, ids.len());
                bd.append_glimmer_tile(span, ran.taps.as_ref(), read_at)
                    .map_err(to_core)?;
            } else if want_hidden {
                hidden.push(ran.hidden);
            }
            if let (Some(p), Some(entry)) = (boundary, ran.snapshot) {
                snapshots.push(Boundary::new(p.position, entry, p.kind, p.protected));
                if let Some(bd) = draft.as_mut() {
                    let started = std::time::Instant::now();
                    bd.capture_glimmer_boundary().map_err(to_core)?;
                    capture += started.elapsed();
                }
            }
        }
    }
    let hidden = (!hidden.is_empty())
        .then(|| model.normed_hidden(&Tensor::cat(&hidden, 1)?))
        .transpose()
        .map_err(to_core)?;
    Ok((
        last.ok_or_else(|| CoreError::InvalidRequest("empty Glimmer prefill".into()))?,
        hidden,
        snapshots,
        capture,
    ))
}

impl ConstraintMask for g::Mask<'_> {
    fn allowed(&mut self) -> &[bool] {
        self.allowed()
    }
    fn allowed_packed_cached(
        &mut self,
        vocab: usize,
    ) -> (std::borrow::Cow<'_, [u32]>, Option<u64>, bool) {
        self.allowed_packed_cached(vocab)
    }
    fn accept(&mut self, id: i32) {
        self.accept(id)
    }
}
impl RewindableConstraintMask for g::Mask<'_> {
    fn checkpoint(&self) -> usize {
        self.checkpoint()
    }
    fn rewind(&mut self, pos: usize) {
        self.rewind(pos)
    }
    fn forced_tokens(&mut self, max: usize) -> Vec<i32> {
        self.forced_tokens(max)
    }
}

/// The prompts of a wave in [`LlamaProvider::glimmer_wave_prefill`].
struct WavePrompts<'a> {
    model: &'a CausalLm,
    tiles: Vec<Tiles<'a>>,
    /// The perception tower, read when a prompt with media first needs it.
    vision:
        &'a dyn Fn() -> CoreResult<Option<std::sync::Arc<crate::models::glimmer_vision::Vision>>>,
    failed: &'a mut [Option<CoreError>],
    /// The bytes that a pass over streamed layers may hold rows of each request in.
    free: usize,
}

impl LanePrompts for WavePrompts<'_> {
    fn next_tile(&mut self, i: usize, _: usize) -> crate::Result<Option<Tensor>> {
        let tiles = &mut self.tiles[i];
        let vision = if tiles.cuts.first < tiles.ids.len() {
            (self.vision)()
        } else {
            Ok(None)
        };
        match vision.and_then(|v| tiles.next(self.model, v.as_deref(), &[], None)) {
            Ok(tile) => Ok(tile),
            Err(error) => {
                self.failed[i] = Some(error);
                Ok(None)
            }
        }
    }

    /// With an invalid media range the request goes on one tile at a time, until
    /// [`Self::next_tile`] reaches the range and ends that request alone.
    fn pass_tiles(&self, i: usize) -> crate::Result<usize> {
        let free = if self.model.is_sequential() {
            self.free
        } else {
            0
        };
        Ok(self.tiles[i].cuts.pass(&[], free, |_| 0).unwrap_or(1))
    }

    fn end(&mut self, i: usize, error: crate::Error) -> crate::Result<()> {
        self.failed[i] = Some(to_core(error));
        Ok(())
    }
}

/// Whether `error` says that CUDA or cuBLAS had no memory. The kernels pass on the error of the
/// driver as text only, so the text decides.
fn is_shortage(error: &CoreError) -> bool {
    let text = error.to_string();
    ["CUDA_ERROR_OUT_OF_MEMORY", "CUBLAS_STATUS_ALLOC_FAILED"]
        .iter()
        .any(|code| text.contains(code))
}

impl LlamaProvider {
    /// The memory that a request to this model may count on. For Glimmer on CUDA that is what the
    /// driver has: see [`keep_pool`].
    pub(super) fn request_memory(&self) -> CoreResult<u64> {
        let devices = self.model.all_devices();
        if self.architecture == Architecture::Glimmer && self.model.device().is_cuda() {
            return driver_memory(&devices, 0).map(|memory| memory.available);
        }
        request_available_memory_for_devices(&devices)
    }

    /// Admit a Glimmer request with [`admit_measured`]. Off CUDA the bytes of an evicted prefix are
    /// available at once. A group evicts nothing: what does not fit into it runs alone, and is then
    /// admitted here.
    pub(super) fn admit_glimmer(
        &self,
        required: u64,
        admit: impl Fn(u64, bool) -> CoreResult<Admitted>,
    ) -> CoreResult<Admitted> {
        if !self.model.device().is_cuda() {
            return admit(self.request_memory()?, true);
        }
        let stored = || self.prefix_cache().resident_bytes();
        let drop_all = || {
            let all = stored();
            self.prefix_cache().reclaim_for(all, 0);
        };
        let measure = || driver_memory(&self.model.all_devices(), stored());
        admit_measured(required, admit, drop_all, measure)
    }

    /// The typed error of an admitted request to a decoder with streamed layers that ended because
    /// CUDA had no memory for an allocation. `required` is the price that admitted it. Every other
    /// error stays as it is.
    ///
    /// During the prefill the client has received nothing. During decoding it may already have
    /// received tokens. They are the tokens of the full answer, which this error cuts short.
    pub(super) fn shortage_error(
        &self,
        error: CoreError,
        prompt_tokens: usize,
        max_new_tokens: u32,
        required: u64,
    ) -> CoreError {
        let streamed = matches!(&self.model, Decoder::Causal(m) if m.is_sequential());
        let glimmer = self.architecture == Architecture::Glimmer;
        if !(streamed && glimmer && is_shortage(&error)) {
            return error;
        }
        tracing::warn!(%error, "the request ran out of CUDA memory");
        let available = self.request_memory();
        CoreError::RequestResourceExhausted(core_llm::RequestResourceExhausted {
            // Admission had accepted it.
            mid_request: true,
            prompt_tokens,
            max_new_tokens,
            max_context_tokens: self.descriptor.capabilities.max_context_tokens,
            required_bytes: required,
            available_bytes: available.unwrap_or(0),
        })
    }

    /// Prefill a wave with the [`Tiles`] of each request alone. `failed[i]` receives an error
    /// that ends sequence `i` only.
    pub(super) fn glimmer_wave_prefill(
        &self,
        model: &CausalLm,
        lanes: &[BatchRequest],
        prompts: &[&g::Prompt<'_>],
        failed: &mut [Option<CoreError>],
        (cancels, cancel): (&[crate::decode::CancelFlag], &crate::decode::CancelFlag),
    ) -> crate::Result<PrefilledWave> {
        let tower = self
            .glimmer_vision
            .as_ref()
            .filter(|_| prompts.iter().any(|p| !p.media.is_empty()));
        let guard = tower
            .filter(|_| self.offload_policy.is_sequential() || model.is_sequential())
            .map(|t| t.release_guard(model.device()));
        core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
        let mut wave = WavePrompts {
            model,
            tiles: lanes
                .iter()
                .zip(prompts)
                .map(|(lane, p)| Tiles::new(&lane.prompt_ids, &p.media, 0))
                .collect::<CoreResult<_>>()
                .map_err(|e| crate::Error::Msg(e.to_string()))?,
            vision: &|| tower.map(|t| t.get_glimmer()).transpose(),
            failed,
            free: free_wave_bytes(lanes.iter().map(|l| l.prompt_ids.len()).max().unwrap_or(0)),
        };
        let prefilled = PrefilledWave::new(model, lanes, &mut wave, cancels, cancel)?;
        if let Some(guard) = guard {
            guard
                .finish()
                .map_err(|e| crate::Error::Msg(e.to_string()))?;
        }
        Ok(prefilled)
    }

    /// A packed row for the per-position inspection APIs. No prefill needs this full row.
    pub(super) fn glimmer_embeds(
        &self,
        model: &CausalLm,
        prompt: &g::Prompt<'_>,
        req: &TextLlmRequest,
    ) -> CoreResult<Tensor> {
        let _scope = crate::decode::cancel::cancel_scope(&req.cancel);
        let tower = self
            .glimmer_vision
            .as_ref()
            .filter(|_| !prompt.media.is_empty());
        let guard = tower
            .filter(|_| self.offload_policy.is_sequential() || model.is_sequential())
            .map(|t| t.release_guard(model.device()));
        let vision = tower.map(|t| t.get_glimmer()).transpose()?;
        let row = Tensor::zeros(
            (prompt.ids.len(), model.config().hidden_size as usize),
            model.compute_dtype(),
            model.device(),
        )
        .map_err(|e| to_core(e.into()))?;
        for (i, block) in prompt.ids.chunks(GLIMMER_BLOCK).enumerate() {
            crate::decode::cancel::check_canceled().map_err(to_core)?;
            let input = Tensor::from_slice(block, (1, block.len()), model.device())
                .map_err(|e| to_core(e.into()))?;
            let e = model.embed(&input).map_err(to_core)?;
            row.slice_set(
                &e.squeeze(0).map_err(|e| to_core(e.into()))?,
                0,
                i * GLIMMER_BLOCK,
            )
            .map_err(|e| to_core(e.into()))?;
        }
        for media in &prompt.media {
            let features = vision
                .as_ref()
                .ok_or_else(|| CoreError::Load("Glimmer missing vision tower".into()))?
                .encode(media)?;
            if features.dim(0).map_err(|e| to_core(e.into()))? != media.tokens.len() {
                return Err(CoreError::InvalidRequest(
                    "wrong number of Glimmer visual tokens".into(),
                ));
            }
            row.slice_set(
                &features.contiguous().map_err(|e| to_core(e.into()))?,
                0,
                media.tokens.start,
            )
            .map_err(|e| to_core(e.into()))?;
        }
        drop(vision);
        if let Some(guard) = guard {
            guard.finish()?;
        }
        Ok(row)
    }
}

/// Left-padding uses the largest prompt and budget for every lane. A wave needs
/// less than this: it multiplies one lane's tile at a time, straight into the
/// wave cache, without masks, and of the packed rows it holds at most one media item
/// per lane and the tiles of one pass: a single one, or with streamed layers as many
/// as [`WavePrompts`] fits. The inspection APIs keep the full packed row.
/// Compaction replaces a single K or V buffer at a time. The largest such buffer
/// is a global layer.
pub(super) fn batch_bytes(
    model: &CausalLm,
    prompt: usize,
    max_new: u32,
    lanes: usize,
    vision: u64,
) -> Option<u64> {
    let total = prompt.checked_add(max_new as usize)?;
    let packed = prompt.checked_mul(g::HIDDEN_SIZE * 2)?;
    let compact = total.checked_mul(g::KV_HEADS * g::HEAD_DIM * 2)?;
    let mask = prompt
        .checked_mul(GLIMMER_BLOCK.min(prompt))?
        .min(32 << 20)
        .checked_mul(10)?;
    let row = row_bytes(model, DecodeRoute::Reference, prompt, max_new)?
        .checked_add(packed.checked_add(compact)?.checked_add(mask)? as u64)?;
    wave_bytes(row, lanes, vision, model.host_stream_window())
}

impl LlamaProvider {
    /// Admit a request for the logits of `p` and then `run` it, with the pool and the errors of
    /// any other request.
    pub(super) fn glimmer_inspection<T>(
        &self,
        model: &CausalLm,
        p: &g::Prompt<'_>,
        req: &TextLlmRequest,
        run: impl FnOnce() -> CoreResult<T>,
    ) -> CoreResult<T> {
        crate::decode::cancel::check_canceled().map_err(to_core)?;
        let max = self.descriptor.capabilities.max_context_tokens;
        generate::validate_context_window(max, p.ids.len(), 0)?;
        let bytes = batch_bytes(model, p.ids.len(), 0, 1, self.glimmer_workspace(p, req)?)
            .and_then(|n| n.checked_add((16 * g::VOCAB_SIZE * 16) as u64))
            .ok_or_else(|| CoreError::InvalidRequest("inspection memory overflow".into()))?;
        let (.., admitted) = self.admit_glimmer(bytes, |available, _| {
            let available = self.prefix_cache().reclaim_for(bytes, available);
            Ok(without_snapshots(available))
        })?;
        let available = admitted.admission.available;
        core_llm::admit_request_memory_with_geometry(p.ids.len(), 0, max, bytes, available)?;
        let _pool = keep_pool(model.device());
        run().map_err(|error| self.shortage_error(error, p.ids.len(), 0, bytes))
    }
}

#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(crate) use tests::workspace::experiment as training_workspace;
#[cfg(test)]
mod tests;
