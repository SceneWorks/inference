//! Glimmer-specific seams of the ordinary causal provider. The tokenizer
//! expands media into absolute token ranges before admission; the decoder
//! consumes those ranges one frame pair at a time, within the same KV cache.
use super::*;
use crate::decode::{PrefixPrefill, PrefixSnapshot, StepRequest};
use crate::models::llama::GLIMMER_BLOCK;
use core_llm::glimmer as g;
use g::draft::{DraftPlan, DraftTier};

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
/// score tile independently of context. Its mask is built on the host in f32,
/// then cast; count four f32 score-sized buffers for mask, scores and softmax.
/// Only a wrapped local K/V view needs reassembly. Charge the residual and
/// FP32 norm temporaries beside gate/up, attention, logits, and vision even
/// though these operations execute serially.
///
/// BF16 and W8A16 continuations need less than this: their weight products use
/// no scratch, a LoRA residual stays within the factors' own per-row workspace,
/// and [`attention_bytes`] covers their attention.
fn row_bytes(model: &CausalLm, route: DecodeRoute, prompt: usize, max_new: u32) -> Option<u64> {
    let step = route.drafts() as usize + 1;
    let total = prompt
        .checked_add(max_new as usize)?
        .checked_add(step - 1)?;
    let rows = prompt.min(GLIMMER_BLOCK).max(step);
    let keys = if model.packed_glimmer_cache().is_some() {
        total.min(g::SLIDING_WINDOW - 1 + GLIMMER_BLOCK)
    } else {
        total
    };
    let scratch = rows
        * (12 * g::HIDDEN_SIZE + 5 * g::INTERMEDIATE_SIZE + 6 * g::NUM_HEADS * g::HEAD_DIM)
        + (step + 4) * g::VOCAB_SIZE;
    // The five post-layer rows coexist with their concatenation until the
    // current prefill tile is committed to the draft ring.
    let tapped = if route.proposer() == ProposerKind::BlockDraft {
        2 * rows * 5 * g::HIDDEN_SIZE * 2
    } else {
        0
    };
    let wrapped = (g::SLIDING_WINDOW - 1 + GLIMMER_BLOCK) * g::KV_HEADS * g::HEAD_DIM * 2 * 2;
    let bytes = model
        .static_kv_bytes(total)
        .checked_add(scratch.checked_mul(4)?)?
        .checked_add(attention_bytes(rows, keys, total)?)?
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

    /// Prefill the whole prompt without the tile splits of the prefix cache.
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
        draft: Option<&mut BlockDraftProposer<'_>>,
    ) -> CoreResult<PrefixPrefill> {
        self.glimmer_prefill_split(
            model,
            cache,
            restored,
            ids,
            prompt,
            (planned, &[]),
            want_hidden,
            draft,
        )
    }

    /// The prefill of one request, alone or in a wave: tiles of at most [`GLIMMER_BLOCK`]
    /// rows that also end at each media range, at each boundary `planned` captures and at
    /// each of `splits` ([`cold_splits`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn glimmer_prefill_split(
        &self,
        model: &CausalLm,
        cache: &mut StepKvCache,
        restored: PrefixRestoreOutcome,
        ids: &[i32],
        prompt: &g::Prompt<'_>,
        (planned, splits): (&[PlannedBoundary], &[usize]),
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
            (planned, splits),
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

/// Where a prefill that reuses no cached prefix ends its tiles for the prefix cache.
///
/// cuBLAS rounds by row count, so a tile split changes bits. A request therefore splits
/// here even when memory admission drops the snapshot, or when it joins a wave, which
/// neither reads nor fills the prefix cache.
pub(super) fn cold_splits(
    prompt_len: usize,
    policy: core_llm::PrefixCheckpointPolicy,
    candidates: BoundaryCandidates,
) -> Vec<usize> {
    core_llm::plan_prefix_boundaries_with_exact(
        prompt_len,
        0,
        PrefixReuse::WholeEntry,
        policy,
        candidates,
        NearTailConfig::default(),
        |_| false,
    )
    .captures
    .iter()
    .map(|b| b.position)
    .collect()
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

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn prefill(
    model: &CausalLm,
    cache: &mut StepKvCache,
    mut cursor: usize,
    ids: &[i32],
    media: &[g::Media<'_>],
    vision: Option<&crate::models::glimmer_vision::Vision>,
    (planned, splits): (&[PlannedBoundary], &[usize]),
    want_hidden: bool,
    mut projections: Option<&mut Vec<Tensor>>,
    mut draft: Option<&mut BlockDraftProposer<'_>>,
) -> CoreResult<(Tensor, Option<Tensor>, Vec<Boundary>, Duration)> {
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let mut capture = Duration::ZERO;
    let mut snapshots = Vec::new();
    let mut hidden = Vec::new();
    let mut last = None;
    let mut next = media.iter().peekable();
    let first = media.first().map_or(ids.len(), |m| m.tokens.start);
    if cursor >= ids.len() || cursor > first {
        return Err(CoreError::InvalidRequest(
            "Glimmer invalid restored range".into(),
        ));
    }
    while cursor < ids.len() {
        crate::decode::cancel::check_canceled().map_err(to_core)?;
        let (logits, h) = if let Some(m) = next.next_if(|m| m.tokens.start == cursor) {
            let vis =
                vision.ok_or_else(|| CoreError::Load("Glimmer missing perception tower".into()))?;
            let features = vis.encode(m)?;
            if m.tokens.is_empty()
                || features.dims() != [m.tokens.len(), model.config().hidden_size as usize]
                || m.tokens.end > ids.len()
            {
                return Err(CoreError::InvalidRequest(
                    "Glimmer mismatched perception token count".into(),
                ));
            }
            if let Some(rows) = projections.as_mut() {
                rows.push(features.clone());
            }
            let embeds = features.unsqueeze(0).map_err(|e| to_core(e.into()))?;
            if let Some(bd) = draft.as_mut() {
                let mut logits = None;
                for start in (0..m.tokens.len()).step_by(GLIMMER_BLOCK) {
                    crate::decode::cancel::check_canceled().map_err(to_core)?;
                    let len = GLIMMER_BLOCK.min(m.tokens.len() - start);
                    let tile = embeds
                        .narrow(1, start, len)
                        .map_err(|e| to_core(e.into()))?;
                    let (next_logits, taps) = model
                        .prefill_tapped_tile(
                            &tile,
                            cache,
                            bd.tap_layers(),
                            cursor + len == ids.len(),
                        )
                        .map_err(to_core)?;
                    let read_at = draft_read_at(planned, first, cursor + len, ids.len());
                    bd.append_glimmer_tile(cursor, &taps, read_at)
                        .map_err(to_core)?;
                    cursor += len;
                    logits = next_logits;
                }
                (logits, None)
            } else {
                cursor = m.tokens.end;
                let (logits, h) = model
                    .step_prefill_from_embeds_vision_with_hidden(&embeds, cache, None, want_hidden)
                    .map_err(to_core)?;
                (Some(logits), h)
            }
        } else {
            let end = planned
                .iter()
                .map(|p| p.position)
                .chain(splits.iter().copied())
                .filter(|&p| p > cursor && p <= first)
                .min()
                .unwrap_or(ids.len())
                .min(next.peek().map_or(ids.len(), |m| m.tokens.start));
            if end <= cursor {
                return Err(CoreError::InvalidRequest(
                    "Glimmer overlapping media ranges".into(),
                ));
            }
            if let Some(bd) = draft.as_mut() {
                let end = end.min(cursor + GLIMMER_BLOCK);
                let token_ids = crate::primitives::input_ids(&ids[cursor..end], model.device())
                    .map_err(to_core)?;
                let tile = model.embed(&token_ids).map_err(to_core)?;
                let (logits, taps) = model
                    .prefill_tapped_tile(&tile, cache, bd.tap_layers(), end == ids.len())
                    .map_err(to_core)?;
                let read_at = draft_read_at(planned, first, end, ids.len());
                bd.append_glimmer_tile(cursor, &taps, read_at)
                    .map_err(to_core)?;
                cursor = end;
                (logits, None)
            } else {
                let result = model
                    .forward_step(
                        cache,
                        StepRequest::last(&ids[cursor..end])
                            .with_hidden(want_hidden)
                            .as_prefill(),
                    )
                    .map_err(to_core)?;
                cursor = end;
                (Some(result.logits), result.hidden)
            }
        };
        last = logits;
        if let Some(h) = h {
            hidden.push(h);
        }
        if let Some(p) = planned
            .iter()
            .find(|p| p.position == cursor && cursor <= first)
        {
            let started = std::time::Instant::now();
            snapshots.push(Boundary::new(
                cursor,
                cache.snapshot(cursor).map_err(to_core)?,
                p.kind,
                p.protected,
            ));
            if let Some(bd) = draft.as_mut() {
                bd.capture_glimmer_boundary().map_err(to_core)?;
            }
            capture += started.elapsed();
        }
    }
    if next.next().is_some() {
        return Err(CoreError::InvalidRequest(
            "Glimmer media outside prompt".into(),
        ));
    }
    crate::decode::cancel::check_canceled().map_err(to_core)?;
    let h = match hidden.len() {
        0 => None,
        1 => hidden.pop(),
        _ => Some(Tensor::cat(&hidden, 1).map_err(|e| to_core(e.into()))?),
    };
    Ok((
        last.ok_or_else(|| CoreError::InvalidRequest("empty Glimmer prefill".into()))?,
        h,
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

impl LlamaProvider {
    /// The prefill of `req` in a wave: the one it runs alone on an empty prefix cache.
    /// Returns its last logits.
    pub(super) fn glimmer_lane_prefill(
        &self,
        model: &CausalLm,
        cache: &mut StepKvCache,
        ids: &[i32],
        prompt: &g::Prompt<'_>,
        req: &TextLlmRequest,
    ) -> CoreResult<Tensor> {
        let pre_vision = (!prompt.media.is_empty()).then(|| pre_vision_len(ids));
        let splits = if self.prefix_cache_budget() == 0 || pre_vision == Some(0) {
            Vec::new()
        } else {
            let policy = req.prefix_checkpoints_or(self.prefix_checkpoints_default);
            let (candidates, _) =
                self.prefix_candidates(&req.messages, req, ids, policy, pre_vision);
            cold_splits(pre_vision.map_or(ids.len(), |n| n + 1), policy, candidates)
        };
        let restored = PrefixRestoreOutcome {
            restored: None,
            proposer_skipped_longer: false,
            restore_time: Duration::ZERO,
        };
        let prefilled = self.glimmer_prefill_split(
            model,
            cache,
            restored,
            ids,
            prompt,
            (&[], &splits),
            false,
            None,
        )?;
        Ok(prefilled.logits)
    }

    /// A packed row for the padded wave of the modes that multiply all sequences at once and
    /// for the per-position inspection APIs. No other prefill needs this full row.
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

/// Left-padding uses the largest prompt and budget for every lane. BF16 and
/// W8A16 need less than this: they prefill one lane at a time, straight into
/// the wave cache, with neither packed rows nor masks. The other modes keep
/// packed rows until the scheduler returns. Compaction replaces a single
/// K or V buffer at a time. The largest such buffer is a global layer.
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
    pub(super) fn admit_glimmer_inspection(
        &self,
        model: &CausalLm,
        p: &g::Prompt<'_>,
        req: &TextLlmRequest,
    ) -> CoreResult<()> {
        crate::decode::cancel::check_canceled().map_err(to_core)?;
        let max = self.descriptor.capabilities.max_context_tokens;
        generate::validate_context_window(max, p.ids.len(), 0)?;
        let bytes = batch_bytes(model, p.ids.len(), 0, 1, self.glimmer_workspace(p, req)?)
            .and_then(|n| n.checked_add((16 * g::VOCAB_SIZE * 16) as u64))
            .ok_or_else(|| CoreError::InvalidRequest("inspection memory overflow".into()))?;
        let available = request_available_memory_for_devices(&self.model.all_devices())?;
        core_llm::admit_request_memory_with_geometry(p.ids.len(), 0, max, bytes, available)?;
        Ok(())
    }
}

#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(crate) use tests::workspace::experiment as training_workspace;
#[cfg(test)]
mod tests;
