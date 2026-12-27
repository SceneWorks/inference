//! Structural costs only; no native calibration or optimized-fit measurement is claimed.
use crate::enhancer::MemoryDemand;
use crate::loader::{loaded_tensor_bytes, text_encoder_dtype, Sources};
use candle_gen::gen_core::attention::AttentionBudget;
use candle_gen::gen_core::{self, *};
use gen_core_moss_image::moss_image::*;

pub(crate) fn footprint_sources(s: &Sources, on_cpu: bool) -> gen_core::Result<PerComponentBytes> {
    let facts = selected_facts(s, MossImageAcceleration::Off, on_cpu)?;
    Ok(PerComponentBytes {
        dit: facts.transformer_bytes.saturating_add(facts.overlay_bytes),
        text_encoder: facts.conditioning_bytes,
        vae: facts.decoder_bytes,
    })
}
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_TILE_EDGE: u32 = 768;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
/// Allocator and runtime overhead every estimate carries on top of weights and scratch.
const FIXED_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
pub const BASE_CALIBRATION_FINGERPRINT: &str = "moss-image-base-candle-v1";
pub const SFT_CALIBRATION_FINGERPRINT: &str = "moss-image-sft-candle-v1";

const MOSS_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const MOSS_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

pub(crate) fn memory_contract_spec(variant: MossImageVariant) -> gen_core::RouteMemoryContractSpec {
    const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::AssetBytes,
        MemoryFormulaVariable::BatchCount,
        MemoryFormulaVariable::ConditioningTokenCount,
        MemoryFormulaVariable::PixelCount,
    ];
    let calibration = match variant {
        MossImageVariant::Base => BASE_CALIBRATION_FINGERPRINT,
        MossImageVariant::Sft => SFT_CALIBRATION_FINGERPRINT,
    };
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::Bf16Only,
        backend: gen_core::RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: &[DECODE_OVERLAP],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: MOSS_WINDOW_SIZES,
            components: MOSS_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: true,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Fixed(calibration),
            production_default: gen_core::RouteCalibrationSource::Fixed(calibration),
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: Some(gen_core::RoutePhaseFactsSpec {
            staged_weights: gen_core::StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn runtime_facts(
    s: &Sources,
    on_cpu: bool,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    let bytes = selected_facts(s, MossImageAcceleration::Off, on_cpu)?;
    Ok(gen_core::RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: bytes.base_bytes,
            transformer_bytes: bytes.transformer_bytes,
            conditioning_bytes: bytes.conditioning_bytes,
            decoder_bytes: bytes.decoder_bytes,
            overlay_bytes: bytes.overlay_bytes,
        },
        architecture_facts_override: Some(architecture_facts(s)),
        ..Default::default()
    })
}

pub(crate) fn contract_sources(
    variant: MossImageVariant,
    s: &Sources,
    on_cpu: bool,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route(variant).derive_memory_contract_with_overrides(
        &s.spec,
        gen_core::RouteMemoryDerivationMode::Production,
        runtime_facts(s, on_cpu)?,
    )
}
/// Conservative request-scaled upper bound from authenticated tensor headers, never a measurement.
/// It covers the whole request from cold, including the prompt enhancer's head and decode, so
/// static, loaded-provider and execution-time admission agree; callers credit residency on top.
/// `on_cpu` is the device the request runs on; the text encoder and the enhancer cost twice as much
/// there.
pub(crate) fn estimate(
    s: &Sources,
    r: &MossImageResolved,
    req: &GenerationRequest,
    images: usize,
    staged: bool,
    on_cpu: bool,
) -> gen_core::Result<u64> {
    let enhancer = crate::enhancer::memory_demand(&s.text_config, req, on_cpu)?;
    let f = request_facts(s, r.acceleration, enhancer, on_cpu)?;
    let mut w = workspace(
        req.width,
        req.height,
        images,
        r.max_sequence_length,
        branches(r),
        inference_attention_budget(),
    )?;
    if let Some(enhancer) = enhancer {
        // Captions decode before the prompts encode, on the same stream, so the phases share.
        w.text = w.text.max(enhancer.workspace);
    }
    let owned = request_owned_shard_bytes(s, r.acceleration, enhancer)?;
    let resident = if staged {
        f.conditioning_bytes
            .saturating_add(w.text)
            .max(
                f.transformer_bytes
                    .saturating_add(f.overlay_bytes)
                    .saturating_add(w.denoise),
            )
            .max(f.decoder_bytes.saturating_add(w.decode))
    } else {
        f.base_bytes
            .saturating_add(f.overlay_bytes)
            .saturating_add(w.denoise.max(w.text).max(w.decode))
    };
    Ok(resident
        .saturating_add(FIXED_OVERHEAD_BYTES)
        .saturating_add(owned))
}

/// The structural peak of an edit: the larger of encoding its references and of rendering with
/// them. Cold and execution-time admission both price it here.
/// Edit requests refuse prompt enhancement, so they never carry its memory.
pub(crate) fn edit_estimate(
    s: &Sources,
    r: &MossImageResolved,
    req: &GenerationRequest,
    inputs: gen_core::moss_image_edit::MossImageEditInputs<'_>,
    images: usize,
    staged: bool,
    on_cpu: bool,
) -> gen_core::Result<u64> {
    let overflow = || gen_core::Error::Unsupported("MOSS edit peak overflow".into());
    let render = estimate(s, r, req, images, staged, on_cpu)?
        .checked_add(crate::edit::extra_peak(inputs, req)?)
        .ok_or_else(overflow)?;
    let text = if staged {
        0
    } else {
        selected_facts(s, r.acceleration, on_cpu)?.conditioning_bytes
    };
    let owned = owned_shard_bytes(s, r.acceleration)?;
    let encode = crate::edit::reference_encode_peak(inputs)?
        .checked_add(text)
        .and_then(|n| n.checked_add(FIXED_OVERHEAD_BYTES))
        .and_then(|n| n.checked_add(owned))
        .ok_or_else(overflow)?;
    Ok(render.max(encode))
}

/// FP32 bytes an edit's attention holds above the text-to-image workspace, which prices only the
/// body attending to itself. The reference prefix attends to itself (`R x R`); the body attends to
/// both (`B x (B + R)`).
///
/// The fused kernel writes no scores at all. Without it the edit path keeps five values per score
/// (scores, exponentials, rounding and normalization) in blocks of [`ATTENTION_CHUNK_SIZE`], and
/// NAG keeps two within the ordinary budget, which its own workspace relies on being priced here.
pub(crate) fn edit_attention_bytes(body: u64, references: u64) -> u64 {
    let planned = |rows: u64, keys: u64, budget: AttentionBudget| {
        let per_row = keys.saturating_mul(24);
        per_row.saturating_mul(budget.query_block_rows(per_row, rows))
    };
    let eager = candle_gen::attention::attention_budget_from_usize(ATTENTION_CHUNK_SIZE as usize);
    let ordinary = inference_attention_budget();
    let keys = body.saturating_add(references);
    let peak = planned(references, references, eager)
        .max(planned(body, keys, eager))
        .saturating_mul(5 * 4)
        .max(planned(body, keys, ordinary).saturating_mul(2 * 4));
    peak.saturating_sub(planned(body, body, ordinary).saturating_mul(2 * 4))
}

fn inference_attention_budget() -> AttentionBudget {
    candle_gen::attention::attention_budget_from_usize(candle_gen::ATTN_SCORES_BUDGET)
}

pub(crate) fn adapter_bytes(s: &Sources) -> gen_core::Result<u64> {
    s.ensure_unchanged()?;
    let mut bytes = 0u64;
    for spec in &s.spec.adapters {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(&spec.path)? {
            // Resident size, not file size: external bf16/f16 factors are coerced to FP32 at
            // load, so price four bytes per element for every float dtype.
            let resident = header
                .shape
                .iter()
                .try_fold(4u64, |n, &d| n.checked_mul(d as u64))
                .map(|resident| resident.max(header.data_bytes));
            bytes = resident
                .and_then(|resident| bytes.checked_add(resident))
                .ok_or_else(|| gen_core::Error::Unsupported("MOSS adapter byte overflow".into()))?;
        }
    }
    s.ensure_unchanged()?;
    Ok(bytes)
}
fn selected_facts(
    s: &Sources,
    mode: MossImageAcceleration,
    on_cpu: bool,
) -> gen_core::Result<MemoryAssetFacts> {
    let text_dtype = text_encoder_dtype(on_cpu);
    let mut text = 0u64;
    let mut dit = 0u64;
    let mut vae = 0u64;
    let mut extra = adapter_bytes(s)?;
    for a in s.assets(mode)? {
        if !a.relative.ends_with(".safetensors") {
            continue;
        }
        let headers = s
            .headers
            .get(a.pin.require_content_sha256()?)
            .ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "MOSS missing authenticated tensor header facts".into(),
                )
            })?;
        for h in headers {
            let n = h.element_count()?;
            let cost = match a.role {
                MossImageAssetRole::TextEncoder if h.name.starts_with("language_model.") => {
                    text = text.saturating_add(loaded_tensor_bytes(h, text_dtype)?);
                    0
                }
                MossImageAssetRole::Transformer => {
                    dit = dit.saturating_add(n * if mode.is_full_fp32() { 4 } else { 2 });
                    0
                }
                MossImageAssetRole::Vae
                    if h.name.starts_with("decoder.")
                        || h.name.starts_with("post_quant_conv.")
                        || h.name.starts_with("bn.running_") =>
                {
                    vae = vae.saturating_add(n * 4);
                    0
                }
                MossImageAssetRole::DmdLora
                | MossImageAssetRole::DmdTime
                | MossImageAssetRole::DmdDataspace => n * 4,
                _ => 0,
            };
            extra = extra.saturating_add(cost);
        }
    }
    // FP32 time/modulation islands replace BF16 originals; reserve their entire FP32 envelope.
    if mode == MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16) {
        extra = extra
            .saturating_add(4 * (256 * 3072 + 3072 * 3072 + 8 * 3072 * 3072 + 16 * 3072) as u64);
    }
    Ok(MemoryAssetFacts {
        base_bytes: text.saturating_add(dit).saturating_add(vae),
        transformer_bytes: dit,
        conditioning_bytes: text,
        decoder_bytes: vae,
        overlay_bytes: extra,
    })
}

/// `selected_facts` plus the enhancer head this request attaches to the text encoder.
fn request_facts(
    s: &Sources,
    mode: MossImageAcceleration,
    enhancer: Option<MemoryDemand>,
    on_cpu: bool,
) -> gen_core::Result<MemoryAssetFacts> {
    let mut facts = selected_facts(s, mode, on_cpu)?;
    if let Some(enhancer) = enhancer {
        facts.conditioning_bytes = facts.conditioning_bytes.saturating_add(enhancer.head);
        facts.base_bytes = facts.base_bytes.saturating_add(enhancer.head);
    }
    Ok(facts)
}

/// Authenticated residency for only the explicitly selected source closure, without device creation.
/// Conditioning is priced at the dtype the registered loader's device loads it at: BF16 on an
/// accelerator, FP32 on a CPU. Optional files do not enable or affect OFF.
pub fn selected_asset_facts(
    variant: MossImageVariant,
    spec: &LoadSpec,
    mode: MossImageAcceleration,
) -> gen_core::Result<MemoryAssetFacts> {
    selected_facts(
        &Sources::selected(variant, spec, mode)?,
        mode,
        default_device_is_cpu(),
    )
}

/// One-call static admission facts. Workspace excludes the separately reported owned-shard buffer.
/// For a request that generates captions, the asset facts carry the enhancer head with the text
/// encoder it attaches to, the workspace covers the caption decode, and the owned-shard buffer the
/// head's source file.
#[derive(Clone, Debug)]
pub struct SelectedPreloadEstimate {
    pub asset_facts: MemoryAssetFacts,
    pub workspace_bytes: u64,
    pub owned_shard_transient_bytes: u64,
    pub peak_bytes: u64,
}
/// Validate and price the selected request before the generic provider loader creates a device.
/// The largest selected owned shard is charged once. Source authentication itself uses that host
/// buffer before returning these facts, so the caller must provide host staging headroom as well.
pub fn selected_preload_estimate(
    variant: MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    inputs: MossImageAdvancedInputs<'_>,
) -> gen_core::Result<SelectedPreloadEstimate> {
    selected_preload_estimate_with_check(variant, spec, request, inputs, &mut || Ok(()))
}

/// Cooperatively check caller-owned cancellation/deadlines throughout cold source validation.
/// The native request cancellation flag remains active alongside the synchronous callback.
pub fn selected_preload_estimate_with_check(
    variant: MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    inputs: MossImageAdvancedInputs<'_>,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> gen_core::Result<SelectedPreloadEstimate> {
    if request.cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    check_request(spec, request)?;
    check()?;
    let r = MossImageResolved::resolve(variant, request)?;
    let images = inputs.validate(request, &r)?;
    crate::checked_host_elements(request, images)?;
    check_request(spec, request)?;
    let s = Sources::selected_with_check(variant, spec, r.acceleration, &request.cancel, check)?;
    let mem_opts = resolve_request_memory_options(spec, request)?;
    let result = preload_estimate(
        &s,
        &r,
        request,
        images,
        mem_opts.stage_residency,
        default_device_is_cpu(),
    )?;
    if request.cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    check_request(spec, request)?;
    check()?;
    Ok(result)
}

/// Whether the registered loader's `candle_gen::default_device` is a CPU. The build decides that,
/// so preload admission knows it without creating the device; `default_dtype` is FP32 only there.
pub(crate) fn default_device_is_cpu() -> bool {
    candle_gen::default_dtype() == candle_gen::candle_core::DType::F32
}

/// The admission facts of already authenticated `s`; its peak is [`estimate`]'s.
pub(crate) fn preload_estimate(
    s: &Sources,
    r: &MossImageResolved,
    request: &GenerationRequest,
    images: usize,
    staged: bool,
    on_cpu: bool,
) -> gen_core::Result<SelectedPreloadEstimate> {
    let enhancer = crate::enhancer::memory_demand(&s.text_config, request, on_cpu)?;
    let workspace_bytes = request_workspace_bytes(
        request.width,
        request.height,
        images,
        r.max_sequence_length,
        branches(r),
    )?
    .max(enhancer.map_or(0, |e| e.workspace.saturating_add(FIXED_OVERHEAD_BYTES)));
    Ok(SelectedPreloadEstimate {
        asset_facts: request_facts(s, r.acceleration, enhancer, on_cpu)?,
        workspace_bytes,
        owned_shard_transient_bytes: request_owned_shard_bytes(s, r.acceleration, enhancer)?,
        peak_bytes: estimate(s, r, request, images, staged, on_cpu)?,
    })
}

fn branches(r: &MossImageResolved) -> u32 {
    if matches!(r.acceleration, MossImageAcceleration::Dmd(_)) {
        1
    } else {
        1 + u32::from(r.guidance != 1.0)
            + u32::from(
                r.slg
                    .as_ref()
                    .is_some_and(|s| !s.layers.is_empty() && s.scale > 0.0),
            )
    }
}
fn owned_shard_bytes(s: &Sources, mode: MossImageAcceleration) -> gen_core::Result<u64> {
    let mut largest = s
        .assets(mode)?
        .iter()
        .filter(|a| a.relative.ends_with(".safetensors"))
        // Price the authenticated source, including caller-owned single-file replacements.
        .map(|a| a.pin.target_fingerprint().size)
        .max()
        .unwrap_or(0);
    for adapter in &s.spec.adapters {
        // Source staging is separate from the header-backed resident FP32 factors.
        largest = largest.max(std::fs::metadata(&adapter.path)?.len());
    }
    s.ensure_unchanged()?;
    Ok(largest)
}
/// The largest file this request stages: the enhancer head's source is read whole like any other.
fn request_owned_shard_bytes(
    s: &Sources,
    mode: MossImageAcceleration,
    enhancer: Option<MemoryDemand>,
) -> gen_core::Result<u64> {
    let head = enhancer
        .and(s.enhancer_head.as_ref())
        .map_or(0, |head| head.pin.target_fingerprint().size);
    Ok(owned_shard_bytes(s, mode)?.max(head))
}
struct Workspace {
    denoise: u64,
    text: u64,
    decode: u64,
}
fn workspace(
    width: u32,
    height: u32,
    images: usize,
    context: u32,
    branches: u32,
    attention_budget: AttentionBudget,
) -> gen_core::Result<Workspace> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(16)
        || !height.is_multiple_of(16)
        || images == 0
        || context == 0
        || context > 4096
        || !(1..=3).contains(&branches)
    {
        return Err(gen_core::Error::Unsupported(
            "invalid MOSS estimate geometry".into(),
        ));
    }
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    let tokens = pixels / 256 + u64::from(context);
    let b = images as u64;
    // Match the shared materialized attention planner: budget units are score elements,
    // not bytes. Keep both FP32 scores and softmax probabilities, plus the existing linear
    // activation envelope (including operands/output). Small requests remain unchunked.
    let scores_per_query = b.saturating_mul(24).saturating_mul(tokens);
    let query_rows = attention_budget.query_block_rows(scores_per_query, tokens);
    let attention = scores_per_query
        .saturating_mul(query_rows)
        .saturating_mul(8);
    Ok(Workspace {
        denoise: b
            .saturating_mul(tokens)
            .saturating_mul(3072 * 4 * 24)
            .saturating_mul(u64::from(branches))
            .saturating_add(attention),
        text: b
            .saturating_mul(u64::from(context))
            .saturating_mul(4096 * 4 * 32),
        decode: decode_workspace(pixels, b),
    })
}

/// Scratch of the untiled FP32 decode, in the driver-reserved bytes admission budgets against.
///
/// Thirteen full-resolution tensors of the decoder's last width cover the activations. The widest
/// full-resolution convolution (the 3x3 after the final upsample) also expands its input nine times
/// into an im2col buffer, which `CONV_IM2COL_BUDGET` caps per launch; the pool can still hold the
/// previous launch's buffer, freed but not yet returned, so two are priced. Images decode one at a
/// time, so the buffers do not scale with `images`.
fn decode_workspace(pixels: u64, images: u64) -> u64 {
    let [last, widest, ..] = MOSS_VAE_DECODER_CHANNELS.map(|c| c as u64);
    vae_workspace(pixels, images, last, widest)
}
/// Scratch of encoding one reference, on [`decode_workspace`]'s terms: the FLUX.2 encoder's
/// full-resolution stage reads and writes this one width.
pub(crate) fn encode_workspace(pixels: u64) -> u64 {
    const ENCODER_CHANNELS: u64 = 128;
    vae_workspace(pixels, 1, ENCODER_CHANNELS, ENCODER_CHANNELS)
}
fn vae_workspace(pixels: u64, images: u64, activations: u64, widest: u64) -> u64 {
    let im2col = pixels
        .saturating_mul(widest * 9)
        .min(candle_gen::CONV_IM2COL_BUDGET as u64)
        .saturating_mul(4);
    images
        .saturating_mul(pixels)
        .saturating_mul(activations * 4 * 13)
        .saturating_add(im2col.saturating_mul(2))
}
/// Structural scratch plus fixed overhead. Unlike MLX's existing helper, this excludes owned
/// source-shard staging, which `selected_preload_estimate` reports and adds exactly once.
pub fn request_workspace_bytes(
    width: u32,
    height: u32,
    expanded: usize,
    context: u32,
    branches: u32,
) -> gen_core::Result<u64> {
    let w = workspace(
        width,
        height,
        expanded,
        context,
        branches,
        inference_attention_budget(),
    )?;
    Ok(w.denoise
        .max(w.text)
        .max(w.decode)
        .saturating_add(FIXED_OVERHEAD_BYTES))
}
#[derive(Clone, Debug, Default)]
pub(crate) struct MossMemoryOptions {
    pub(crate) stage_residency: bool,
    pub(crate) decode_tiling: Option<(u32, u32)>,
    pub(crate) attn_scores_budget: Option<usize>,
    pub(crate) stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<MossMemoryOptions> {
    let Some(memory) = req.memory else {
        return Ok(MossMemoryOptions {
            stage_residency: spec.offload_policy == OffloadPolicy::Sequential,
            decode_tiling: None,
            attn_scores_budget: None,
            stream_window_size: (spec.load_shape == LoadShape::DeferredMaterialization)
                .then_some(TRANSFORMER_WINDOW_SIZE as usize),
        });
    };

    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some((edge, overlap))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(gen_core::Error::Unsupported(
            "MOSS decode tile geometry requires tile_vae_decode = true".into(),
        ));
    } else {
        None
    };

    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS attention chunk size {chunk} is outside published domain ({ATTENTION_CHUNK_SIZE})"
            )));
        }
        Some(chunk as usize)
    } else if memory.attention_chunk_size.is_some() {
        return Err(gen_core::Error::Unsupported(
            "MOSS attention_chunk_size requires chunk_attention = true".into(),
        ));
    } else {
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(gen_core::Error::Unsupported(
                "MOSS stream_transformer_blocks requires stage_residency = true".into(),
            ));
        }
        if spec.load_shape != LoadShape::DeferredMaterialization {
            return Err(gen_core::Error::Unsupported(
                "MOSS stream_transformer_blocks requires DeferredMaterialization".into(),
            ));
        }
        if !spec.adapters.is_empty() {
            return Err(gen_core::Error::Unsupported(
                "MOSS stream_transformer_blocks does not support runtime adapters".into(),
            ));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != TransformerComponent::Dit {
                return Err(gen_core::Error::Unsupported(format!(
                    "MOSS unsupported transformer_window_component {component:?}"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if window != TRANSFORMER_WINDOW_SIZE {
            return Err(gen_core::Error::Unsupported(format!(
                "MOSS transformer_window_size {window} is outside published domain ({TRANSFORMER_WINDOW_SIZE})"
            )));
        }
        Some(window as usize)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(gen_core::Error::Unsupported(
            "MOSS transformer window parameters require stream_transformer_blocks = true".into(),
        ));
    } else if spec.load_shape == LoadShape::DeferredMaterialization {
        if !spec.adapters.is_empty() {
            return Err(gen_core::Error::Unsupported(
                "MOSS DeferredMaterialization does not support runtime adapters".into(),
            ));
        }
        Some(TRANSFORMER_WINDOW_SIZE as usize)
    } else {
        None
    };

    Ok(MossMemoryOptions {
        stage_residency: memory.stage_residency || spec.offload_policy == OffloadPolicy::Sequential,
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

pub(crate) fn check_request(spec: &LoadSpec, req: &GenerationRequest) -> gen_core::Result<()> {
    let _ = resolve_request_memory_options(spec, req)?;
    Ok(())
}

pub(crate) fn architecture_facts(s: &Sources) -> MemoryArchitectureFacts {
    MemoryArchitectureFacts {
        attention_heads: Some(s.config.num_heads as u32),
        head_dim: Some((s.config.dim / s.config.num_heads) as u32),
        transformer_blocks: Some(s.config.num_layers as u32),
        patch_size: Some(1),
        latent_channels: Some(s.config.latent_channels as u32),
        vae_spatial_scale: Some(16),
        vae_temporal_scale: None,
        activation_dtype_width: Some(4),
        attention_score_budget_elements: None,
    }
}

/// Cold typed edit admission: validates controls and exact package before device dispatch, priced
/// for the device the registered loader creates.
pub fn edit_request_peak(
    variant: MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    inputs: gen_core::moss_image_edit::MossImageEditInputs<'_>,
) -> gen_core::Result<u64> {
    edit_request_peak_on(variant, spec, request, inputs, default_device_is_cpu())
}
/// [`edit_request_peak`] for a request that runs on a known device.
pub(crate) fn edit_request_peak_on(
    variant: MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    inputs: gen_core::moss_image_edit::MossImageEditInputs<'_>,
    on_cpu: bool,
) -> gen_core::Result<u64> {
    inputs.validate()?;
    let request = gen_core_moss_image::moss_image_edit::edit_request(request)?;
    let resolved = MossImageResolved::resolve(variant, &request)?;
    let images = inputs.advanced.validate(&request, &resolved)?;
    crate::checked_host_elements(&request, images)?;
    let mem_opts = resolve_request_memory_options(spec, &request)?;
    if mem_opts.stream_window_size.is_some() {
        return Err(gen_core::Error::Unsupported(
            "MOSS edit requests do not support block-streamed transformer execution".into(),
        ));
    }
    crate::transformer::check_cancel(&request.cancel)?;
    crate::edit::EditAssets::prepare(spec)?;
    // An accelerated edit loads its distillation LoRA (or merged transformer) under the adapter.
    let sources =
        Sources::selected_with_cancel(variant, spec, resolved.acceleration, &request.cancel)?;
    edit_estimate(
        &sources,
        &resolved,
        &request,
        inputs,
        images,
        mem_opts.stage_residency,
        on_cpu,
    )
}
pub(crate) fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if (context.geometry.reference_count != 0
        && !((1..=4).contains(&context.geometry.reference_count)
            && spec
                .components
                .contains_key(gen_core::moss_image_edit::EDIT_COMPONENT)))
        || context.use_pid
        || context.has_phases
    {
        return MemorySafetyDecision::Reject { reason: "MOSS accepts one to four typed edit reference slots only with its exact edit component; PID/phases are unsupported".into() };
    }
    gen_core::default_registered_memory_strategy_safety_check(spec, contract, context)
}

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if context.geometry.reference_count != 0 || context.use_pid || context.has_phases {
        return Err(gen_core::Error::Unsupported(
            "MOSS accepts edit references only with its exact edit component; PID/phases are unsupported".into(),
        ));
    }
    Ok(())
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: MemoryProfileTier::Requested,
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::TEXT_TO_IMAGE])
        .implemented_only(),
    ..ProviderMemoryProfile::STANDARD
};

pub(crate) fn valid_behavior_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn prepare_execution_with_device(
    spec: &LoadSpec,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let provider_id = if contract.provider_id == MossImageVariant::Base.provider_id() {
        MossImageVariant::Base.provider_id()
    } else {
        MossImageVariant::Sft.provider_id()
    };
    let decision = safety_check(spec, contract, context);
    let blocks = contract.architecture_facts.transformer_blocks.unwrap_or(42) as usize;
    candle_gen::request_scope::prepare_candle_execution(
        decision,
        provider_id,
        device,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(ComponentLifetimes::for_staged_schedule(
                StagedWeightSchedule::ThreeStage,
            )))
            .with_transformer_blocks(blocks)
        },
    )
}

fn prepare_admitted_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_device(
        spec,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
    )
}

pub(crate) const fn memory_execution(variant: MossImageVariant) -> MemoryExecutionRegistration {
    MemoryExecutionRegistration {
        provider_id: match variant {
            MossImageVariant::Base => "moss_image_base",
            MossImageVariant::Sft => "moss_image_sft",
        },
        valid_fixtures: valid_behavior_fixtures,
        prepare_execution: prepare_admitted_execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_encoder_is_priced_at_the_dtype_each_device_loads() {
        use weightsmeta::Dtype;
        let mut s = crate::tests::synthetic_sources();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("encoder.safetensors");
        std::fs::write(&path, b"encoder").unwrap();
        let pin = PinnedWeightsFile::pin(path).unwrap();
        let header =
            |name: &str, dtype, n: usize, width: usize| weightsmeta::SafetensorsTensorHeader {
                name: name.into(),
                dtype,
                shape: vec![n],
                data_bytes: (n * width) as u64,
            };
        s.headers.insert(
            *pin.content_sha256().unwrap(),
            vec![
                header("language_model.a.weight", Dtype::BF16, 1000, 2),
                // A dense float is cast whatever it is stored at.
                header("language_model.b.weight", Dtype::F32, 100, 4),
                // Encoded and integer tensors keep their stored bytes on every device.
                header("language_model.c.weight", Dtype::F8_E4M3, 64, 1),
                header("language_model.d.index", Dtype::I64, 8, 8),
                // The vision tower is never loaded.
                header("visual.weight", Dtype::BF16, 5000, 2),
            ],
        );
        s.ordinary = vec![crate::loader::Asset {
            #[cfg(feature = "test-support")]
            fixture_digest: None,
            pin,
            role: MossImageAssetRole::TextEncoder,
            repo: SFT_REPO,
            revision: SFT_REVISION,
            relative: "text_encoder/model-00001-of-00004.safetensors".into(),
        }];
        let (cpu, gpu) = (1100 * 4 + 128, 1100 * 2 + 128);
        for (on_cpu, text) in [(true, cpu), (false, gpu)] {
            let facts = selected_facts(&s, MossImageAcceleration::Off, on_cpu).unwrap();
            assert_eq!(facts.conditioning_bytes, text);
            assert_eq!(facts.base_bytes, text);
            assert_eq!(footprint_sources(&s, on_cpu).unwrap().text_encoder, text);
            let contract = contract_sources(MossImageVariant::Sft, &s, on_cpu).unwrap();
            assert_eq!(contract.asset_facts.conditioning_bytes, text);
        }
        // Text-to-image and edit, resident and staged, all shrink by exactly the narrower encoder.
        // The small canvas keeps text encoding the largest staged phase.
        let request = GenerationRequest {
            width: 256,
            height: 256,
            ..Default::default()
        };
        let mut r = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        r.max_sequence_length = 64;
        r.guidance = 1.0;
        let references = [Image {
            width: 16,
            height: 16,
            pixels: vec![0; 16 * 16 * 3],
        }];
        let inputs = gen_core::moss_image_edit::MossImageEditInputs {
            references: &references,
            ..Default::default()
        };
        let staged_text = |on_cpu| {
            let w = workspace(256, 256, 1, 64, 1, inference_attention_budget()).unwrap();
            let f = selected_facts(&s, r.acceleration, on_cpu).unwrap();
            f.conditioning_bytes + w.text >= w.denoise.max(w.decode)
        };
        for staged in [false, true] {
            let saved = |of: &dyn Fn(bool) -> u64| of(true) - of(false);
            let want = if !staged || (staged_text(true) && staged_text(false)) {
                cpu - gpu
            } else {
                0
            };
            assert_eq!(
                saved(&|cpu| estimate(&s, &r, &request, 1, staged, cpu).unwrap()),
                want
            );
            assert_eq!(
                saved(&|cpu| edit_estimate(&s, &r, &request, inputs, 1, staged, cpu).unwrap()),
                want
            );
        }
    }

    /// SW-7608: what the published decoder reserved above the loaded weights on an RTX PRO 6000
    /// (CUDA pool high-water, untiled FP32). The convolution buffer dominates small images, so a
    /// price that only scales with pixels cannot cover them all.
    #[test]
    fn decode_price_covers_the_measured_decoder() {
        for (width, height, reserved_gb) in [
            (512u64, 512u64, 3.84),
            (768, 768, 10.48),
            (1024, 1024, 11.15),
            (2048, 1024, 18.54),
            (1536, 1536, 18.44),
            (2048, 2048, 27.16),
        ] {
            let priced = decode_workspace(width * height, 1) as f64 / 1e9;
            assert!(
                priced >= reserved_gb,
                "{width}x{height}: priced {priced:.2} GB, measured {reserved_gb} GB"
            );
            assert!(
                priced <= reserved_gb * 1.35,
                "{width}x{height}: priced {priced:.2} GB for {reserved_gb} GB"
            );
        }
        let one = decode_workspace(2048 * 2048, 1);
        assert_eq!(
            decode_workspace(2048 * 2048, 2) - one,
            2048 * 2048 * 96 * 4 * 13,
            "a batch adds activations, not convolution buffers"
        );
    }

    #[test]
    fn imported_transformer_staging_uses_the_largest_retained_source_pin() {
        let mut sources = crate::tests::synthetic_sources();
        let tmp = tempfile::tempdir().unwrap();
        let mut asset =
            |file: &str, bytes: usize, role, repo, revision, relative: &str, name: &str| {
                let path = tmp.path().join(file);
                std::fs::write(&path, vec![0; bytes]).unwrap();
                let pin = PinnedWeightsFile::pin(&path).unwrap();
                sources.headers.insert(
                    *pin.content_sha256().unwrap(),
                    vec![weightsmeta::SafetensorsTensorHeader {
                        name: name.into(),
                        dtype: weightsmeta::Dtype::F32,
                        shape: vec![1],
                        data_bytes: 4,
                    }],
                );
                crate::loader::Asset {
                    #[cfg(feature = "test-support")]
                    fixture_digest: None,
                    pin,
                    role,
                    repo,
                    revision,
                    relative: relative.into(),
                }
            };
        let companion = asset(
            "companion",
            8,
            MossImageAssetRole::TextEncoder,
            SFT_REPO,
            SFT_REVISION,
            "text_encoder/model-00001-of-00004.safetensors",
            "language_model.weight",
        );
        let imported = asset(
            "imported",
            64,
            MossImageAssetRole::Transformer,
            IMPORTED_TRANSFORMER_REPOSITORY,
            IMPORTED_TRANSFORMER_REVISION,
            IMPORTED_TRANSFORMER_PATH,
            "weight",
        );
        let imported_path = imported.pin.loader_path().to_owned();
        sources.ordinary = vec![companion, imported];
        assert_eq!(
            owned_shard_bytes(&sources, MossImageAcceleration::Off).unwrap(),
            64
        );
        let request = GenerationRequest::default();
        let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        let facts = selected_facts(&sources, MossImageAcceleration::Off, true).unwrap();
        let workspace = request_workspace_bytes(
            request.width,
            request.height,
            1,
            resolved.max_sequence_length,
            branches(&resolved),
        )
        .unwrap();
        assert_eq!(
            estimate(&sources, &resolved, &request, 1, false, true).unwrap(),
            facts.base_bytes + workspace + 64
        );
        std::fs::write(imported_path, vec![0; 65]).unwrap();
        assert!(owned_shard_bytes(&sources, MossImageAcceleration::Off).is_err());
    }

    #[test]
    fn ordered_edit_provider_guard_accepts_one_to_four_only_with_component() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("unused-memory-guard".into()));
        let contract = contract_sources(
            MossImageVariant::Sft,
            &crate::tests::synthetic_sources(),
            true,
        )
        .unwrap();
        let cal = contract
            .calibration
            .as_ref()
            .expect("moss_image_sft publishes calibration");
        let mut context = MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: MemoryNumericTier {
                    precision: spec.precision,
                    quant: None,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: MemoryOptimizationAuthority::Resident,
            calibration_abi: cal.abi,
            calibration_fingerprint: cal.fingerprint.clone(),
            load_shape: spec.load_shape,
            mode: MemoryMode::Edit,
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            reference_resources: None,
            low_res_start: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 10_000_000_000,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1_000_000_000,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "ordered-slots-structural-test".into(),
        };
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        spec.components.insert(
            gen_core::moss_image_edit::EDIT_COMPONENT.into(),
            WeightsSource::Dir("exact-edit-component".into()),
        );
        for count in 1..=4 {
            context.geometry.reference_count = count;
            assert_eq!(
                safety_check(&spec, &contract, &context),
                MemorySafetyDecision::Accept
            );
        }
        let references: Vec<_> = [(32, 32), (16, 48), (48, 16), (16, 48)]
            .into_iter()
            .map(|(width, height)| Image {
                width,
                height,
                pixels: vec![0; (width * height * 3) as usize],
            })
            .collect();
        let request = GenerationRequest {
            width: 512,
            height: 512,
            ..Default::default()
        };
        let mut previous = 0;
        for count in 1..=4 {
            let inputs = gen_core::moss_image_edit::MossImageEditInputs {
                references: &references[..count],
                ..Default::default()
            };
            let bytes = crate::edit::extra_peak(inputs, &request).unwrap();
            assert!(
                bytes > previous,
                "every ordered slot adds residency and attention"
            );
            previous = bytes;
        }
        // Real provider safety budget rejection, before any provider/device callback.
        context.predicted_peak_bytes = previous;
        context.budget.total_bytes = previous - 1;
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.budget.total_bytes = previous;
        assert_eq!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
        let overflowing = GenerationRequest {
            width: u32::MAX,
            height: u32::MAX,
            ..Default::default()
        };
        assert!(crate::edit::extra_peak(
            gen_core::moss_image_edit::MossImageEditInputs {
                references: &references,
                ..Default::default()
            },
            &overflowing
        )
        .is_err());
        context.geometry.reference_count = 5;
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.geometry.reference_count = 4;
        context.use_pid = true;
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.use_pid = false;
        context.has_phases = true;
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.has_phases = false;
        context.geometry.reference_count = 0;
        context.has_reference = false;
        context.mode = MemoryMode::TextToImage;
        spec.components.clear();
        assert_eq!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
    }
    #[test]
    fn preload_admission_prices_the_device_the_registered_loader_creates() {
        let accelerated = cfg!(any(feature = "cuda", feature = "metal"));
        assert_eq!(default_device_is_cpu(), !accelerated);
        // A build for an accelerator may run on a machine without one.
        if let Ok(device) = candle_gen::default_device() {
            assert_eq!(default_device_is_cpu(), device.is_cpu());
        }
    }

    #[test]
    fn static_workspace_is_shared_with_runtime_and_excludes_shard_once() {
        let s = crate::tests::synthetic_sources();
        let request = GenerationRequest::default();
        let r = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        let scratch = request_workspace_bytes(
            request.width,
            request.height,
            1,
            r.max_sequence_length,
            branches(&r),
        )
        .unwrap();
        assert_eq!(estimate(&s, &r, &request, 1, false, true).unwrap(), scratch);
        assert!(request_workspace_bytes(0, 16, 1, 1, 1).is_err());
        assert!(request_workspace_bytes(16, 16, 1, 0, 1).is_err());
        assert!(request_workspace_bytes(16, 16, 0, 1, 1).is_err());
        assert!(request_workspace_bytes(16, 16, 1, 1, 4).is_err());
    }
    #[test]
    fn four_megapixel_eight_step_admission_uses_bounded_attention() {
        let mut s = crate::tests::synthetic_sources();
        s.mixed = Some(vec![]);
        let mut request = GenerationRequest {
            width: 2048,
            height: 2048,
            steps: Some(8),
            ..Default::default()
        };
        request.extensions.moss_image = Some(MossImageExtension::from_options(MossImageOptions {
            acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            ..Default::default()
        }));
        let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        assert_eq!(resolved.max_sequence_length, 4096);
        assert_eq!(branches(&resolved), 1);
        let bounded = estimate(&s, &resolved, &request, 1, false, true).unwrap();
        let facts = selected_facts(&s, resolved.acceleration, true).unwrap();
        let assets = facts.base_bytes + facts.overlay_bytes;
        // At 4MP the bounded transformer scratch is below the VAE's: 19.5 GiB of activations and
        // two 4 GiB convolution buffers.
        assert_eq!(
            bounded,
            assets + (39 * 1024_u64.pow(3)) / 2 + 8 * 1024_u64.pow(3) + 512 * 1024 * 1024
        );
        assert_eq!(
            bounded,
            assets + request_workspace_bytes(2048, 2048, 1, 4096, 1).unwrap()
        );
        assert!(estimate(&s, &resolved, &request, 2, false, true).unwrap() > bounded);
    }

    /// SW-7692: what the reference encoder reserved above the loaded text encoder on an RTX PRO 6000
    /// (CUDA pool high-water). Loading the transformer shares the phase, so 1024 is an upper bound.
    #[test]
    fn encode_price_covers_the_measured_encoder() {
        for (edge, reserved_gb) in [(1024u64, 14.9), (1536, 18.5), (2048, 25.2)] {
            let priced = encode_workspace(edge * edge) as f64 / 1e9;
            assert!(
                priced >= reserved_gb && priced <= reserved_gb * 1.5,
                "{edge}: priced {priced:.2} GB, measured {reserved_gb} GB"
            );
        }
    }

    /// SW-7692: an edit used to be priced for whole FP32 score matrices, 271 GB at 2048x2048.
    #[test]
    fn edit_attention_is_priced_at_the_blocks_it_runs_in() {
        let eager = 5 * 4 * u64::from(ATTENTION_CHUNK_SIZE);
        let ordinary = 2 * 4 * candle_gen::ATTN_SCORES_BUDGET as u64;
        // Small enough to run whole: five values per score, less the two already priced.
        assert_eq!(
            edit_attention_bytes(300, 200),
            24 * (300 * 500 * 20 - 300 * 300 * 8)
        );
        // References far larger than the body: only their own blocks are left to price.
        let wide = edit_attention_bytes(16, 65_536);
        assert!(wide <= eager && wide > eager / 2, "{wide}");
        // The text-to-image budget already covers a large body, whatever it attends to.
        for references in [1024, 16_384, 65_536] {
            let bytes = edit_attention_bytes(20_480, references);
            assert!(bytes < ordinary / 100, "{references}: {bytes}");
        }
        // Between the two, a body under budget alone is priced up to the budget it now fills.
        let filled = edit_attention_bytes(5_120, 4_096);
        assert!(
            filled > ordinary / 3 && filled + 24 * 5_120 * 5_120 * 8 <= ordinary,
            "{filled}"
        );
    }

    /// The transformer is never loaded while references encode, so an edit is priced at the larger
    /// phase, and only the encode phase grows with the encoder's scratch.
    #[test]
    fn edit_estimate_is_the_larger_of_encoding_and_rendering() {
        let s = crate::tests::synthetic_sources();
        let request = GenerationRequest {
            width: 512,
            height: 512,
            ..Default::default()
        };
        let r = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        let references = [Image {
            width: 2048,
            height: 2048,
            pixels: vec![0; 2048 * 2048 * 3],
        }];
        let price = |reference_max_edge| {
            let inputs = gen_core::moss_image_edit::MossImageEditInputs {
                references: &references,
                reference_max_edge,
                ..Default::default()
            };
            let render = estimate(&s, &r, &request, 1, false, false).unwrap()
                + crate::edit::extra_peak(inputs, &request).unwrap();
            let encode = crate::edit::reference_encode_peak(inputs).unwrap() + FIXED_OVERHEAD_BYTES;
            let priced = edit_estimate(&s, &r, &request, inputs, 1, false, false).unwrap();
            assert_eq!(priced, render.max(encode));
            (render, encode)
        };
        let (render, encode) = price(256);
        assert!(render > encode);
        let (render, encode) = price(2048);
        assert!(encode > render);
    }

    #[test]
    fn bounded_workspace_preserves_dense_cost_below_the_runtime_chunk_threshold() {
        let bounded = workspace(256, 256, 1, 17, 3, inference_attention_budget()).unwrap();
        let dense = workspace(256, 256, 1, 17, 3, AttentionBudget::UNBOUNDED).unwrap();
        assert_eq!(bounded.denoise, dense.denoise);
        assert_eq!(bounded.text, dense.text);
        assert_eq!(bounded.decode, dense.decode);
    }

    #[test]
    fn selected_facts_price_only_selected_headers_and_charge_largest_owned_shard_once() {
        let mut s = crate::tests::synthetic_sources();
        let tmp = tempfile::tempdir().unwrap();
        let mut add = |file: &str, role, repo, revision, relative: &str, name: &str, n: usize| {
            let path = tmp.path().join(file);
            std::fs::write(&path, file).unwrap();
            let pin = PinnedWeightsFile::pin(path).unwrap();
            let h = weightsmeta::SafetensorsTensorHeader {
                name: name.into(),
                dtype: weightsmeta::Dtype::F32,
                shape: vec![n],
                data_bytes: (n * 4) as u64,
            };
            s.headers.insert(*pin.content_sha256().unwrap(), vec![h]);
            crate::loader::Asset {
                #[cfg(feature = "test-support")]
                fixture_digest: None,
                pin,
                role,
                repo,
                revision,
                relative: relative.into(),
            }
        };
        let base = add(
            "base",
            MossImageAssetRole::Transformer,
            SFT_REPO,
            SFT_REVISION,
            "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
            "weight",
            6,
        );
        let full = add(
            "full",
            MossImageAssetRole::Transformer,
            DMD_REPO,
            DMD_REVISION,
            "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
            "weight",
            6,
        );
        let q = add(
            "Q",
            MossImageAssetRole::DmdDataspace,
            DMD_REPO,
            DMD_REVISION,
            "dataspace.safetensors",
            "latent_mix.Q",
            4,
        );
        let lora = add(
            "lora",
            MossImageAssetRole::DmdLora,
            DMD_REPO,
            DMD_REVISION,
            "lora.safetensors",
            "lora",
            3,
        );
        let time = add(
            "time",
            MossImageAssetRole::DmdTime,
            DMD_REPO,
            DMD_REVISION,
            "time_embedding.safetensors",
            "time",
            2,
        );
        let turbo4_lora = add(
            "turbo4-lora",
            MossImageAssetRole::DmdLora,
            TURBO4_REPO,
            TURBO4_REVISION,
            TURBO4_LORA_FILE,
            "lora",
            5,
        );
        s.ordinary = vec![base];
        s.full = Some(vec![full, q.clone()]);
        s.mixed = Some(vec![lora, time, q]);
        let off = selected_facts(&s, MossImageAcceleration::Off, true).unwrap();
        assert_eq!(off.transformer_bytes, 12);
        assert_eq!(off.overlay_bytes, 0);
        let full = selected_facts(
            &s,
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            true,
        )
        .unwrap();
        assert_eq!(full.transformer_bytes, 24);
        assert_eq!(full.overlay_bytes, 16);
        let mixed = selected_facts(
            &s,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            true,
        )
        .unwrap();
        assert_eq!(mixed.transformer_bytes, 12);
        assert!(mixed.overlay_bytes > 36);
        let dmd = s.mixed.replace(vec![turbo4_lora]);
        let turbo4 = selected_facts(&s, MossImageAcceleration::Turbo4Bf16, true).unwrap();
        // BF16 backbone plus the FP32 factors: no replacement tensors and no FP32 islands.
        assert_eq!(turbo4.transformer_bytes, 12);
        assert_eq!(turbo4.overlay_bytes, 20);
        s.mixed = dmd;
        let request = GenerationRequest::default();
        let mut r = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        for mode in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
        ] {
            r.acceleration = mode;
            let f = selected_facts(&s, mode, true).unwrap();
            let workspace = request_workspace_bytes(
                request.width,
                request.height,
                1,
                r.max_sequence_length,
                branches(&r),
            )
            .unwrap();
            let shard = owned_shard_bytes(&s, mode).unwrap();
            assert_eq!(
                estimate(&s, &r, &request, 1, false, true).unwrap(),
                f.base_bytes + f.overlay_bytes + workspace + shard
            );
        }
        let off = estimate(
            &s,
            &MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap(),
            &request,
            1,
            false,
            true,
        )
        .unwrap();
        for a in s.full.iter().flatten().chain(s.mixed.iter().flatten()) {
            std::fs::remove_file(a.pin.loader_path()).ok();
        }
        assert_eq!(
            estimate(
                &s,
                &MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap(),
                &request,
                1,
                false,
                true
            )
            .unwrap(),
            off
        );
        assert!(selected_facts(
            &s,
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            true
        )
        .is_err());
        let adapter = tmp.path().join("custom.safetensors");
        let tensor = candle_gen::candle_core::Tensor::ones(
            (2, 3),
            candle_gen::candle_core::DType::F32,
            &candle_gen::candle_core::Device::Cpu,
        )
        .unwrap();
        let tensors =
            std::collections::HashMap::from([("layers.0.proj.q.lora_A.weight".to_owned(), tensor)]);
        candle_gen::candle_core::safetensors::save(&tensors, &adapter).unwrap();
        let headers = weightsmeta::safetensors_path_tensor_headers(&adapter).unwrap();
        let actual = headers.iter().map(|h| h.data_bytes).sum::<u64>();
        assert!(
            std::fs::metadata(&adapter).unwrap().len() > actual,
            "file/header bytes must not masquerade as resident factors"
        );
        s.adapter_pins = vec![PinnedWeightsFile::pin(&adapter).unwrap()];
        s.spec.adapters = vec![AdapterSpec {
            path: adapter,
            scale: 1.,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        }];
        let adapted = selected_facts(&s, MossImageAcceleration::Off, true).unwrap();
        assert_eq!(adapted.overlay_bytes, actual);
        let footprint = footprint_sources(&s, true).unwrap();
        assert_eq!(footprint.dit, adapted.transformer_bytes + actual);
        let contract = contract_sources(MossImageVariant::Sft, &s, true).unwrap();
        assert_eq!(contract.asset_facts.overlay_bytes, actual);
        assert_eq!(
            contract.asset_facts.base_bytes + contract.asset_facts.overlay_bytes,
            footprint.dit + footprint.text_encoder + footprint.vae,
            "adapter must be charged exactly once in the public memory contract"
        );
    }

    #[test]
    fn resident_deferred_load_and_memory_options_align_with_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-moss".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(LoadShape::DeferredMaterialization);
        // Loader must not reject (Resident, DeferredMaterialization) with an offload-policy error.
        let load_err = crate::MossImageGenerator::load_on_device(
            MossImageVariant::Sft,
            &spec,
            candle_gen::candle_core::Device::Cpu,
        )
        .err()
        .expect("nonexistent dir still fails source resolution");
        assert!(
            !load_err.to_string().contains("OffloadPolicy::Sequential"),
            "unexpected offload-policy rejection: {load_err}"
        );

        let req = GenerationRequest::default();
        let default_opts = resolve_request_memory_options(&spec, &req).unwrap();
        assert!(!default_opts.stage_residency);
        assert_eq!(
            default_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let mut non_staged = req.clone();
        non_staged.memory = Some(GenerationMemory::default());
        let non_staged_opts = resolve_request_memory_options(&spec, &non_staged).unwrap();
        assert!(!non_staged_opts.stage_residency);
        assert_eq!(
            non_staged_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let mut streamed = req.clone();
        streamed.memory = Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
            transformer_window_component: Some(TransformerComponent::Dit),
            ..Default::default()
        });
        let streamed_opts = resolve_request_memory_options(&spec, &streamed).unwrap();
        assert!(streamed_opts.stage_residency);
        assert_eq!(
            streamed_opts.stream_window_size,
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );

        let eager_spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-moss".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::EagerMaterialization);
        assert!(resolve_request_memory_options(&eager_spec, &streamed).is_err());
    }
}
