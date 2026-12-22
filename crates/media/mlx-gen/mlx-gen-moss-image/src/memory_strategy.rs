//! Structural resident admission. No unmeasured calibration or unused optimization lever.
use crate::loader::Sources;
use gen_core_moss_image::{moss_image, moss_image_edit};
use mlx_gen::gen_core::moss_image::MossImageVariant;
use mlx_gen::gen_core::*;

/// Asset residency for the explicitly selected policy. Optional cached files do not imply a
/// loaded renderer. Bounded header parsing uses unchanged authenticated content pins;
/// materialization authenticates full consumed bytes. No tensors or Metal work are constructed.
pub fn selected_asset_facts(
    variant: MossImageVariant,
    spec: &LoadSpec,
    mode: moss_image::MossImageAcceleration,
) -> Result<MemoryAssetFacts> {
    selected_asset_facts_with_check(variant, spec, mode, &mut || Ok(()))
}

/// Cooperative metadata admission. The caller owns cancellation/deadline policy; checks also run
/// on identity/cache hits, during source authentication and between bounded header reads.
pub fn selected_asset_facts_with_check(
    variant: MossImageVariant,
    spec: &LoadSpec,
    mode: moss_image::MossImageAcceleration,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<MemoryAssetFacts> {
    let sources = Sources::selected_with_check(variant, spec, mode, check).map_err(Error::from)?;
    selected_source_facts_with_check(&sources, spec, mode, check)
}

fn selected_source_facts_with_check(
    sources: &Sources,
    spec: &LoadSpec,
    mode: moss_image::MossImageAcceleration,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<MemoryAssetFacts> {
    let mut facts = selected_facts_with(sources, mode, |asset| {
        asset.headers_with_check(check).map_err(Error::from)
    })?;
    for adapter in &spec.adapters {
        check()?;
        let bytes =
            crate::adapters::estimated_bytes(std::slice::from_ref(adapter), &sources.config)
                .map_err(Error::from)?;
        check()?;
        facts.overlay_bytes = facts
            .overlay_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::Unsupported("MOSS adapter residency overflow".into()))?;
    }
    check()?;
    Ok(facts)
}

/// Cold typed edit admission before loading a generator or constructing MLX tensors.
/// Validates request semantics and pinned component metadata, then includes ordinary
/// assets, reference encoding, edit adapter, K/V and request-specific scratch.
/// Host-side authentication may read source files; this is a structural estimate,
/// not a measured peak or a credit for previously retained allocations.
pub fn edit_request_peak(
    variant: MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    inputs: moss_image_edit::MossImageEditInputs<'_>,
) -> Result<u64> {
    crate::model::MossImage::validate_load_spec(spec).map_err(Error::from)?;
    inputs.validate()?;
    let request = moss_image_edit::edit_request(request)?;
    let (resolved, count) =
        crate::model::MossImage::validate_request_inputs(variant, spec, &request, inputs.advanced)
            .map_err(Error::from)?;
    let edit = crate::edit::extra_peak(inputs, &request).map_err(Error::from)?;
    crate::edit::EditAssets::prepare(spec).map_err(Error::from)?;
    let sources = Sources::selected(variant, spec, resolved.acceleration).map_err(Error::from)?;
    let assets =
        selected_source_facts_with_check(&sources, spec, resolved.acceleration, &mut || Ok(()))?;
    let workspace = sources
        .request_workspace_bytes(
            request.width,
            request.height,
            count,
            resolved.max_sequence_length,
            crate::model::request_branches(&resolved),
        )
        .map_err(Error::from)?;
    workspace
        .checked_add(assets.base_bytes)
        .and_then(|n| n.checked_add(assets.overlay_bytes))
        .and_then(|n| n.checked_add(edit))
        .ok_or_else(|| Error::Unsupported("MOSS edit peak overflow".into()))
}

pub(crate) fn facts(s: &Sources) -> Result<MemoryAssetFacts> {
    selected_facts(s, moss_image::MossImageAcceleration::Off)
}

pub(crate) fn selected_facts(
    s: &Sources,
    mode: moss_image::MossImageAcceleration,
) -> Result<MemoryAssetFacts> {
    selected_facts_with(s, mode, |asset| asset.headers().map_err(Error::from))
}

fn selected_facts_with(
    s: &Sources,
    mode: moss_image::MossImageAcceleration,
    mut headers_for: impl FnMut(
        &crate::loader::Asset,
    ) -> Result<Vec<weightsmeta::SafetensorsTensorHeader>>,
) -> Result<MemoryAssetFacts> {
    let headers = s
        .mode_assets(mode)
        .map_err(Error::from)?
        .into_iter()
        .filter(|a| a.relative.ends_with(".safetensors"))
        .map(|a| headers_for(a).map(|headers| (a.role, headers)))
        .collect::<Result<Vec<_>>>()?;
    sum_selected_headers(mode, &headers)
}

fn frozen_hf_norm(name: &str) -> bool {
    if name == "language_model.norm.weight" {
        return true;
    }
    name.strip_prefix("language_model.layers.")
        .and_then(|name| name.split_once('.'))
        .is_some_and(|(layer, tail)| {
            layer.parse::<usize>().is_ok()
                && matches!(
                    tail,
                    "input_layernorm.weight"
                        | "post_attention_layernorm.weight"
                        | "self_attn.q_norm.weight"
                        | "self_attn.k_norm.weight"
                )
        })
}

fn sum_selected_headers(
    mode: moss_image::MossImageAcceleration,
    selected: &[(
        moss_image::MossImageAssetRole,
        Vec<weightsmeta::SafetensorsTensorHeader>,
    )],
) -> Result<MemoryAssetFacts> {
    use moss_image::{MossDmdPrecision, MossImageAcceleration, MossImageAssetRole};
    let mut f = MemoryAssetFacts::default();
    for (role, headers) in selected {
        for h in headers {
            let target = match role {
                MossImageAssetRole::TextEncoder if h.name.starts_with("language_model.") => {
                    &mut f.conditioning_bytes
                }
                MossImageAssetRole::Vae
                    if h.name.starts_with("decoder.")
                        || h.name.starts_with("post_quant_conv.")
                        || h.name == "bn.running_mean"
                        || h.name == "bn.running_var" =>
                {
                    &mut f.decoder_bytes
                }
                MossImageAssetRole::Transformer => &mut f.transformer_bytes,
                MossImageAssetRole::DmdLora | MossImageAssetRole::DmdDataspace => {
                    &mut f.overlay_bytes
                }
                // Replacement tensors replace the original time/bias tensors. The FP32 width
                // delta is priced below; charging their full payload again would double count.
                _ => continue,
            };
            // The VAE and MOSS-only zero-centered Qwen norm multipliers are F32 resident
            // arrays. Price the derived arrays, not just their BF16 checkpoint payloads.
            let bytes = if (mode == MossImageAcceleration::Turbo8Fp32
                && *role == MossImageAssetRole::Transformer)
                || *role == MossImageAssetRole::Vae
                // The DMD2 LoRA is published in BF16 and applied in FP32.
                || *role == MossImageAssetRole::DmdLora
                || (*role == MossImageAssetRole::TextEncoder && frozen_hf_norm(&h.name))
            {
                h.materialized_bytes(4)?
            } else {
                h.data_bytes
            };
            *target = target
                .checked_add(bytes)
                .ok_or_else(|| Error::Unsupported("MOSS resident bytes overflow".into()))?;
            if mode == MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16)
                && *role == MossImageAssetRole::Transformer
                && (h.name.starts_with("time_embedding.")
                    || h.name.starts_with("shared_block_modulation.")
                    || h.name.starts_with("video_head_modulation."))
            {
                let extra = h
                    .materialized_bytes(4)?
                    .checked_sub(h.data_bytes)
                    .ok_or_else(|| {
                        Error::Unsupported("MOSS island source wider than FP32".into())
                    })?;
                f.overlay_bytes = f
                    .overlay_bytes
                    .checked_add(extra)
                    .ok_or_else(|| Error::Unsupported("MOSS island bytes overflow".into()))?;
            }
        }
    }
    f.base_bytes = f
        .transformer_bytes
        .checked_add(f.conditioning_bytes)
        .and_then(|n| n.checked_add(f.decoder_bytes))
        .ok_or_else(|| Error::Unsupported("MOSS base bytes overflow".into()))?;
    Ok(f)
}
/// One adapter-inclusive fact set supplies both the stored safety contract and the load peak.
/// Request peaks select their own raw mode facts and add the custom stack once, not this peak.
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_TILE_EDGE: u32 = 768;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
pub const BASE_CALIBRATION_FINGERPRINT: &str = "moss-image-base-mlx-v1";
pub const SFT_CALIBRATION_FINGERPRINT: &str = "moss-image-sft-mlx-v1";

const MOSS_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::PixelCount,
];

const MOSS_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const MOSS_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

pub(crate) fn loaded_admission(
    v: MossImageVariant,
    spec: &LoadSpec,
    mut facts: MemoryAssetFacts,
    custom: u64,
    staging: u64,
) -> Result<(MemoryProviderContract, u64)> {
    facts.overlay_bytes = facts
        .overlay_bytes
        .checked_add(custom)
        .ok_or_else(|| Error::Unsupported("MOSS adapter residency overflow".into()))?;
    let peak = facts
        .base_bytes
        .checked_add(facts.overlay_bytes)
        .and_then(|v| v.checked_add(staging))
        .ok_or_else(|| Error::Unsupported("MOSS load peak overflow".into()))?;
    Ok((contract_with_facts_for_spec(v, spec, facts), peak))
}

pub(crate) fn moss_memory_contract_spec(variant: MossImageVariant) -> RouteMemoryContractSpec {
    let calibration = match variant {
        MossImageVariant::Base => BASE_CALIBRATION_FINGERPRINT,
        MossImageVariant::Sft => SFT_CALIBRATION_FINGERPRINT,
    };
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: &[DECODE_OVERLAP],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: MOSS_WINDOW_SIZES,
            components: MOSS_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: true,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: MOSS_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(calibration),
            production_default: RouteCalibrationSource::Fixed(calibration),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(RouteStaticArchitectureFacts {
            attention_heads: Some(24),
            head_dim: Some(128),
            transformer_blocks: Some(42),
            patch_size: Some(1),
            latent_channels: Some(128),
            vae_spatial_scale: Some(16),
            vae_temporal_scale: None,
            // FP32 is the widest reachable denoise activation policy (mixed/full DMD).
            activation_dtype_width: Some(4),
        }),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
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

pub(crate) fn contract_with_facts_for_spec(
    v: MossImageVariant,
    spec: &LoadSpec,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    let runtime = RouteMemoryRuntimeFacts {
        asset_facts: f,
        ..RouteMemoryRuntimeFacts::default()
    };
    crate::model::route_for(v)
        .derive_memory_contract_with_overrides(spec, RouteMemoryDerivationMode::Production, runtime)
        .expect("MOSS route contract derivation")
}

#[cfg(test)]
pub(crate) fn contract_with_facts(
    v: MossImageVariant,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    contract_with_facts_for_spec(
        v,
        &LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new())),
        f,
    )
}

pub(crate) fn runtime_facts(
    v: MossImageVariant,
    spec: &LoadSpec,
) -> Result<RouteMemoryRuntimeFacts> {
    let s = Sources::prepare(v, spec).map_err(Error::from)?;
    let mut facts = facts(&s)?;
    facts.overlay_bytes = facts
        .overlay_bytes
        .checked_add(
            crate::adapters::estimated_bytes(&spec.adapters, &s.config).map_err(Error::from)?,
        )
        .ok_or_else(|| Error::Unsupported("MOSS adapter residency overflow".into()))?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts,
        ..RouteMemoryRuntimeFacts::default()
    })
}

pub(crate) fn contract(v: MossImageVariant, spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route_for(v).memory_contract_for_route(spec)
}
#[cfg(test)]
pub(crate) fn fixture(v: MossImageVariant, spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route_for(v).weights_free_memory_contract(spec)
}
pub(crate) const PUBLISHED_SOURCE_STAGING_BYTES: u64 = 5_362_224_248;

/// Conservative structural workspace, including expanded outputs, context and sequential branches.
/// This is an estimate, not a measured calibration rung.
pub fn request_workspace_bytes(
    width: u32,
    height: u32,
    expanded: usize,
    context: u32,
    branches: u32,
) -> Result<u64> {
    request_workspace_bytes_for_mode(
        width,
        height,
        expanded,
        context,
        branches,
        moss_image::MossImageAcceleration::Off,
    )
}
/// The four-step FP32 package has larger shards than the original published bundles.
/// Keep cold admission and the provider's selected-source estimate on the same bound.
pub fn request_workspace_bytes_for_mode(
    width: u32,
    height: u32,
    expanded: usize,
    context: u32,
    branches: u32,
    mode: moss_image::MossImageAcceleration,
) -> Result<u64> {
    let staging = published_source_staging_bytes(mode)?;
    request_workspace_bytes_with_staging(width, height, expanded, context, branches, staging)
}
/// FP32 eight-step sampling casts the original parent; Base and SFT shards are the same size. Lazy
/// casts may retain the BF16 source until materialization, so charge that transient in workspace,
/// never residency.
pub(crate) fn published_source_staging_bytes(
    mode: moss_image::MossImageAcceleration,
) -> Result<u64> {
    let staging = if mode == moss_image::MossImageAcceleration::Turbo4Fp32 {
        moss_image::MOSS_IMAGE_ASSETS
            .iter()
            .filter(|asset| asset.repository == moss_image::TURBO4_REPO)
            .map(|asset| asset.bytes)
            .max()
            .unwrap_or(0)
            .max(PUBLISHED_SOURCE_STAGING_BYTES)
    } else {
        PUBLISHED_SOURCE_STAGING_BYTES
    };
    let cast_sources = if mode == moss_image::MossImageAcceleration::Turbo8Fp32 {
        moss_image::MOSS_IMAGE_ASSETS
            .iter()
            .filter(|asset| {
                asset.repository == moss_image::SFT_REPO
                    && asset.relative_path.starts_with("transformer/")
                    && asset.relative_path.ends_with(".safetensors")
            })
            .try_fold(0u64, |sum, asset| sum.checked_add(asset.bytes))
            .ok_or_else(|| Error::Unsupported("MOSS FP32 cast workspace overflow".into()))?
    } else {
        0
    };
    staging
        .checked_add(cast_sources)
        .ok_or_else(|| Error::Unsupported("MOSS staging overflow".into()))
}
/// Internal source-staging adjunction. The public released-model estimate remains byte-for-byte
/// equivalent; imported sources and verified fixtures supply their selected staging bound.
pub(crate) fn request_workspace_bytes_with_staging(
    width: u32,
    height: u32,
    expanded: usize,
    context: u32,
    branches: u32,
    source_staging: u64,
) -> Result<u64> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(16)
        || !height.is_multiple_of(16)
        || expanded == 0
        || context == 0
        || context > 4096
        || !(1..=3).contains(&branches)
    {
        return Err(Error::Unsupported("invalid MOSS estimate geometry".into()));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| Error::Unsupported("MOSS pixels overflow".into()))?;
    let latent = pixels / 256;
    let seq = latent
        .checked_add(u64::from(context))
        .ok_or_else(|| Error::Unsupported("MOSS sequence overflow".into()))?;
    let b =
        u64::try_from(expanded).map_err(|_| Error::Unsupported("MOSS batch overflow".into()))?;
    let linear = seq
        .checked_mul(4 * (3072 * 12 + 8192 * 4))
        .ok_or_else(|| Error::Unsupported("MOSS scratch overflow".into()))?;
    let attention = seq
        .checked_mul(seq)
        .and_then(|n| n.checked_mul(24 * 4))
        .ok_or_else(|| Error::Unsupported("MOSS attention overflow".into()))?;
    let outputs = latent
        .checked_mul(128 * 4)
        .and_then(|n| n.checked_mul(b))
        .and_then(|n| n.checked_mul(u64::from(branches) + 4))
        .ok_or_else(|| Error::Unsupported("MOSS output scratch overflow".into()))?;
    let embeddings = u64::from(context)
        .checked_mul(4096 * 4)
        .and_then(|n| n.checked_mul(b))
        .and_then(|n| n.checked_mul(u64::from(branches)))
        .ok_or_else(|| Error::Unsupported("MOSS conditioning overflow".into()))?;
    // Small VAE FP32 activation envelope and one owned source-shard staging buffer.
    let decode = pixels
        .checked_mul(96 * 4 * 6)
        .ok_or_else(|| Error::Unsupported("MOSS decode scratch overflow".into()))?;
    linear
        .checked_add(attention)
        .and_then(|n| n.checked_add(outputs))
        .and_then(|n| n.checked_add(embeddings))
        .and_then(|n| n.checked_add(decode))
        .and_then(|n| n.checked_add(source_staging))
        .ok_or_else(|| Error::Unsupported("MOSS peak overflow".into()))
}
pub(crate) fn safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if (context.geometry.reference_count != 0
        && !((1..=4).contains(&context.geometry.reference_count)
            && spec
                .components
                .contains_key(mlx_gen::gen_core::moss_image_edit::EDIT_COMPONENT)))
        || context.use_pid
        || context.has_phases
    {
        return MemorySafetyDecision::Reject {
            reason: "MOSS supports text generation or one to four typed edit reference slots with its exact edit component; PID/phases are unsupported".into(),
        };
    }
    default_registered_memory_strategy_safety_check(spec, contract, context)
}

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> Result<()> {
    if context.geometry.reference_count != 0 || context.use_pid || context.has_phases {
        return Err(Error::Unsupported(
            "MOSS supports text generation or one to four typed edit reference slots with its exact edit component; PID/phases are unsupported".into(),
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
) -> Result<Vec<MemoryBehaviorFixture>> {
    standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn prepare_execution_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> Result<Option<MemoryRunHandle<'static>>> {
    let variant = if contract.provider_id == MossImageVariant::Base.provider_id() {
        MossImageVariant::Base
    } else {
        MossImageVariant::Sft
    };
    let provider_id = variant.provider_id();
    let lifetimes = ComponentLifetimes::from_residency_surface(
        &crate::model::route_for(variant).structure.residency,
    );
    let blocks = contract.architecture_facts.transformer_blocks.unwrap_or(42) as usize;
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety(spec, contract, context),
        cleanup,
        provider_id,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(blocks)
        },
    )
}

fn prepare_admitted_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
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

#[derive(Clone, Debug, Default)]
pub(crate) struct MossMemoryOptions {
    pub(crate) stage_residency: bool,
    pub(crate) decode_tiling: Option<mlx_gen::tiling::TilingConfig>,
    pub(crate) attn_budget: Option<u64>,
    pub(crate) stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> Result<MossMemoryOptions> {
    let Some(memory) = req.memory else {
        return Ok(MossMemoryOptions {
            stage_residency: spec.offload_policy == OffloadPolicy::Sequential,
            decode_tiling: None,
            attn_budget: None,
            stream_window_size: (spec.load_shape == LoadShape::DeferredMaterialization)
                .then_some(TRANSFORMER_WINDOW_SIZE as usize),
        });
    };

    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(Error::Unsupported(format!(
                "MOSS decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(mlx_gen::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(Error::Unsupported(
            "MOSS decode tile geometry requires tile_vae_decode = true".into(),
        ));
    } else {
        None
    };

    let attn_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(Error::Unsupported(format!(
                "MOSS attention chunk size {chunk} is outside published domain ({ATTENTION_CHUNK_SIZE})"
            )));
        }
        Some(chunk as u64)
    } else if memory.attention_chunk_size.is_some() {
        return Err(Error::Unsupported(
            "MOSS attention_chunk_size requires chunk_attention = true".into(),
        ));
    } else {
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(Error::Unsupported(
                "MOSS stream_transformer_blocks requires stage_residency = true".into(),
            ));
        }
        if spec.load_shape != LoadShape::DeferredMaterialization {
            return Err(Error::Unsupported(
                "MOSS stream_transformer_blocks requires DeferredMaterialization".into(),
            ));
        }
        if !spec.adapters.is_empty() {
            return Err(Error::Unsupported(
                "MOSS stream_transformer_blocks does not support runtime adapters".into(),
            ));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != TransformerComponent::Dit {
                return Err(Error::Unsupported(format!(
                    "MOSS unsupported transformer_window_component {component:?}"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if window != TRANSFORMER_WINDOW_SIZE {
            return Err(Error::Unsupported(format!(
                "MOSS transformer_window_size {window} is outside published domain ({TRANSFORMER_WINDOW_SIZE})"
            )));
        }
        Some(window as usize)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(Error::Unsupported(
            "MOSS transformer window parameters require stream_transformer_blocks = true".into(),
        ));
    } else if spec.load_shape == LoadShape::DeferredMaterialization {
        if !spec.adapters.is_empty() {
            return Err(Error::Unsupported(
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
        attn_budget,
        stream_window_size,
    })
}

#[cfg(test)]
mod cpu_tests {
    #[test]
    fn ordered_edit_provider_guard_accepts_one_to_four_only_with_component() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("unused-memory-guard".into()));
        let contract = contract_with_facts(MossImageVariant::Sft, MemoryAssetFacts::default());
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
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        spec.components.insert(
            moss_image_edit::EDIT_COMPONENT.into(),
            WeightsSource::Dir("exact-edit-component".into()),
        );
        for count in 1..=4 {
            context.geometry.reference_count = count;
            assert_eq!(
                safety(&spec, &contract, &context),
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
            let inputs = mlx_gen::gen_core::moss_image_edit::MossImageEditInputs {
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
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.budget.total_bytes = previous;
        assert_eq!(
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
        let overflowing = GenerationRequest {
            width: u32::MAX,
            height: u32::MAX,
            ..Default::default()
        };
        assert!(crate::edit::extra_peak(
            mlx_gen::gen_core::moss_image_edit::MossImageEditInputs {
                references: &references,
                ..Default::default()
            },
            &overflowing
        )
        .is_err());
        context.geometry.reference_count = 5;
        assert!(matches!(
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.geometry.reference_count = 4;
        context.use_pid = true;
        assert!(matches!(
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.use_pid = false;
        context.has_phases = true;
        assert!(matches!(
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.has_phases = false;
        context.geometry.reference_count = 0;
        context.has_reference = false;
        context.mode = MemoryMode::TextToImage;
        spec.components.clear();
        assert_eq!(
            safety(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
    }
    #[test]
    fn weights_free_surfaces_retain_frozen_geometry_without_claiming_assets_sc26323() {
        let preset = moss_image::MossImageConfig::default();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-moss-surface".into()));
        for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
            let surface = fixture(variant, &spec).unwrap();
            assert_eq!(surface.asset_facts, MemoryAssetFacts::default());
            let facts = surface.architecture_facts;
            assert_eq!(facts.attention_heads, Some(preset.num_heads as u32));
            assert_eq!(facts.head_dim, Some((preset.dim / preset.num_heads) as u32));
            assert_eq!(facts.transformer_blocks, Some(preset.num_layers as u32));
            assert_eq!(facts.latent_channels, Some(preset.latent_channels as u32));
            assert_eq!(facts.patch_size, Some(1));
            assert_eq!(facts.vae_spatial_scale, Some(crate::SIZE_MULTIPLE));
            assert_eq!(facts.vae_temporal_scale, None);
        }
    }
    use super::*;
    #[test]
    fn cached_optional_assets_only_price_the_selected_renderer() {
        use crate::loader::Asset;
        use moss_image::{MossDmdPrecision, MossImageAcceleration, MossImageAssetRole};
        use weightsmeta::{Dtype, SafetensorsTensorHeader};
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let pin = PinnedWeightsFile::pin(tmp.path()).unwrap();
        let asset = |role, relative: &str| Asset {
            #[cfg(feature = "test-support")]
            fixture_digest: None,
            role,
            relative: relative.into(),
            pin: pin.clone(),
            repo: "test",
            revision: "test",
        };
        let mut sources = Sources {
            selection: None,
            ordinary: vec![
                asset(MossImageAssetRole::Transformer, "ordinary.safetensors"),
                asset(MossImageAssetRole::TextEncoder, "text.safetensors"),
                asset(MossImageAssetRole::Vae, "vae.safetensors"),
            ],
            optional: vec![],
            config: moss_image::MossImageConfig::default(),
        };
        let header = |name: &str, dtype, bytes| SafetensorsTensorHeader {
            name: name.into(),
            dtype,
            shape: vec![2],
            data_bytes: bytes,
        };
        let headers = |a: &Asset| {
            Ok(match a.relative.as_str() {
                "ordinary.safetensors" => vec![
                    header("time_embedding.0.weight", Dtype::BF16, 4),
                    header("layers.0.q.weight", Dtype::BF16, 4),
                ],
                "full.safetensors" => vec![
                    header("time_embedding.0.weight", Dtype::F32, 8),
                    header("layers.0.q.weight", Dtype::F32, 8),
                ],
                "text.safetensors" => vec![
                    header("language_model.embed_tokens.weight", Dtype::BF16, 4),
                    header("visual.unused", Dtype::BF16, 4),
                ],
                "vae.safetensors" => vec![
                    header("decoder.conv.weight", Dtype::BF16, 4),
                    header("encoder.unused", Dtype::BF16, 4),
                ],
                "lora.safetensors" => vec![header("lora.weight", Dtype::F32, 8)],
                "time.safetensors" => vec![header("time_embedding.0.weight", Dtype::F32, 8)],
                "dataspace.safetensors" => vec![header("Q", Dtype::F32, 8)],
                _ => unreachable!(),
            })
        };
        let off_before =
            selected_facts_with(&sources, MossImageAcceleration::Off, headers).unwrap();
        sources.optional = vec![
            asset(MossImageAssetRole::Transformer, "full.safetensors"),
            asset(MossImageAssetRole::DmdLora, "lora.safetensors"),
            asset(MossImageAssetRole::DmdTime, "time.safetensors"),
            asset(MossImageAssetRole::DmdDataspace, "dataspace.safetensors"),
        ];
        let off = selected_facts_with(&sources, MossImageAcceleration::Off, |a| {
            assert!(!sources
                .optional
                .iter()
                .any(|candidate| candidate.relative == a.relative));
            headers(a)
        })
        .unwrap();
        assert_eq!(off.base_bytes, off_before.base_bytes);
        assert_eq!(off.overlay_bytes, 0);
        assert_eq!(
            (
                off.transformer_bytes,
                off.conditioning_bytes,
                off.decoder_bytes
            ),
            (8, 4, 8)
        );
        let mixed = selected_facts_with(
            &sources,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            headers,
        )
        .unwrap();
        assert_eq!(mixed.base_bytes, off.base_bytes);
        assert_eq!(mixed.overlay_bytes, 8 + 8 + 4); // LoRA + Q/codes + island widening delta.
        let full = selected_facts_with(
            &sources,
            MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
            headers,
        )
        .unwrap();
        assert_eq!(full.transformer_bytes, 16);
        assert_eq!(full.base_bytes, 16 + 4 + 8);
        assert_eq!(full.overlay_bytes, 8); // Q/codes; no second LoRA or time replacement.
        for mode in [
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
            MossImageAcceleration::Dmd2Bf16,
        ] {
            let flow = selected_facts_with(&sources, mode, |a| {
                assert!(!matches!(
                    a.role,
                    MossImageAssetRole::DmdTime | MossImageAssetRole::DmdDataspace
                ));
                headers(a)
            })
            .unwrap();
            assert_eq!(
                flow.transformer_bytes,
                if mode.is_full_fp32() { 16 } else { 8 }
            );
            assert_eq!(flow.overlay_bytes, 8, "only the LoRA is retained");
        }
        assert!(
            published_source_staging_bytes(MossImageAcceleration::Turbo8Fp32).unwrap()
                > published_source_staging_bytes(MossImageAcceleration::Turbo8Bf16).unwrap()
        );
    }
    #[test]
    fn frozen_hf_text_norm_storage_is_priced_without_widening_other_tensors() {
        use moss_image::{MossImageAcceleration, MossImageAssetRole};
        use weightsmeta::{Dtype, SafetensorsTensorHeader};
        let header = |name: String, elements: usize| SafetensorsTensorHeader {
            name,
            dtype: Dtype::BF16,
            shape: vec![elements],
            data_bytes: elements as u64 * 2,
        };
        // Actual frozen MOSS text geometry:32 blocks,4096 hidden, full attention every4,
        // head width256. Gated RMSNorm and projections retain their BF16 storage.
        let mut headers = vec![header("language_model.norm.weight".into(), 4096)];
        for i in 0..32 {
            for name in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                headers.push(header(format!("language_model.layers.{i}.{name}"), 4096));
            }
            if i % 4 == 3 {
                for name in ["q_norm.weight", "k_norm.weight"] {
                    headers.push(header(
                        format!("language_model.layers.{i}.self_attn.{name}"),
                        256,
                    ));
                }
            }
        }
        let norm_source_bytes: u64 = headers.iter().map(|h| h.data_bytes).sum();
        assert_eq!(norm_source_bytes, 540_672);
        for name in [
            "language_model.layers.0.linear_attn.norm.weight",
            "language_model.layers.3.self_attn.q_proj.weight",
            "language_model.embed_tokens.weight",
        ] {
            headers.push(header(name.into(), 128));
        }
        headers.push(header("visual.norm.weight".into(), 128));
        let f = sum_selected_headers(
            MossImageAcceleration::Off,
            &[(MossImageAssetRole::TextEncoder, headers)],
        )
        .unwrap();
        assert_eq!(f.conditioning_bytes, norm_source_bytes * 2 + 3 * 128 * 2);
        assert_eq!(f.base_bytes, f.conditioning_bytes);
        assert_eq!(f.overlay_bytes, 0);
    }

    #[test]
    fn imported_staging_above_the_published_bound_is_charged_in_shared_workspace() {
        let imported_bytes = 6 * 1024 * 1024 * 1024;
        assert!(imported_bytes > PUBLISHED_SOURCE_STAGING_BYTES);
        for branches in [1, 2] {
            let published = request_workspace_bytes(256, 256, 2, 4096, branches).unwrap();
            let imported =
                request_workspace_bytes_with_staging(256, 256, 2, 4096, branches, imported_bytes)
                    .unwrap();
            assert_eq!(
                imported - published,
                imported_bytes - PUBLISHED_SOURCE_STAGING_BYTES
            );
        }
        assert!(request_workspace_bytes_with_staging(256, 256, 1, 8, 1, u64::MAX).is_err());
    }

    #[test]
    fn expanded_batch_context_branch_work_and_overflow_are_priced() {
        let a = request_workspace_bytes(256, 256, 1, 8, 1).unwrap();
        assert!(request_workspace_bytes(256, 256, 2, 8, 1).unwrap() > a);
        assert!(request_workspace_bytes(256, 256, 1, 4096, 1).unwrap() > a);
        assert!(request_workspace_bytes(256, 256, 1, 8, 3).unwrap() > a);
        assert!(
            request_workspace_bytes(u32::MAX - 15, u32::MAX - 15, usize::MAX, 4096, 3).is_err()
        );
    }
}

#[cfg(test)]
mod review_loaded_memory_tests {
    use super::*;
    #[test]
    fn loaded_contract_and_peak_include_adapter_stack_once() {
        let source = MemoryAssetFacts {
            base_bytes: 2 * 3 * 4,
            overlay_bytes: 5 * 4,
            ..Default::default()
        };
        let spec = LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new()));
        let (custom, staging) = (7 * 4, 11 * 4);
        let (contract, peak) =
            loaded_admission(MossImageVariant::Base, &spec, source, custom, staging).unwrap();
        assert_eq!(
            contract.asset_facts.overlay_bytes,
            source.overlay_bytes + custom
        );
        assert_eq!(contract.asset_facts.base_bytes, source.base_bytes);
        assert_eq!(
            peak,
            source.base_bytes + source.overlay_bytes + custom + staging
        );
        let (plain, plain_peak) =
            loaded_admission(MossImageVariant::Base, &spec, source, 0, staging).unwrap();
        assert_eq!(plain.asset_facts, source);
        assert_eq!(peak - plain_peak, custom);
        assert!(loaded_admission(
            MossImageVariant::Base,
            &spec,
            MemoryAssetFacts {
                overlay_bytes: u64::MAX,
                ..source
            },
            1,
            0
        )
        .is_err());
        assert!(loaded_admission(
            MossImageVariant::Base,
            &spec,
            MemoryAssetFacts {
                base_bytes: u64::MAX,
                ..source
            },
            0,
            0
        )
        .is_err());
    }

    #[test]
    fn resident_deferred_load_and_memory_options_align_with_surface() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-moss".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(LoadShape::DeferredMaterialization);
        crate::model::MossImage::validate_load_spec(&spec)
            .expect("validate_load_spec must accept (Resident, DeferredMaterialization)");
        let load_err = crate::model::MossImage::load(MossImageVariant::Sft, &spec)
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
