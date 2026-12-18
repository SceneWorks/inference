//! The provider memory contract: strategies, resident components, architecture facts and the
//! selected DiT / VAE configs it is built from.

use super::*;

/// The load shape this contract is resolved at — the spec's, because both are now implemented.
///
/// The distinction from [`LOAD_SHAPE`] is the whole of sc-18662: a provider may only mirror a
/// requested shape once it actually has a loader for it, and answering
/// [`LoadShape::DeferredMaterialization`] without one is how a rung comes to be declared over
/// nothing. Both loaders exist and `tests/block_window_real.rs` measures each.
pub(super) fn resolved_load_shape(spec: &LoadSpec) -> LoadShape {
    spec.load_shape
}

/// The five capability entries, with the parameter domain each implemented lever owns.
///
/// Every lever the contract marks `Implemented` must publish a [`MemoryParameterRanges`] for the
/// parameters that lever consumes, and must publish **none** for the ones it does not — both
/// directions are enforced by `validate_owned_parameter_domain`. Rungs 0 and 1 own no numeric
/// parameters, so their ranges are legitimately empty; rungs 2, 3 and 4 own tile/chunk/window
/// domains and cannot be flipped to `Implemented` without filling them in.
/// Rung 3's inapplicability reason, built from [`RUNG3_MEASURED_PEAK_DELTAS`] rather than typed out.
///
/// A reason string is the *only* justification a `StructurallyNotApplicable` declaration carries, and
/// `conformance_errors` refuses an empty one — but nothing stops a non-empty one from going stale
/// against the measurement it claims to report. Deriving it from the same constant the tests assert
/// against means a re-measurement that moves a number moves the declaration with it.
pub(super) const RUNG3_INAPPLICABILITY_REASON: &str = "MLX's fused SDPA streams the scores at this family's shape, so there is no materialized [B,H,S,S] tensor for rung 3 to bound: measured peak tracks the 4·B·H·S·D q/k/v/out prediction exactly (5.966 GB against 5.965 GB predicted at S=104030, where materializing the scores would add ~1212 GB). The remaining MLX mechanism — eval_per_chunk cutting the lazy graph, worth -1.7% on Z-Image's denoise phase — was measured in-forward on the real 50-block q4 DiT on both chunk axes and COSTS denoise peak at every arm (q4 124f/seq 7586: +0.53% heads, +0.55% query rows, +0.57% one-head; q4 345f/seq 20022: +1.27% heads, +1.32% query rows, +1.36% one-head; q8 124f/seq 7586: +0.31% heads, +0.32% query rows, +0.33% one-head; q8 345f/seq 20022: +0.79% heads, +0.82% query rows, +0.85% one-head). MLX-scoped: candle-gen-minimax-h3 materializes its scores and must measure its own verdict.";

#[cfg(test)]
pub(super) fn rung3_inapplicability_reason() -> String {
    let cells = RUNG3_MEASURED_PEAK_DELTAS
        .iter()
        .map(|(tier, frames, seq, heads, rows, one_head)| {
            format!(
                "{tier} {frames}f/seq {seq}: {:+.2}% heads, {:+.2}% query rows, {:+.2}% one-head",
                heads * 100.0,
                rows * 100.0,
                one_head * 100.0
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "MLX's fused SDPA streams the scores at this family's shape, so there is no materialized \
         [B,H,S,S] tensor for rung 3 to bound: measured peak tracks the 4·B·H·S·D q/k/v/out \
         prediction exactly (5.966 GB against 5.965 GB predicted at S=104030, where materializing \
         the scores would add ~1212 GB). The remaining MLX mechanism — eval_per_chunk cutting the \
         lazy graph, worth -1.7% on Z-Image's denoise phase — was measured in-forward on the real \
         50-block q4 DiT on both chunk axes and COSTS denoise peak at every arm ({cells}). \
         MLX-scoped: candle-gen-minimax-h3 materializes its scores and must measure its own verdict."
    )
}

const H3_ADALN_EVIDENCE: &str = "tests/adaln_evict_real_weights.rs and tests/adaln_evict_memory.rs drive AdaLnCache::precompute_and_evict and pin the phase pair through common::assert_adaln_phase_envelope (sc-19449); the bf16 26020915200 B is asserted against the sum over the 50 real adaln_proj tensors in crate::dit::adaln, and resident_bytes above is that stack on the resolved tier";

const H3_STATIC_ADALN_COMPONENT: RouteStaticResidentComponent = RouteStaticResidentComponent {
    id: ADALN_COMPONENT_ID,
    kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
    resident_bytes: ADALN_EVICTED_BYTES,
    bounded_by: None,
    residency: RouteStaticComponentResidency::PrecomputedThenEvicted {
        precomputed_in: MemoryPhase::Denoise,
        retained_bytes: ADALN_MODULATION_TABLE_MAX_BYTES,
        evidence: H3_ADALN_EVIDENCE,
    },
};

const H3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];

const H3_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const H3_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Both];
const H3_DECODE_TILE_EDGES: &[u32] = &[DECODE_TILE_EDGE];
const H3_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];

fn static_preset_architecture_facts() -> RouteStaticArchitectureFacts {
    let dit = crate::dit::config::MiniMaxH3DitConfig::default();
    let vae = crate::config::MiniMaxH3VaeConfig::default();
    let [_, patch_h, patch_w] = dit.patch_size;
    RouteStaticArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(dit.num_attention_heads),
        head_dim: mlx_gen::architecture_facts::axis(dit.attention_head_dim),
        transformer_blocks: mlx_gen::architecture_facts::axis(dit.num_layers),
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels: mlx_gen::architecture_facts::axis(vae.latent_channels),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(vae.patch_size),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(vae.patch_size_t),
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
    }
}

pub(crate) fn video_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: H3_DECODE_TILE_EDGES,
            overlaps: H3_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::StructurallyNotApplicable(
            RUNG3_INAPPLICABILITY_REASON,
        ),
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: H3_WINDOW_SIZES,
            components: H3_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AlwaysComponentPhaseEnvelope,
            base_variables: H3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[H3_STATIC_ADALN_COMPONENT],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_preset_architecture_facts()),
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// The AdaLN projection stack as a typed, evictable intra-transformer component (sc-18665).
///
/// Every field but `resident_bytes` is an architecture or checkpoint fact, so the shape of this
/// component is identical in the production and weights-free contracts — which is what lets catalog
/// conformance see the exclusion without a snapshot.
///
/// * `resident_bytes` is [`ComponentBytes::adaln`], i.e. the stack **on the tier that was actually
///   resolved** — see [`resolved_adaln_bytes`]. It is passed in rather than read from
///   [`ADALN_EVICTED_BYTES`] here because that constant is the **bf16** figure, and declaring it
///   against an 18.78 GB q4 DiT declares a sub-stack larger than the stack containing it, which
///   `conformance_errors` refuses and `Registry::memory_strategy_contract` turns into a hard error
///   — a q4 render that cannot resolve a contract at all. The weights-free contract resolves
///   nothing and so passes the architecture fact through [`ComponentBytes::weights_free`].
///
/// * `kind` is [`MemoryComponentKind::TransformerSubStack`], not `Transformer`: these bytes are
///   already inside `asset_facts.transformer_bytes`, and naming a whole transformer would charge
///   them twice.
/// * `bounded_by` is `None` because **no rung bounds this**. `crate::model::generate_impl` passes
///   [`crate::dit::adaln::AdaLnResidency::PrecomputeAndEvict`] as a *literal*, so nothing a request
///   can select reaches the other arm, and `AdaLnCache::precompute_and_evict` refuses `Resident`
///   outright. The type is not vacuous — `crate::dit::model` implements a live `Resident` arm for a
///   solver whose evaluation timesteps are not enumerable up front, and `tests/adaln_cache.rs`
///   drives it — but no shipped render selects it, which is what makes the exclusion declarable as
///   an unconditional property of this provider rather than as a lever.
pub(super) fn adaln_component(resident_bytes: u64, pruned: bool) -> MemoryResidentComponent {
    if pruned {
        return MemoryResidentComponent {
            id: ADALN_COMPONENT_ID.to_owned(),
            kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
            resident_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        };
    }
    MemoryResidentComponent {
        id: ADALN_COMPONENT_ID.to_owned(),
        kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
        resident_bytes,
        bounded_by: None,
        residency: MemoryComponentResidency::PrecomputedThenEvicted {
            // The projections are mapped with the rest of the DiT at the head of the denoise phase,
            // consumed once to project the whole schedule's modulation, and released before the
            // first denoise step. There is no earlier phase they survive into and no later one.
            precomputed_in: MemoryPhase::Denoise,
            retained_bytes: ADALN_MODULATION_TABLE_MAX_BYTES,
            evidence: H3_ADALN_EVIDENCE.to_owned(),
        },
    }
}

/// Rung 4's prerequisite, resolved from the spec: the deferred load shape.
///
/// Until SW-7096 a configured adapter was a second gate (sc-18650): a window rebuilt each block
/// from the staged tier and dropped the forward-time residuals, so the declaration published the
/// rung `Missing` for an adapter-carrying load. The block stream now re-applies every configured
/// residual to each block it rebuilds ([`crate::residency::DitBlockStream::materialize`]), so
/// the adapter list no longer bears on the rung. The adapter's resident bytes are still charged as
/// the overlay (see `components`), on both residency modes.
pub fn streamable(spec: &LoadSpec) -> bool {
    resolved_load_shape(spec) == LoadShape::DeferredMaterialization
}

/// Architecture axes for the MiniMax-H3 route (epic SC-22657, E2).
///
/// [`MiniMaxH3DitConfig::default`](crate::dit::config::MiniMaxH3DitConfig) mirrors the reference
/// `transformer/config.json`, and `MiniMaxH3DitConfig::from_diffusers_json` parses that same file —
/// every key required, no defaults — at load, so the two cannot disagree silently.
///
/// `head_dim` is the config's declared `attention_head_dim`, not `hidden_size / num_heads`: this DiT
/// is deliberately non-uniform (`inner_dim` 7168 is wider than `hidden_size` 5376), so the quotient
/// would be neither integral nor the head width the attention actually uses.
///
/// The VAE is a **video** autoencoder: `patch_size` pixels and `patch_size_t` frames per latent
/// unit as `MiniMaxH3VaeConfig` states them (the products of the per-level downsample factors), so
/// `vae_temporal_scale` is a real value here.
///
/// When `spec` names a materialized snapshot directory, [`dit_config`] and [`vae_config`] re-run the
/// loaders' own `from_diffusers_json` parses over that snapshot's `transformer/config.json` and
/// `vae/config.json`, so every published axis is the snapshot's rather than the preset's
/// (SC-22667: the VAE axes were preset constants although `vae.rs` parses the snapshot config).
///
/// SC-22667 review: an install that HAS a DiT to load — a materialized snapshot, or a staged
/// [`DIT_COMPONENT`] directory — but whose `transformer/config.json` is missing, partial or
/// unparseable no longer degrades into the preset. `MiniMaxH3Dit::load_dir` errors on exactly that
/// file, so a preset published here would describe a model this load will never build. A provider
/// falls back to a preset only where the LOADER falls back to it; otherwise the trunk axes are
/// declared absent. The VAE axes are their own config read (see [`vae_config`]) and normally survive
/// that branch, so the contract still declares a real architecture axis and the MLX weights-free
/// gate stays satisfied.
pub(super) fn architecture_facts(spec: &LoadSpec) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    // SC-22667 review: a `vae/config.json` that is present but does not parse declines the VAE axes
    // rather than substituting the crate mirror — `vae.rs` reads that same file through the same
    // `from_diffusers_json` and propagates the failure, so no load of this snapshot has the mirror's
    // geometry. An ABSENT file keeps the mirror: that is the shape the weights-free surface and an
    // unmaterialized VAE both have, and it is the only branch where there is nothing to contradict.
    let vae = vae_config(spec);
    let latent_channels = vae
        .as_ref()
        .and_then(|vae| mlx_gen::architecture_facts::axis(vae.latent_channels));
    let vae_spatial_scale = vae
        .as_ref()
        .and_then(|vae| mlx_gen::architecture_facts::axis(vae.patch_size));
    let vae_temporal_scale = vae
        .as_ref()
        .and_then(|vae| mlx_gen::architecture_facts::axis(vae.patch_size_t));
    let Some(dit) = dit_config(spec) else {
        return mlx_gen::gen_core::MemoryArchitectureFacts {
            attention_heads: None,
            head_dim: None,
            transformer_blocks: None,
            patch_size: None,
            latent_channels,
            vae_spatial_scale,
            vae_temporal_scale,
            activation_dtype_width: Some(if spec.precision == mlx_gen::Precision::Fp32 {
                mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH
            } else {
                mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH
            }),
            attention_score_budget_elements: None,
        };
    };
    // `patch_size` is `(t, h, w)`; only the square spatial patch has a single honest scalar, and
    // the temporal factor is already carried by `vae_temporal_scale`.
    let [_, patch_h, patch_w] = dit.patch_size;
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(dit.num_attention_heads),
        head_dim: mlx_gen::architecture_facts::axis(dit.attention_head_dim),
        transformer_blocks: mlx_gen::architecture_facts::axis(dit.num_layers),
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels,
        vae_spatial_scale,
        vae_temporal_scale,
        // SC-22667: this hardcoded `HALF_ACTIVATION_WIDTH` while its own comment named the
        // exception. gen-core documents the axis as the DENOISE-phase width — explicitly not a
        // per-component byte fact — and `model.rs` selects `Dtype::Float32` for the DiT under
        // `Precision::Fp32` and `Dtype::Bfloat16` otherwise, so an Fp32 load published half the
        // width its own denoise loop computes at. The f32 audio VAE is deliberately NOT folded in
        // here: it belongs to the decode phase, which this axis does not describe.
        activation_dtype_width: Some(if spec.precision == mlx_gen::Precision::Fp32 {
            mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH
        } else {
            mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH
        }),
        attention_score_budget_elements: None,
    }
}

/// The DiT geometry a contract should describe: the config the loader would parse, or `None` when
/// there IS a DiT to load and that config cannot be read.
///
/// `from_diffusers_json` requires every key, so a partial or variant file declines rather than
/// half-defaulting into this model's numbers.
///
/// SC-22667: the DiT is honored at its **resolved** location, not under the snapshot root. It is
/// the one tiered component, so a split `q4` install stages [`DIT_COMPONENT`] outside the snapshot
/// and has no `root/transformer` at all — `model.rs` says exactly that where it probes the same
/// file, and `ComponentBytes::resolve` already applies the staged override for both the DiT and the
/// text encoder. Reading only under the root made the probe miss on every split install, so the
/// preset was published although the loaded config was one `spec.components` lookup away.
///
/// SC-22667 review: the preset is returned only where the LOADER would use it — a spec that names
/// neither a materialized root nor a staged DiT directory, i.e. the weights-free registry surface
/// with no load to describe. Once either is present, `MiniMaxH3Dit::load_dir` reads
/// `<resolved>/config.json` and propagates any read or parse failure, so this returns `None` and the
/// caller declares the trunk axes absent instead of substituting numbers the load cannot produce.
pub(super) fn dit_config(spec: &LoadSpec) -> Option<crate::dit::config::MiniMaxH3DitConfig> {
    let staged = matches!(
        spec.components.get(DIT_COMPONENT),
        Some(WeightsSource::Dir(_))
    );
    if !staged && mlx_gen::architecture_facts::materialized_root(spec).is_none() {
        return Some(crate::dit::config::MiniMaxH3DitConfig::default());
    }
    resolved_dit_config(spec)
}

/// The DiT config as the loader would resolve it, or `None` when that directory carries no
/// parseable one.
///
/// The directory precedence is `resolve_dit_dir`'s exactly: a staged [`DIT_COMPONENT`] directory
/// WINS OUTRIGHT and is never followed by a root fallback, because the loader does not fall back
/// either — a staged tier whose `config.json` is unreadable fails the load rather than silently
/// building the snapshot's base geometry.
pub(super) fn resolved_dit_config(
    spec: &LoadSpec,
) -> Option<crate::dit::config::MiniMaxH3DitConfig> {
    let dir = match spec.components.get(DIT_COMPONENT) {
        Some(WeightsSource::Dir(staged)) => staged.clone(),
        _ => mlx_gen::architecture_facts::materialized_root(spec)?
            .join(crate::model::BASE_DIT_PARTITION),
    };
    let text = mlx_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(dir.join("config.json")),
"crates/media/mlx-gen/mlx-gen-minimax-h3/src/memory_strategy/contract.rs::resolved_dit_config::std::fs::read_to_string@19222",
ArtifactInput,
dir.join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
).ok()?;
    crate::dit::config::MiniMaxH3DitConfig::from_diffusers_json(&text).ok()
}

/// The video-VAE geometry a contract should describe: the materialized snapshot's own
/// `vae/config.json` — the file `vae.rs` parses through this same
/// `MiniMaxH3VaeConfig::from_diffusers_json` at load — when one exists and parses, this crate's
/// mirror of the shipped VAE when there is no such file to read, and `None` when the file is there
/// and does not parse.
///
/// That last arm is the SC-22667 review fix, and it mirrors [`dit_config`]: `from_diffusers_json`
/// requires every key, so a partial or variant file declines whole rather than half-defaulting —
/// but declining used to mean `unwrap_or_default()`, i.e. publishing the crate mirror's geometry
/// for a snapshot whose own file says something else. `MiniMaxH3Vae::load` reads that exact path
/// and propagates both the read and the parse failure, so a load of such a tree does not exist to
/// describe, and E2 declares the axes absent instead.
///
/// An ABSENT file keeps the mirror deliberately: the weights-free registry surface has no snapshot
/// at all, and a caller building a contract before the VAE component is materialized is in the same
/// position — nothing there contradicts the shipped geometry.
pub(super) fn vae_config(spec: &LoadSpec) -> Option<crate::config::MiniMaxH3VaeConfig> {
    let Some(root) = mlx_gen::architecture_facts::materialized_root(spec) else {
        return Some(crate::config::MiniMaxH3VaeConfig::default());
    };
    let Ok(text) = mlx_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(root.join("vae").join("config.json")),
"crates/media/mlx-gen/mlx-gen-minimax-h3/src/memory_strategy/contract.rs::vae_config::std::fs::read_to_string@21099",
ArtifactInput,
root.join("vae").join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
) else {
        return Some(crate::config::MiniMaxH3VaeConfig::default());
    };
    crate::config::MiniMaxH3VaeConfig::from_diffusers_json(&text).ok()
}

pub(crate) fn runtime_facts(
    _route_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<RouteMemoryRuntimeFacts> {
    runtime_facts_in_scope(spec, true)
}

fn base_runtime_facts(
    _route_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<RouteMemoryRuntimeFacts> {
    runtime_facts_in_scope(spec, false)
}

fn runtime_facts_in_scope(
    spec: &LoadSpec,
    reference_enabled: bool,
) -> mlx_gen::gen_core::Result<RouteMemoryRuntimeFacts> {
    let components = ComponentBytes::resolve(spec, reference_enabled)?;
    let load_shape = resolved_load_shape(spec);
    let calibration = production_calibration_fingerprint(spec)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, load_shape));
    let phase_facts = components.native_quant.as_ref().map(|native| {
        let mut facts = mlx_gen::gen_core::MemoryPhaseFacts::staged(
            mlx_gen::gen_core::StagedWeightSchedule::ThreeStage,
        );
        facts.native_quant = Some(native.clone());
        facts
    });
    let mut resident_components = Vec::new();
    if components.adaln > 0 {
        let mut component = adaln_component(components.adaln, components.pruning.is_some());
        if components.pruning.is_none() {
            if let Some(native) = &components.native_quant {
                if let MemoryComponentResidency::PrecomputedThenEvicted { retained_bytes, .. } =
                    &mut component.residency
                {
                    let rows = SourcePruneSizing::conditioned_timestep_bound(
                        crate::model::MAX_STEPS as usize,
                    )
                    .expect("nonempty native schedule");
                    *retained_bytes = native
                        .tasks
                        .iter()
                        .map(|t| t.table_bytes_per_timestep.saturating_mul(rows as u64))
                        .max()
                        .unwrap_or(0);
                }
            }
        }
        // A supplied small projection stack can retain more cache than it frees.
        // Native phases still charge that cache; no generic net eviction is claimed.
        let no_saving = components.native_quant.is_some()
            && matches!(component.residency,
            MemoryComponentResidency::PrecomputedThenEvicted { retained_bytes, .. }
            if retained_bytes >= component.resident_bytes);
        if !no_saving {
            resident_components.push(component);
        }
    }
    if components.overlay > 0 {
        resident_components.push(MemoryResidentComponent {
            id: "adapter_stack".to_owned(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: components.overlay,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: components.base(),
            conditioning_bytes: components.text_encoder,
            transformer_bytes: components.dit,
            decoder_bytes: components.decoder(),
            overlay_bytes: components.overlay,
        },
        resident_components,
        replace_resident_components: true,
        include_overlay_variable: Some(components.overlay > 0),
        calibration_override: Some(calibration),
        streamable_override: Some(streamable(spec)),
        phase_facts_override: Some(phase_facts),
        architecture_facts_override: Some(architecture_facts(spec)),
        resolved_quant_override: None,
    })
}

/// The production contract: asset facts read off the resolved snapshot.
pub fn contract_for(spec: &LoadSpec) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    crate::model::route().memory_contract_for_route(spec)
}

pub(crate) fn base_contract_for(
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    let mut route = crate::model::route();
    route.bindings = route.bindings.with_memory_runtime_facts(base_runtime_facts);
    route.memory_contract_for_route(spec)
}

/// The weights-free fixture contract: the identical route declaration with zero asset facts.
///
/// Catalog conformance uses this when the snapshot is unavailable. It must **not** require the
/// snapshot to exist — no byte count is read off disk here — and it must not diverge from
/// [`contract_for`] in anything but the byte counts. It does consult the spec's weights directory
/// for the DiT config when one is materialized (see the crate-private `dit_config`); that is not a
/// byte count, and on the registry's never-created sentinel path it reads nothing and publishes
/// the preset.
pub fn weights_free_contract(spec: &LoadSpec) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    crate::model::route().weights_free_memory_contract(spec)
}
