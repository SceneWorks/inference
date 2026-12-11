//! Request-scoped memory contract for the bespoke InstantID MLX/Metal route.
//!
//! This is an InstantID-owned contract. It does not reuse generic SDXL or PuLID evidence.

#[cfg(test)]
use mlx_gen::gen_core::MemoryStrategySupport;
use mlx_gen::gen_core::{
    self, LoadShape, MemoryAssetFacts, MemoryComponentKind, MemoryComponentResidency,
    MemoryFormulaVariable, MemoryMode, MemoryNumericTier, MemoryProviderContract,
    MemoryResidentComponent, MemoryRunContext, MemorySafetyDecision, OffloadPolicy, Precision,
    ResidentRequestMemory, RouteMemoryRuntimeFacts, RoutePidDecodeSpec, RouteWindowOverlayPolicy,
    RouteWindowSequentialOffload, TransformerComponent, WeightsSource,
};

pub const PROVIDER_ID: &str = "instantid";
/// Revision of the shared InstantID request/evidence schema. Backend is an independent identity
/// axis, so encoding MLX here would split otherwise identical cross-backend evidence semantics.
pub const REQUEST_EVIDENCE_REVISION: &str = "instantid-request-contract-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstantIdRoute {
    Identity,
    Angle,
    Pose,
}

impl InstantIdRoute {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Angle => "angle",
            Self::Pose => "pose-openpose",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstantIdMemoryIdentity {
    pub route: InstantIdRoute,
    pub adapter_count: usize,
    pub use_pid: bool,
    pub face_restore: bool,
    pub artifact_fingerprint: String,
}

impl InstantIdMemoryIdentity {
    pub fn overlay_key(&self) -> String {
        format!(
            "instantid-v1/{}/a{}/p{}/r{}/{}",
            self.route.as_key(),
            self.adapter_count,
            u8::from(self.use_pid),
            u8::from(self.face_restore),
            self.artifact_fingerprint
        )
    }
}

const INSTANTID_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
];

pub const DECODE_TILE_EDGE: u32 = mlx_gen_sdxl::memory_strategy::DECODE_TILE_EDGE;
pub const DECODE_OVERLAP: u32 = mlx_gen_sdxl::memory_strategy::DECODE_OVERLAP;
pub const DECODE_TILE_EDGES: &[u32] = mlx_gen_sdxl::memory_strategy::DECODE_TILE_EDGES;
const INSTANTID_PUBLISHED_DECODE_EDGES: &[u32] = &[2048, 896, 768, 640, 512, 448, 384, 320, 256];
const INSTANTID_PUBLISHED_DECODE_OVERLAPS: &[u32] = &[256, 64];
const INSTANTID_PID_TILE_EDGES: &[u32] = &[2048];
pub const TRANSFORMER_WINDOW_SIZES: &[u32] =
    mlx_gen_sdxl::memory_strategy::TRANSFORMER_WINDOW_SIZES;
pub const TRANSFORMER_WINDOW_SIZE: u32 = mlx_gen_sdxl::memory_strategy::TRANSFORMER_WINDOW_SIZE;
const INSTANTID_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] =
    &[TransformerComponent::Dit];

/// Declarative [`gen_core::RouteMemoryContractSpec`] for MLX InstantID.
pub(crate) fn memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    let arch = mlx_gen_sdxl::config::architecture_facts(
        &mlx_gen_sdxl::UNetConfig::sdxl_base(),
        &mlx_gen_sdxl::VaeConfig::sdxl_base(),
        mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
    );
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::StandardMlx,
        backend: gen_core::RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: INSTANTID_PUBLISHED_DECODE_EDGES,
            overlaps: INSTANTID_PUBLISHED_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: Some(RoutePidDecodeSpec {
            native_tile_edges: DECODE_TILE_EDGES,
            native_overlap: DECODE_OVERLAP,
            pid_tile_edges: INSTANTID_PID_TILE_EDGES,
            pid_overlap: mlx_gen_pid::budget::DEFAULT_TILE_OVERLAP as u32,
        }),
        attention: gen_core::RouteAttentionMemorySpec::Missing,
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: INSTANTID_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: INSTANTID_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Fixed(REQUEST_EVIDENCE_REVISION),
            production_default: gen_core::RouteCalibrationSource::Fixed(REQUEST_EVIDENCE_REVISION),
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::Static(
            gen_core::RouteStaticArchitectureFacts {
                attention_heads: arch.attention_heads,
                head_dim: arch.head_dim,
                transformer_blocks: arch.transformer_blocks,
                patch_size: arch.patch_size,
                latent_channels: arch.latent_channels,
                vae_spatial_scale: arch.vae_spatial_scale,
                vae_temporal_scale: arch.vae_temporal_scale,
                activation_dtype_width: arch.activation_dtype_width,
            },
        ),
        phase_facts: Some(gen_core::RoutePhaseFactsSpec {
            staged_weights: gen_core::StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: Some(&[
            gen_core::MemoryPhase::Conditioning,
            gen_core::MemoryPhase::Denoise,
            gen_core::MemoryPhase::Decode,
        ]),
    }
}

pub fn provider_contract(tier: MemoryNumericTier) -> MemoryProviderContract {
    // Tier is validated request-by-request; retaining it here would fabricate a calibration row.
    let _ = tier;
    let spec = gen_core::LoadSpec::new(WeightsSource::Dir(Default::default()));
    crate::registry::route_instantid()
        .memory_contract_for_route(&spec)
        .expect("instantid route contract derivation should succeed")
}

/// Provider-local identities of the two auxiliary networks every InstantID load materializes.
pub const IDENTITYNET_COMPONENT_ID: &str = "instantid.identitynet.control_branch";
pub const FACE_IP_COMPONENT_ID: &str = "instantid.face_ip_adapter.resampler_and_kv";

/// The contract for a load whose checkpoints are known — the one every real InstantID load uses.
pub fn provider_contract_for_paths(
    paths: &crate::InstantIdPaths,
    tier: MemoryNumericTier,
) -> MemoryProviderContract {
    provider_contract_for_paths_with_load_shape(
        paths,
        tier,
        OffloadPolicy::Resident,
        LoadShape::EagerMaterialization,
    )
}

pub fn provider_contract_for_paths_with_load_shape(
    paths: &crate::InstantIdPaths,
    tier: MemoryNumericTier,
    offload_policy: OffloadPolicy,
    load_shape: LoadShape,
) -> MemoryProviderContract {
    use mlx_gen::asset_facts::{projected_safetensors_bytes, ResidentProjection};

    let base = mlx_gen_sdxl::snapshot_component_footprint(&paths.sdxl_base);
    let projected = |path: &std::path::Path, projection: ResidentProjection| {
        projected_safetensors_bytes(path, move |_| projection).unwrap_or(0)
    };
    let (WeightsSource::Dir(identitynet) | WeightsSource::File(identitynet)) = &paths.identitynet;
    let mut components = Vec::new();
    let identitynet_group_size = mlx_gen::quant::DEFAULT_GROUP_SIZE as usize;
    let identitynet_bits = tier.quant.map(mlx_gen::Quant::bits);
    let identitynet_bytes =
        projected_safetensors_bytes(identitynet, move |tensor| match identitynet_bits {
            Some(bits)
                if tensor.name.ends_with(".weight")
                    && matches!(
                        tensor.shape.as_slice(),
                        [_, input] if *input >= identitynet_group_size
                            && *input % identitynet_group_size == 0
                    ) =>
            {
                ResidentProjection::GroupQuantized {
                    bits,
                    group_size: identitynet_group_size,
                }
            }
            _ => ResidentProjection::Bfloat16,
        })
        .unwrap_or(0);
    if identitynet_bytes > 0 {
        components.push(MemoryResidentComponent {
            id: IDENTITYNET_COMPONENT_ID.to_owned(),
            kind: MemoryComponentKind::ControlBranch,
            resident_bytes: identitynet_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let face_ip_bytes = projected(&paths.ip_adapter, ResidentProjection::Bfloat16);
    if face_ip_bytes > 0 {
        components.push(MemoryResidentComponent {
            id: FACE_IP_COMPONENT_ID.to_owned(),
            kind: MemoryComponentKind::IpAdapter,
            resident_bytes: face_ip_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let overlay_bytes = identitynet_bytes.saturating_add(face_ip_bytes);
    let asset_facts = MemoryAssetFacts {
        base_bytes: base
            .text_encoder
            .saturating_add(base.dit)
            .saturating_add(base.vae),
        conditioning_bytes: base.text_encoder,
        transformer_bytes: base.dit,
        decoder_bytes: base.vae,
        overlay_bytes,
    };
    let mut spec = gen_core::LoadSpec::new(WeightsSource::Dir(paths.sdxl_base.clone()));
    spec.precision = tier.precision;
    spec.quantize = tier.quant;
    spec.offload_policy = offload_policy;
    spec.load_shape = load_shape;
    spec.adapters = paths.adapters.clone();
    crate::registry::route_instantid()
        .derive_memory_contract_with_overrides(
            &spec,
            gen_core::RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                asset_facts,
                resident_components: components,
                replace_resident_components: true,
                include_overlay_variable: Some(true),
                ..Default::default()
            },
        )
        .expect("instantid route contract derivation should succeed")
}

pub const fn dense_numeric_tier() -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    }
}

pub fn safety_check(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    identity: &InstantIdMemoryIdentity,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let route = || {
        if context.mode != MemoryMode::Other("character_image".into())
            || !context.has_reference
            || context.geometry.reference_count != 1
            || context.geometry.batch != 1
            || context.geometry.frames != 1
            || context.use_pid != identity.use_pid
            || context.has_phases != identity.face_restore
            || context.overlay.as_deref() != Some(identity.overlay_key().as_str())
            || context.evidence_revision != REQUEST_EVIDENCE_REVISION
        {
            return Err(gen_core::Error::Msg(format!(
                "{PROVIDER_ID}: context does not match the exact character_image composition"
            )));
        }
        Ok(())
    };
    gen_core::standard_memory_strategy_safety_check(contract, context, Some(tier), Some(&route))
}

pub fn validate_context(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    identity: &InstantIdMemoryIdentity,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    mlx_gen::request_scope::admit(safety_check(contract, tier, identity, context))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::{MemoryBehaviorRoute, MemoryStrategy};

    /// Feature-end review (SC-22667, E1): the LOADED contract must publish honest per-component
    /// asset bytes. `provider_contract` takes only a numeric tier and so published
    /// `MemoryAssetFacts::default()` — five zeros for a route that materializes a whole SDXL base
    /// plus an IdentityNet ControlNet and the face IP-Adapter bundle. All-zero facts pass the
    /// shared conformance walk vacuously, which is why nothing ever failed.
    ///
    /// Mutation that fails this: pointing `load_with_memory_context` back at
    /// `provider_contract(tier)` — or dropping the `overlay_bytes` assignment — leaves the loaded
    /// contract declaring zero for every field while the loader holds all of it.
    #[test]
    fn the_loaded_contract_prices_the_sdxl_base_and_both_identity_networks() {
        /// One-tensor safetensors file; `dtype` must agree with `width`, because the shared header
        /// reader refuses a payload length that is not `elements * dtype.size()`.
        fn write_tensor(path: &std::path::Path, dtype: &str, elements: usize, width: usize) {
            let data_bytes = elements * width;
            let mut header = format!(
                "{{\"weight\":{{\"dtype\":\"{dtype}\",\"shape\":[{elements}],\"data_offsets\":[0,{data_bytes}]}}}}"
            )
            .into_bytes();
            while !header.len().is_multiple_of(8) {
                header.push(b' ');
            }
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.resize(bytes.len() + data_bytes, 0);
            std::fs::write(path, bytes).unwrap();
        }

        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("sdxl");
        for component in ["unet", "vae", "text_encoder", "text_encoder_2"] {
            std::fs::create_dir_all(base.join(component)).unwrap();
        }
        write_tensor(
            &base.join("unet/diffusion_pytorch_model.fp16.safetensors"),
            "F16",
            100,
            2,
        );
        // The VAE ships fp16 and is upcast to f32 on every load. Every component below is given a
        // DISTINCT byte total on purpose: the shared facts check refuses two base fields that carry
        // the same number, because a component that cannot be priced separately must not borrow
        // another's bytes.
        write_tensor(
            &base.join("vae/diffusion_pytorch_model.fp16.safetensors"),
            "F16",
            30,
            2,
        );
        write_tensor(
            &base.join("text_encoder/model.fp16.safetensors"),
            "F16",
            20,
            2,
        );
        write_tensor(
            &base.join("text_encoder_2/model.fp16.safetensors"),
            "F16",
            35,
            2,
        );
        let identitynet = tmp.path().join("identitynet.safetensors");
        write_tensor(&identitynet, "F16", 40, 2);
        let ip_adapter = tmp.path().join("ip-adapter.safetensors");
        write_tensor(&ip_adapter, "F16", 70, 2);

        let paths = crate::InstantIdPaths {
            sdxl_base: base,
            identitynet: WeightsSource::File(identitynet),
            ip_adapter,
            adapters: Vec::new(),
        };
        let contract = provider_contract_for_paths(&paths, dense_numeric_tier());

        assert_eq!(contract.asset_facts.conditioning_bytes, 20 * 2 + 35 * 2);
        assert_eq!(contract.asset_facts.transformer_bytes, 100 * 2);
        assert_eq!(
            contract.asset_facts.decoder_bytes,
            30 * 4,
            "the SDXL VAE is materialized f32 whatever it is stored as"
        );
        assert_eq!(
            contract.asset_facts.base_bytes,
            110 + 200 + 120,
            "base must be exactly its own three-way decomposition"
        );
        assert_eq!(
            contract.asset_facts.overlay_bytes,
            40 * 2 + 70 * 2,
            "the IdentityNet and the face IP bundle are auxiliary networks beside the base"
        );
        assert_eq!(
            contract.auxiliary_resident_bytes(),
            contract.asset_facts.overlay_bytes
        );
        let ids: Vec<&str> = contract
            .resident_components()
            .iter()
            .map(|component| component.id.as_str())
            .collect();
        assert_eq!(ids, vec![IDENTITYNET_COMPONENT_ID, FACE_IP_COMPONENT_ID]);
        assert_eq!(
            contract.resident_components()[0].kind,
            MemoryComponentKind::ControlBranch
        );
        assert_eq!(
            contract.resident_components()[1].kind,
            MemoryComponentKind::IpAdapter
        );
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        // The tier-only entry point remains the declaration-equivalent surface it always was.
        assert_eq!(
            provider_contract(dense_numeric_tier()).asset_facts,
            gen_core::MemoryAssetFacts::default()
        );
    }

    /// AC (SC-22662): InstantID publishes the axes of the SDXL base it layers onto — it owns no
    /// denoiser of its own — and its contract passes the shared facts conformance check.
    #[test]
    fn architecture_facts_are_the_shared_sdxl_base_axes() {
        let contract = provider_contract(dense_numeric_tier());
        assert_eq!(
            contract.architecture_facts,
            mlx_gen::gen_core::MemoryArchitectureFacts {
                // A conv U-Net has no single head count (5/10/20 across three resolutions) and no
                // uniform transformer trunk depth; the head WIDTH is uniform and is published.
                attention_heads: None,
                head_dim: Some(64),
                transformer_blocks: None,
                patch_size: None,
                latent_channels: Some(4),
                vae_spatial_scale: Some(8),
                vae_temporal_scale: None,
                activation_dtype_width: Some(2),
                attention_score_budget_elements: None,
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);
    }

    #[test]
    fn only_resident_and_staged_are_selectable() {
        let contract = provider_contract(dense_numeric_tier());
        for capability in contract.strategies {
            assert_eq!(
                capability.support,
                if matches!(
                    capability.strategy,
                    MemoryStrategy::Resident
                        | MemoryStrategy::StagedResidency
                        | MemoryStrategy::BoundedDecode
                ) {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                }
            );
        }
        assert!(contract.lifecycle.decode_tiling);
        assert!(!contract.lifecycle.attention_chunking);
        assert!(!contract.lifecycle.transformer_window_materialization);
    }

    #[test]
    fn composition_identity_distinguishes_openpose_and_second_pass() {
        let base = InstantIdMemoryIdentity {
            route: InstantIdRoute::Identity,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "same".into(),
        };
        let mut pose = base.clone();
        pose.route = InstantIdRoute::Pose;
        let mut restore = base.clone();
        restore.face_restore = true;
        assert_ne!(base.overlay_key(), pose.overlay_key());
        assert_ne!(base.overlay_key(), restore.overlay_key());
    }

    #[test]
    fn exact_route_context_accepts_and_crossed_tier_fails_closed() {
        let tier = dense_numeric_tier();
        let contract = provider_contract(tier);
        let identity = InstantIdMemoryIdentity {
            route: InstantIdRoute::Angle,
            adapter_count: 1,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "artifacts-a".into(),
        };
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            tier,
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("character_image".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: Some(identity.overlay_key()),
            },
        )
        .unwrap();
        context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
        assert_eq!(
            safety_check(&contract, tier, &identity, &context),
            MemorySafetyDecision::Accept
        );
        let crossed = MemoryNumericTier {
            quant: Some(mlx_gen::Quant::Q4),
            ..tier
        };
        assert!(matches!(
            safety_check(&contract, crossed, &identity, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }
}
