use candle_gen::gen_core::ConditioningKind;

#[test]
fn checkpoint_codecs_register_once_and_every_row_has_an_engine_implementation() {
    use candle_gen::logical_weights::{BASELINE_CODECS, CODEC_IMPLEMENTATION_IDS};

    use candle_gen::gen_core::GGUF_CONTAINER_CODEC;

    let registry = super::provider_registry().unwrap();
    let registered: Vec<_> = registry.checkpoint_codecs().codecs().copied().collect();
    // The engine's safetensors table, then the one GGUF container row the catalog adds because
    // its implementation lives in `candle-gen-wan` rather than in the engine crate. Still
    // exactly one composition point: no family `register_providers` may add a row.
    let expected: Vec<_> = BASELINE_CODECS
        .iter()
        .copied()
        .chain(std::iter::once(GGUF_CONTAINER_CODEC))
        .collect();
    assert_eq!(
        registered, expected,
        "the composed Candle catalog must carry the engine codec table exactly once plus the \
             GGUF container row; no family crate may add or repeat a row"
    );
    let mut registered_ids: Vec<&str> = registered.iter().map(|codec| codec.codec_id).collect();
    registered_ids.sort_unstable();
    let mut implemented: Vec<&str> = CODEC_IMPLEMENTATION_IDS
        .iter()
        .copied()
        .chain(std::iter::once(
            candle_gen_wan::GGUF_CODEC_IMPLEMENTATION_ID,
        ))
        .collect();
    implemented.sort_unstable();
    assert_eq!(
        registered_ids, implemented,
        "every registered codec row needs a decode implementation and vice versa"
    );
    // The GGUF row is reachable by its own container encoding, and — critically — is NOT
    // reachable from any safetensors dtype: `WeightEncoding::from_dtype` can never produce
    // `GgufContainer`, so a safetensors U8/fp8 tensor cannot be routed into the GGUF decoder.
    assert!(registry
        .checkpoint_codecs()
        .for_encoding(candle_gen::gen_core::WeightEncoding::GgufContainer)
        .is_some_and(|codec| codec.codec_id == GGUF_CONTAINER_CODEC.codec_id));
    // The plan-side registry `candle-gen-wan` compiles against carries the same row.
    assert_eq!(
        candle_gen_wan::gguf_codec_registry()
            .for_encoding(candle_gen::gen_core::WeightEncoding::GgufContainer)
            .map(|codec| codec.codec_id),
        Some(GGUF_CONTAINER_CODEC.codec_id)
    );
    assert!(registry
        .checkpoint_codecs()
        .for_encoding(candle_gen::gen_core::WeightEncoding::DenseBf16)
        .is_some());
    assert!(registry
        .checkpoint_codecs()
        .for_encoding(candle_gen::gen_core::WeightEncoding::Fp8E4M3)
        .is_some());
}

/// Every `mapping_id` the composed Candle catalog registers resolves to a real
/// `LogicalKeyMapping` on this backend, **or** is explicitly declared not plan-driven here.
///
/// Both directions matter, and both were broken before sc-20651: five declared mapping ids had
/// no implementation anywhere (they read like backed routes and were not), and nothing proved
/// that a mapping the Candle lane really does plan through is declared as such. The mirror of
/// `mlx-gen-catalog`'s `canonical_mappings_are_backed_by_declared_implementations`.
#[test]
fn canonical_mappings_are_backed_by_declared_implementations() {
    use candle_gen::gen_core::{CheckpointBackend, LogicalKeyMapping};

    let registry = super::provider_registry().unwrap();
    // The complete set of `LogicalKeyMapping` implementations reachable from the Candle
    // platform. Adding one without declaring it (or declaring one without adding it) fails
    // below.
    //
    // The Krea mapping carries a file-detected namespace prefix and an optional architecture
    // config; neither affects `mapping_id`, so the id-surface check below uses the
    // no-config, bare-prefix form.
    let krea = candle_gen_krea::native_mapping::KreaNativeToDiffusersMapping::without_config("");
    // The FLUX.2 mapping carries the variant architecture config (it declares logical shapes
    // and the fused-transform geometry from it); the id surface is config-independent.
    let flux2_cfg = candle_gen_flux2::config::Flux2Variant::Klein9b.config();
    let flux2 = candle_gen_flux2::Flux2BflToDiffusersMapping::new(&flux2_cfg);
    let flux2_dev_cfg = candle_gen_flux2::config::Flux2Variant::Dev.config();
    let flux2_dev = candle_gen_flux2::Flux2BflToDiffusersMapping::for_dev(&flux2_dev_cfg);
    let implementations: &[&dyn LogicalKeyMapping] = &[
        &candle_gen_wan::WanNativeToDiffusersMapping,
        &krea,
        &flux2,
        &flux2_dev,
    ];

    let mut declared_here = 0usize;
    for adapter in registry.checkpoint_adapters() {
        for mapping in adapter.canonical_mappings {
            let implemented = implementations
                .iter()
                .any(|implementation| implementation.mapping_id() == mapping.mapping_id);
            let declared = mapping
                .plan_driven_backends
                .contains(&CheckpointBackend::Candle);
            assert_eq!(
                implemented,
                declared,
                "adapter {} dialect {:?}: mapping id {:?} is {} on Candle but {} — a declared \
                     mapping must resolve to a real implementation, and an implementation must be \
                     declared (loader-native dialects declare no backend at all)",
                adapter.adapter_id,
                mapping.dialect,
                mapping.mapping_id,
                if implemented {
                    "implemented"
                } else {
                    "unimplemented"
                },
                if declared {
                    "declared plan-driven"
                } else {
                    "declared loader-native"
                },
            );
            declared_here += usize::from(declared);
        }
    }
    assert_eq!(
        declared_here,
        implementations.len(),
        "every Candle mapping implementation must be claimed by exactly one registered dialect"
    );

    // And the Wan mapping really is the refusing remap the GGUF route plans through: a native
    // key resolves to its diffusers name, and a foreign one refuses rather than passing
    // through unchanged.
    let wan = candle_gen_wan::WanNativeToDiffusersMapping;
    assert_eq!(
        wan.logical_key("blocks.0.self_attn.q.weight").as_deref(),
        Some("blocks.0.attn1.to_q.weight")
    );
    assert_eq!(wan.logical_key("vace_blocks.0.before_proj.weight"), None);

    // ...and the Krea mapping really is the native-mmdit remap the Kitchen NVFP4 import plans
    // through: a native key resolves to its diffusers name, a foreign one refuses.
    assert_eq!(
        krea.logical_key("blocks.0.attn.wq.weight").as_deref(),
        Some("transformer_blocks.0.attn.to_q.weight")
    );
    assert_eq!(krea.logical_key("blocks.0.attn.bogus"), None);
}

#[test]
fn checkpoint_adapter_catalog_uses_shared_portable_authority_and_real_candle_bindings() {
    use candle_gen::gen_core::{
        CheckpointBackend, ImportedModelOperation, ImportedModelRegistration, ImportedModelSource,
        BASE_SNAPSHOT_COMPONENT, FLUX2_CHECKPOINT_ADAPTER, KREA_2_CHECKPOINT_ADAPTER,
        QWEN_IMAGE_CHECKPOINT_ADAPTER, SDXL_CHECKPOINT_ADAPTER, WAN_CHECKPOINT_ADAPTER,
        Z_IMAGE_CHECKPOINT_ADAPTER,
    };

    let registry = super::provider_registry().unwrap();
    let expected = [
        &FLUX2_CHECKPOINT_ADAPTER,
        &KREA_2_CHECKPOINT_ADAPTER,
        &candle_gen::gen_core::MOSS_IMAGE_CHECKPOINT_ADAPTER,
        &QWEN_IMAGE_CHECKPOINT_ADAPTER,
        &SDXL_CHECKPOINT_ADAPTER,
        // The Wan 2.2 ComfyUI expert pair (sc-20644). Registering it widened this frozen
        // corpus by one row; the corpus is a SHAPE assertion, so it is rewritten here in the
        // same change rather than exempted.
        &WAN_CHECKPOINT_ADAPTER,
        &Z_IMAGE_CHECKPOINT_ADAPTER,
    ];
    let adapters: Vec<_> = registry.checkpoint_adapters().collect();
    assert_eq!(adapters.len(), expected.len());
    for portable in expected {
        let bound = adapters
            .iter()
            .copied()
            .find(|adapter| adapter.adapter_id == portable.adapter_id)
            .unwrap_or_else(|| panic!("missing Candle adapter {}", portable.adapter_id));
        assert!(
            bound.has_same_portable_metadata(portable),
            "{} drifted from portable metadata",
            portable.adapter_id
        );
        assert!(bound
            .backend_bindings
            .iter()
            .all(|binding| binding.backend == CheckpointBackend::Candle));
    }

    let binding_operations = |adapter_id| {
        adapters
            .iter()
            .copied()
            .find(|adapter| adapter.adapter_id == adapter_id)
            .unwrap()
            .backend_bindings
            .iter()
            .map(|binding| binding.operation)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        binding_operations(KREA_2_CHECKPOINT_ADAPTER.adapter_id),
        [
            ImportedModelOperation::Pose,
            ImportedModelOperation::Generate,
            ImportedModelOperation::Edit,
            ImportedModelOperation::MultiPhase,
        ],
        "Candle binds the imported Krea pose route since `krea_2_turbo_control` registers on Candle"
    );
    assert_eq!(
        binding_operations(SDXL_CHECKPOINT_ADAPTER.adapter_id),
        [ImportedModelOperation::Generate],
        "Candle truthfully omits the fused SDXL edit route (sc-20651 review). The previous \
             expectation here asserted that Candle 'implements' it; it did not. The binding \
             existed, but it named the txt2img `sdxl` provider, whose descriptor declares no \
             `Reference` conditioning — so the capability floor refused every request the route \
             admitted. The Candle SDXL edit stack (`edit_provider::SdxlEdit`) is a name-driven \
             provider that needs a diffusers snapshot dir and a staged fp16-fix VAE; it has no \
             `LdmComponents`-fed constructor and so cannot serve a fused single-file import. \
             `SDXL_CHECKPOINT_ADAPTER.eligible_backends` is `[Mlx, Candle]`, so the per-operation \
             completeness check does not oblige Candle to bind Edit — exactly as Candle Krea \
             omits the MLX-only pose route above. MLX keeps its Edit binding and honors it."
    );
    for adapter in &adapters {
        if adapter.eligible_backends == [CheckpointBackend::Candle] {
            for operation in adapter.operations {
                assert!(
                    adapter
                        .backend_bindings
                        .iter()
                        .any(|binding| binding.operation == *operation),
                    "single-backend Candle adapter {} leaves {operation:?} implementation-free",
                    adapter.adapter_id
                );
            }
        }
    }
    let expected_legacy_projection = [
        ImportedModelRegistration {
            family: "flux2",
            source: ImportedModelSource::ComfyUiTree,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_flux2::config::FLUX2_DEV_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        // sc-21485: the klein universal BFL transformer single file routes to
        // `flux2_klein_9b` — a separate artifact shape from the dev ComfyUI tree above.
        ImportedModelRegistration {
            family: "flux2",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_flux2::config::FLUX2_KLEIN_9B_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "krea_2",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Pose,
            provider_id: "krea_2_turbo_control",
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "krea_2",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_krea::KREA_2_TURBO_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "krea_2",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Edit,
            provider_id: candle_gen_krea::KREA_2_TURBO_EDIT_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "krea_2",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::MultiPhase,
            provider_id: candle_gen_krea::KREA_2_RAW_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "moss-image",
            source: ImportedModelSource::TransformerFile,
            operation: ImportedModelOperation::Generate,
            provider_id: "moss_image_base",
            required_components: None,
            inherit_adapters: false,
        },
        ImportedModelRegistration {
            family: "qwen-image",
            source: ImportedModelSource::ComfyUiTree,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_qwen_image::config::MODEL_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
        ImportedModelRegistration {
            family: "sdxl",
            source: ImportedModelSource::FusedCheckpoint,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_sdxl::MODEL_ID,
            required_components: Some(&["tokenizer_clip_l", "tokenizer_clip_bigg"]),
            inherit_adapters: true,
        },
        // No `sdxl` + `FusedCheckpoint` + `Edit` row: Candle does not bind that operation
        // (sc-20651 review). See the `binding_operations` expectation above for why.
        ImportedModelRegistration {
            // Wan's imported route takes NO caller-staged components: the UMT5 encoder, VAE
            // and tokenizer come from a resident snapshot tier the caller resolves, not from
            // `LoadSpec::components`. And `inherit_adapters` is false because
            // `load_from_comfyui_experts` has no adapter seam (sc-20644).
            family: "wan-video",
            source: ImportedModelSource::ComfyUiTree,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_wan::config::MODEL_ID_T2V_14B,
            required_components: None,
            inherit_adapters: false,
        },
        ImportedModelRegistration {
            family: "z-image",
            source: ImportedModelSource::ComfyUiTree,
            operation: ImportedModelOperation::Generate,
            provider_id: candle_gen_z_image::MODEL_ID,
            required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
            inherit_adapters: true,
        },
    ];
    assert_eq!(
        registry.imported_models().copied().collect::<Vec<_>>(),
        expected_legacy_projection,
        "the legacy catalog surface must be the exact pre-registry compatibility projection"
    );
}

#[test]
fn modelled_video_provider_ids_have_typed_vae_assignments() {
    let registry = super::provider_registry().unwrap();
    let registered: Vec<&str> = registry
        .generators()
        .map(|registration| (registration.descriptor)().id)
        .collect();
    let expected = [
        (
            candle_gen_ltx::config::MODEL_ID,
            candle_gen_ltx::VAE_TILING,
            Some(2_725_804_800),
        ),
        (
            candle_gen_wan::config::MODEL_ID,
            candle_gen_wan::WAN_Z48_VAE_TILING,
            Some(382_730_240),
        ),
        (
            candle_gen_wan::config::MODEL_ID_T2V_14B,
            candle_gen_wan::WAN_Z16_VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_wan::config::MODEL_ID_I2V_14B,
            candle_gen_wan::WAN_Z16_VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_wan::config::MODEL_ID_VACE,
            candle_gen_wan::WAN_Z16_VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_wan::model_vace_fun::MODEL_ID_VACE_FUN,
            candle_gen_wan::model_vace_fun::ProviderVae::VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_bernini::MODEL_ID,
            candle_gen_bernini::VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_bernini::bernini::MODEL_ID,
            candle_gen_bernini::VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_scail2::MODEL_ID,
            candle_gen_scail2::VAE_TILING,
            Some(265_830_400),
        ),
        (
            candle_gen_svd::config::MODEL_ID,
            candle_gen_svd::VAE_TILING,
            None,
        ),
    ];

    for (provider_id, tiling, peak_bytes) in expected {
        assert!(
            registered.contains(&provider_id),
            "unregistered {provider_id}"
        );
        assert_eq!(
            super::vae_tiling(provider_id),
            Some(tiling),
            "{provider_id}"
        );
        assert_eq!(
            super::conservative_video_decode_memory_profile(provider_id, 64, 64, 9)
                .map(|profile| profile.working_set_bytes()),
            peak_bytes,
            "{provider_id}"
        );
    }
    assert_eq!(super::vae_tiling("ltx_2_3"), None);
    assert_eq!(super::vae_tiling(candle_gen_mochi::MODEL_ID), None);
    assert_eq!(super::vae_tiling("krea_realtime_14b"), None);
    assert_eq!(super::vae_tiling("not_a_provider"), None);
    for provider_id in [
        "ltx_2_3",
        candle_gen_svd::config::MODEL_ID,
        candle_gen_mochi::MODEL_ID,
        "krea_realtime_14b",
        "not_a_provider",
    ] {
        assert_eq!(
            super::conservative_video_decode_memory_profile(provider_id, 64, 64, 9),
            None
        );
    }
    assert_eq!(
        super::conservative_video_decode_memory_profile(candle_gen_ltx::config::MODEL_ID, 64, 0, 9,),
        None
    );
    assert_eq!(
        super::conservative_video_decode_memory_profile(
            candle_gen_wan::config::MODEL_ID_T2V_14B,
            u32::MAX,
            u32::MAX,
            u32::MAX,
        ),
        None
    );

    let ltx = super::conservative_video_decode_memory_profile(
        candle_gen_ltx::config::MODEL_ID,
        64,
        64,
        9,
    )
    .unwrap();
    assert_eq!(ltx.resident_decoder_bytes_included(), 0);
    assert_eq!(
        ltx.checked_composed_peak(2_500_000_000, 2_500_000_000),
        Some(5_225_804_800)
    );
    assert_eq!(
        ltx.checked_composed_peak(2_900_000_000, 2_900_000_000),
        Some(5_625_804_800)
    );

    let wan = super::conservative_video_decode_memory_profile(
        candle_gen_wan::config::MODEL_ID_T2V_14B,
        64,
        64,
        9,
    )
    .unwrap();
    assert_eq!(wan.resident_decoder_bytes_included(), 0);
    assert_eq!(
        wan.checked_composed_peak(1_000_000_000, 600_000_000),
        Some(1_265_830_400)
    );
}

#[test]
fn every_registered_generator_advertises_its_exact_latent_space() {
    use candle_gen::gen_core::{
        LatentSpace, FLUX1_LATENT_SPACE, FLUX2_PACKED_LATENT_SPACE, LTX_VIDEO_LATENT_SPACE,
        MOCHI_VIDEO_LATENT_SPACE, QWEN_IMAGE_2_1_Z64_LATENT_SPACE, QWEN_KREA_Z16_LATENT_SPACE,
        SANA_LATENT_SPACE, SD3_LATENT_SPACE, SDXL_LATENT_SPACE, SEEDVR2_VIDEO_LATENT_SPACE,
        SVD_LATENT_SPACE, WAN_Z16_VIDEO_LATENT_SPACE, WAN_Z48_LATENT_SPACE,
    };

    fn expected(
        descriptor: &candle_gen::gen_core::ModelDescriptor,
    ) -> Option<&'static LatentSpace> {
        match descriptor.family {
            "anima" | "qwen-image" | "krea_2" => Some(&QWEN_KREA_Z16_LATENT_SPACE),
            // Qwen-Image 2.1's 64-channel RGBA autoencoder is its own lineage (sc-24109).
            "qwen-image-2-1" => Some(&QWEN_IMAGE_2_1_Z64_LATENT_SPACE),
            "wan" if descriptor.id == "wan2_2_ti2v_5b" => Some(&WAN_Z48_LATENT_SPACE),
            "bernini" | "scail2" | "wan" => Some(&WAN_Z16_VIDEO_LATENT_SPACE),
            "flux" | "chroma" | "z-image" | "pulid" => Some(&FLUX1_LATENT_SPACE),
            "stable-diffusion-3" => Some(&SD3_LATENT_SPACE),
            "sdxl" | "kolors" | "instantid" => Some(&SDXL_LATENT_SPACE),
            "flux2" | "ideogram" => Some(&FLUX2_PACKED_LATENT_SPACE),
            // FLUX 3's packed 16× latent (its own autoencoder with BatchNorm-stat tokens)
            // has no shared decoder consumer, so nothing is advertised (sc-26235).
            "flux3" => None,
            "ltx" => Some(&LTX_VIDEO_LATENT_SPACE),
            "mochi" => Some(&MOCHI_VIDEO_LATENT_SPACE),
            "moss_image" => Some(&FLUX2_PACKED_LATENT_SPACE),
            "sana" => Some(&SANA_LATENT_SPACE),
            "seedvr2" => Some(&SEEDVR2_VIDEO_LATENT_SPACE),
            // Supra2-IMG decodes with stabilityai/sd-vae-ft-mse: SD's 4-channel f8 latent at
            // scale 0.18215, the same space SVD's VAE consumes (sc-24214, as on MLX).
            "svd" | "supra2" => Some(&SVD_LATENT_SPACE),
            // SenseNova's flow head emits RGB patches directly; there is no latent decoder seam.
            "sensenova-u1" => None,
            // Iris-3B generates RGB pixels directly (patch DiT + PiT pixel head, no VAE).
            "iris" => None,
            // MiniMax-H3's denoiser emits a 24-channel joint audio+video latent on the
            // 17-frame clip lattice (token-dropped, seam-blended dual decode — see the crate's
            // `chunking` module). No `LatentTemporalLaw` variant expresses that mapping and no
            // external decoder can consume it, so the descriptor deliberately advertises
            // nothing and fails closed against every decoder swap.
            "minimax_h3" => None,
            // MiniMax-H3-Image (SW-7091) denoises in a 24-channel latent its OWN 2-D ViT decoder
            // (`vae_diffusers/`) upsamples 16x in its output projection; no published latent
            // space names it and no external decoder consumes it, so it fails closed too.
            "minimax_h3_image" => None,
            family => panic!(
                "{} has unclassified latent lineage for registered family {family}",
                descriptor.id
            ),
        }
    }

    let registry = super::provider_registry().unwrap();
    for registration in registry.generators() {
        let descriptor = (registration.descriptor)();
        assert_eq!(
            descriptor.denoiser_output_latent_space,
            expected(&descriptor),
            "{} must advertise the latent space its decoder consumes",
            descriptor.id
        );
    }
}

/// AC (sc-22661 / epic SC-22657 E1+E2): every registered contract surface in the composed media
/// catalog publishes an honest byte decomposition and no fabricated architecture axis.
///
/// This is the registry-wide half of the story's acceptance test. The surfaces are built
/// **weights-free** — the registry names the sentinel snapshot
/// `/__sceneworks_memory_contract_surface__`, which is not on disk — so every provider here
/// lands on the walk's Candle arm: `check_memory_contract_asset_facts` is the byte half that
/// must hold, and `MemoryArchitectureFacts::default()` is the required E2 state. That second
/// rule catches the converse defect — a provider that published an architecture axis on a
/// contract built with nothing to read would have hardcoded it from its own provider id.
///
/// It cannot, on its own, catch a provider that derives *nothing* — `default()` is exactly what
/// that provider publishes here too. `every_materializable_provider_derives_geometry_from_a_snapshot_root`
/// is the arm that does, and the two run over the same composed registry.
///
/// `runtime-cuda` runs this walk over the CUDA bundle's registry; this one keeps the
/// composition root itself covered on a lane that needs no accelerator.
#[test]
fn every_registered_contract_surface_publishes_honest_facts() {
    let registry = super::memory_contract_surface_registry().unwrap();
    gen_core_testkit::memory_contract_surface_registry_facts_conformance(&registry, None);
    // Non-vacuous: the walk must have had surfaces to reject.
    assert!(
        !registry.memory_contract_surfaces().unwrap().is_empty(),
        "the composed catalog must publish contract surfaces for the facts walk to check"
    );
}

/// The providers whose admission accepts a synthetic snapshot root, and which must therefore
/// derive at least one architecture axis from it (sc-22661).
///
/// This is the non-vacuous half of the E2 story. A provider that returned
/// `MemoryArchitectureFacts::default()` unconditionally satisfies every weights-free assertion
/// in `every_registered_contract_surface_publishes_honest_facts` — that walk *requires*
/// `default()` on the Candle arm — so only rebuilding the contract against a materialized root
/// can separate "derives nothing" from "has nothing to derive yet". Reverting any one of these
/// crates' `architecture_facts` to `::default()` turns the assertion below red.
///
/// The catalog's remaining providers are absent for one reason in four shapes, each a
/// *pre-existing admission rule* rather than anything about facts: the route demands an exact
/// resolved catalog route (chroma, sd3, sdxl, qwen-image-edit), an exact immutable turnkey
/// repo/revision (boogu, sana, ideogram, kolors' base tier), a specific tier subdirectory or
/// component file on disk (scail2's `dit.safetensors`, ltx-2.5's video VAE, anima's
/// `diffusion_models/`, sensenova's shards, svd's unquantized surface, ltx-2.3's plain split q4
/// tier), or a whole snapshot layout to walk (krea, bernini, qwen-image). Standing those up is
/// building each provider's own load fixture — which is exactly what each crate's own
/// `architecture_facts_*` test does, and which `every_memory_route_crate_reaches_the_catalog`
/// proves every memory-route crate has.
const MATERIALIZED_ROOT_PROVIDERS: &[&str] = &[
    "candle_kolors_control",
    "candle_kolors_ipadapter",
    "flux1_dev",
    "flux1_schnell",
    "flux2_dev",
    "flux2_klein_9b",
    "krea_2_turbo_control",
    "minimax_h3",
    "z_image",
    "z_image_control",
    "z_image_turbo",
    "z_image_turbo_control",
];

/// AC (sc-22661 / epic SC-22657 E2): the registry-level walk is non-vacuous. Every provider
/// that can be handed a materialized snapshot root must derive geometry from it — the assertion
/// an unconditional `MemoryArchitectureFacts::default()` fails, and the one the weights-free
/// walk structurally cannot make.
#[test]
fn every_materializable_provider_derives_geometry_from_a_snapshot_root() {
    use std::collections::BTreeSet;

    let tmp = tempfile::tempdir().unwrap();
    let root = synthetic_snapshot_root(tmp.path());
    let expected = MATERIALIZED_ROOT_PROVIDERS
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    assert_eq!(
        expected.len(),
        MATERIALIZED_ROOT_PROVIDERS.len(),
        "the materialized-root list must not repeat a provider"
    );
    let registry = super::memory_contract_surface_registry().unwrap();
    let registered = registry
        .memory_strategy_registrations()
        .map(|registration| registration.provider_id)
        .collect::<BTreeSet<_>>();
    assert!(
        expected.is_subset(&registered),
        "the materialized-root list names providers this catalog does not register: {:?}",
        expected.difference(&registered).collect::<Vec<_>>()
    );

    let lookup = |provider_id: &str| expected.contains(provider_id).then(|| root.clone());
    let coverage = gen_core_testkit::memory_contract_surface_registry_facts_conformance(
        &registry,
        Some(&lookup),
    );
    assert_eq!(
        coverage.materialized_providers_checked,
        MATERIALIZED_ROOT_PROVIDERS.len(),
        "every listed provider must have been rebuilt against the synthetic root"
    );
}

/// A synthetic snapshot root carrying the component layouts and config keys the catalog's
/// providers read.
fn synthetic_snapshot_root(base: &std::path::Path) -> std::path::PathBuf {
    let root = base.join("sc22661-synthetic-snapshot");
    for (component, config) in SYNTHETIC_COMPONENT_CONFIGS {
        let dir = if component.is_empty() {
            root.clone()
        } else {
            root.join(component)
        };
        std::fs::create_dir_all(&dir).expect("synthetic component dir");
        std::fs::write(dir.join("config.json"), config).expect("synthetic component config");
    }
    root
}

const SYNTHETIC_COMPONENT_CONFIGS: &[(&str, &str)] = &[
    (
        "",
        r#"{"patch_size": 2, "llm_config": {"hidden_size": 4096, "num_hidden_layers": 32,
                "num_attention_heads": 32, "head_dim": 128}}"#,
    ),
    (
        "transformer",
        r#"{"in_channels": 64, "out_channels": 64, "hidden_size": 3072, "num_heads": 24,
                "num_attention_heads": 24, "attention_head_dim": 128, "depth": 12,
                "num_layers": 19, "num_single_layers": 38, "patch_size": 2, "caption_channels": 2304,
                "num_key_value_heads": 8, "cross_attention_dim": 2048, "context_in_dim": 2560,
                "axes_dim": [16, 56, 56], "checkpoint": false}"#,
    ),
    (
        "unet",
        r#"{"in_channels": 4, "block_out_channels": [320, 640, 1280],
                "attention_head_dim": [5, 10, 20], "layers_per_block": 2, "num_attention_heads": 20}"#,
    ),
    (
        "vae",
        r#"{"latent_channels": 16, "z_channels": 16, "block_out_channels": [128, 256, 512, 512],
                "scale_factor_spatial": 8, "temperal_downsample": [false, true, true],
                "patch_size": [1, 2, 2], "dim_mult": [1, 2, 4, 4]}"#,
    ),
];

#[test]
fn every_registered_memory_strategy_rejects_cross_route_decode_geometry() {
    use std::collections::{BTreeMap, BTreeSet};

    let registry = super::provider_registry().unwrap();
    let contract_registry = super::memory_contract_surface_registry().unwrap();
    gen_core_testkit::memory_contract_surface_registry_conformance(&contract_registry);
    let surfaces = contract_registry.memory_contract_surfaces().unwrap();

    // Shape, not population. The registration/surface/composed totals used to be pinned as
    // hand-maintained numbers (`24`/`23`, `21 * 12 + 2 * 16 [+ 6]`, `4`), which any legitimate
    // catalog growth re-trips while saying nothing about *which* provider moved.
    //
    // Scope, stated precisely: every claim below reads the same registry, so it constrains that
    // registry's *internal consistency* — a witness set that is orphaned, doubled, ragged, or
    // mismatched against the composed-route seam. It cannot, on its own, notice a registration
    // that vanished together with its fixture, because that shrinks both sides at once. The
    // registration set is anchored to something outside the registry — the provider crate
    // sources — by `every_memory_route_crate_reaches_the_catalog`, which is what replaced the
    // `24`/`23` pin. Read the two together.

    // Coverage is exact in both directions: each memory-strategy registration either publishes
    // optimized surfaces or is a resident-only witness, and nothing else reaches the inventory.
    let strategy_ids = contract_registry
        .memory_strategy_registrations()
        .map(|registration| registration.provider_id)
        .collect::<BTreeSet<_>>();
    let resident_only_ids = strategy_ids
        .iter()
        .copied()
        .filter(|id| {
            contract_registry
                .route_record(id)
                .and_then(|route| route.structure.memory_contract.as_ref())
                .is_some_and(|spec| spec.resident_only)
        })
        .collect::<BTreeSet<_>>();
    assert!(
        resident_only_ids.is_subset(&strategy_ids),
        "resident-only witnesses without a memory-strategy registration: {:?}",
        resident_only_ids
            .difference(&strategy_ids)
            .collect::<Vec<_>>()
    );
    let surfaced_ids = surfaces
        .iter()
        .map(|surface| surface.contract.provider_id.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        surfaced_ids,
        strategy_ids
            .difference(&resident_only_ids)
            .copied()
            .collect::<BTreeSet<_>>(),
        "optimized surfaces must cover exactly the non-resident-only memory registrations"
    );

    // What the old `21 * 12 + 2 * 16 + 6` arithmetic was really asserting, per provider: a
    // witness set is a full rectangle over the residency/materialization axes for every tier it
    // publishes (12 = 3 tiers x 2 policies x 2 shapes, 16 = 4 tiers x 4, and TI2V-5B's 6 =
    // 3 tiers x 2 policies x its single eager shape). Stated as a rectangle it is derived, so it
    // holds at any catalog size — and on the tier and shape axes it is stronger, because a
    // provider that dropped one (policy, shape) cell only moved the old global sum by
    // coincidence.
    //
    // A rectangle alone cannot see a *whole* axis collapse, though: drop every Sequential
    // surface and the remaining Resident-only set is still a perfect rectangle. The residency
    // axis is the one with a universe that does not vary by provider — every Candle memory route
    // is witnessed under both offload policies — so it is pinned to the `OffloadPolicy` enum
    // rather than to the provider's own set. Tier and shape stay per-provider derived: those
    // genuinely differ (TI2V-5B has no deferred block loader, tiers vary with what a route
    // ships).
    //
    // `MemoryContractSurfaceSelector::id` is the stable `tier:policy:shape` encoding of the three
    // axes, so splitting it recovers them without needing `Ord` on the runtime enums.
    let axes = |id: &'static str| {
        let mut parts = id.split(':');
        let tier = parts.next().expect("selector ids start with a tier");
        let policy = parts.next().expect("selector ids name a residency policy");
        let shape = parts
            .next()
            .expect("selector ids name a materialization shape");
        assert_eq!(parts.next(), None, "unexpected selector id shape: {id:?}");
        (tier, policy, shape)
    };
    let offload_policy_universe = {
        use candle_gen::gen_core::{
            LoadShape, MemoryContractSurfaceSelector, MemoryContractSurfaceTier, OffloadPolicy,
        };
        // Exhaustiveness guard: a new `OffloadPolicy` variant has to be classified here on
        // purpose instead of quietly shrinking the universe every provider is measured against.
        fn _every_policy_is_listed(policy: OffloadPolicy) {
            match policy {
                OffloadPolicy::Resident | OffloadPolicy::Sequential => {}
            }
        }
        let tokens = [OffloadPolicy::Resident, OffloadPolicy::Sequential]
            .into_iter()
            .map(|offload_policy| {
                axes(
                    MemoryContractSurfaceSelector {
                        tier: MemoryContractSurfaceTier::Bf16,
                        offload_policy,
                        load_shape: LoadShape::EagerMaterialization,
                    }
                    .id(),
                )
                .1
            })
            .collect::<Vec<_>>();
        let universe = tokens.iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(
            universe.len(),
            tokens.len(),
            "each OffloadPolicy must encode a distinct selector token"
        );
        universe
    };

    let mut published = BTreeMap::<&str, BTreeSet<_>>::new();
    for surface in &surfaces {
        published
            .entry(surface.contract.provider_id.as_str())
            .or_default()
            .insert(axes(surface.selector.id()));
    }
    for (provider_id, selectors) in &published {
        let tiers = selectors
            .iter()
            .map(|(tier, ..)| *tier)
            .collect::<BTreeSet<_>>();
        let policies = selectors
            .iter()
            .map(|(_, policy, _)| *policy)
            .collect::<BTreeSet<_>>();
        let shapes = selectors
            .iter()
            .map(|(.., shape)| *shape)
            .collect::<BTreeSet<_>>();
        let mut rectangle = BTreeSet::new();
        for tier in &tiers {
            for policy in &policies {
                for shape in &shapes {
                    rectangle.insert((*tier, *policy, *shape));
                }
            }
        }
        assert_eq!(
            *selectors, rectangle,
            "{provider_id} publishes a ragged witness set: every tier it declares must be \
                 witnessed on every residency/materialization combination it supports"
        );
        assert_eq!(
                policies, offload_policy_universe,
                "{provider_id} witnesses only the {policies:?} residency policies; every Candle \
                 memory route must be witnessed across the whole OffloadPolicy universe \
                 {offload_policy_universe:?}. A rectangle survives a whole axis collapsing, so this \
                 is checked against the enum rather than against the provider's own set"
            );
    }

    // Composed routes are exactly the memory registrations with no standalone generator:
    // `register_memory_strategy` rejects an unmatched id, so `register_composed_memory_strategy`
    // is the only seam that admits one. Deriving the set that way asserts the `composed` flag
    // agrees with the registration seam rather than pinning how many composed routes exist.
    let generator_ids = contract_registry
        .generators()
        .map(|registration| (registration.descriptor)().id)
        .collect::<BTreeSet<_>>();
    let observed_composed = surfaces
        .iter()
        .filter(|surface| surface.composed)
        .map(|surface| surface.contract.provider_id.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        observed_composed,
        surfaced_ids
            .iter()
            .copied()
            .filter(|id| !generator_ids.contains(id))
            .collect::<BTreeSet<_>>(),
        "the composed flag must mark exactly the generator-less memory routes"
    );
    assert!(
        !observed_composed.is_empty(),
        "the Candle catalog publishes composed memory routes; none were observed"
    );

    let spec = candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(
        "/nonexistent".into(),
    ));
    gen_core_testkit::memory_strategy_registry_conformance(&registry, &spec);
}

#[test]
fn krea_raw_and_edit_publish_exact_request_scoped_candle_surfaces() {
    use candle_gen::gen_core::{MemoryContractSurfaceTier, MemoryStrategy, MemoryStrategySupport};

    let registry = super::memory_contract_surface_registry().unwrap();
    let surfaces = registry.memory_contract_surfaces().unwrap();
    for provider_id in ["krea_2_raw", "krea_2_edit", "krea_2_turbo_edit"] {
        let provider_surfaces: Vec<_> = surfaces
            .iter()
            .filter(|surface| surface.contract.provider_id == provider_id)
            .collect();
        assert_eq!(provider_surfaces.len(), 12, "{provider_id}");
        let tiers = provider_surfaces
            .iter()
            .map(|surface| surface.resolved_artifact_tier())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            tiers,
            [
                MemoryContractSurfaceTier::Bf16,
                MemoryContractSurfaceTier::Q4,
                MemoryContractSurfaceTier::Q8,
            ]
            .into_iter()
            .collect(),
            "{provider_id}"
        );
        // sc-22735: these are weights-free declarations, so their identities live in the
        // registry-behavior namespace and carry their own (route, declared tier) key. The
        // production strings — `krea-2-<route>-<tier>-cuda-staged-residency-v1` — are what a
        // measured anchor binds to, and no catalog surface may republish one.
        let mut declared = std::collections::BTreeSet::new();
        for surface in provider_surfaces {
            assert!(!surface.composed, "{provider_id}");
            assert_eq!(
                surface.contract.asset_facts,
                candle_gen::gen_core::MemoryAssetFacts::default(),
                "{provider_id}"
            );
            let fingerprint = &surface.contract.calibration.as_ref().unwrap().fingerprint;
            let tier = match surface.resolved_artifact_tier() {
                MemoryContractSurfaceTier::Bf16 => "bf16",
                MemoryContractSurfaceTier::Q4 => "q4",
                MemoryContractSurfaceTier::Q8 => "q8",
                other => panic!("{provider_id}: unexpected surface tier {other:?}"),
            };
            assert_eq!(
                fingerprint,
                &format!(
                    "krea-2-candle-registry-behavior-v1-{}-{tier}",
                    provider_id.replace('_', "-")
                ),
                "{provider_id}:{}",
                surface.selector.id()
            );
            for cell in ["q4", "q8", "bf16"] {
                assert_ne!(
                    fingerprint,
                    &format!(
                        "{}-{cell}-cuda-staged-residency-v1",
                        provider_id.replace('_', "-")
                    ),
                    "{provider_id}: a weights-free surface must never republish a production \
                         calibration identity"
                );
            }
            declared.insert(fingerprint.clone());
            for strategy in MemoryStrategy::ALL {
                let expected = matches!(
                    strategy,
                    MemoryStrategy::Resident | MemoryStrategy::StagedResidency
                );
                assert_eq!(
                    surface.contract.capability(strategy).unwrap().support
                        == MemoryStrategySupport::Implemented,
                    expected,
                    "{provider_id}:{}:{strategy:?}",
                    surface.selector.id()
                );
            }
        }
        assert_eq!(
            declared.len(),
            3,
            "{provider_id}: one declaration per artifact tier: {declared:?}"
        );
    }
}

#[test]
fn z_image_publishes_exact_typed_candle_rung_four_surfaces() {
    use candle_gen::gen_core::{
        LoadShape, MemoryContractSurfaceTier, MemoryStrategy, MemoryStrategySupport,
    };

    let registry = super::memory_contract_surface_registry().unwrap();
    let surfaces = registry.memory_contract_surfaces().unwrap();
    for (provider_id, expected_count, composed, fingerprint) in [
        (
            "z_image",
            6,
            false,
            "z-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v2",
        ),
        (
            "z_image_turbo",
            6,
            false,
            "z-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v2",
        ),
        (
            "z_image_control",
            6,
            false,
            "z-image-cuda-base-control-host-decode-streamed-device-format-blocks-v2",
        ),
        (
            "z_image_turbo_control",
            6,
            false,
            "z-image-cuda-base-control-host-decode-streamed-device-format-blocks-v2",
        ),
    ] {
        let provider_surfaces: Vec<_> = surfaces
            .iter()
            .filter(|surface| surface.contract.provider_id == provider_id)
            .collect();
        assert_eq!(provider_surfaces.len(), 12, "{provider_id}");
        let mut implemented = 0;
        for surface in provider_surfaces {
            let expected = matches!(
                surface.resolved_artifact_tier(),
                MemoryContractSurfaceTier::Bf16
                    | MemoryContractSurfaceTier::Q4
                    | MemoryContractSurfaceTier::Q8
            ) && surface.selector.load_shape == LoadShape::DeferredMaterialization;
            let rung = surface
                .contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .expect("complete Candle ladder");
            assert_eq!(
                rung.support,
                if expected {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                },
                "{}:{}",
                provider_id,
                surface.selector.id()
            );
            implemented += usize::from(expected);
            assert_eq!(surface.composed, composed, "{provider_id}");
            let published = &surface.contract.calibration.as_ref().unwrap().fingerprint;
            assert_eq!(published, fingerprint, "{provider_id}");
            assert_eq!(
                surface.contract.asset_facts,
                candle_gen::gen_core::MemoryAssetFacts::default(),
                "{provider_id}: weights-free surfaces cannot claim real inventory"
            );
            if composed {
                assert!(
                    surface.spec.control.is_some(),
                    "{provider_id}:{} missing mandatory control source",
                    surface.selector.id()
                );
            }
        }
        assert_eq!(implemented, expected_count, "{provider_id}");
    }
}

#[test]
fn cfg_capability_matrix_matches_the_registered_candle_render_paths() {
    let registry = super::provider_registry().unwrap();
    let descriptor = |id: &str| {
        registry
            .generators()
            .find_map(|registration| {
                let descriptor = (registration.descriptor)();
                (descriptor.id == id).then_some(descriptor)
            })
            .unwrap_or_else(|| panic!("{id} missing from Candle catalog"))
    };

    let klein = descriptor("flux2_klein_9b").capabilities;
    assert!(klein.supports_guidance);
    assert!(klein.supports_negative_prompt);
    assert!(!klein.supports_true_cfg);

    for id in ["sd3_5_large", "sd3_5_medium"] {
        let capabilities = descriptor(id).capabilities;
        assert!(capabilities.supports_guidance, "{id}");
        assert!(capabilities.supports_negative_prompt, "{id}");
        assert!(!capabilities.supports_true_cfg, "{id}");
    }
    let turbo = descriptor("sd3_5_large_turbo").capabilities;
    assert!(turbo.supports_guidance);
    assert!(turbo.supports_negative_prompt);
    assert!(!turbo.supports_true_cfg);

    for id in ["sensenova_u1_8b", "sensenova_u1_8b_fast"] {
        let capabilities = descriptor(id).capabilities;
        assert!(capabilities.supports_guidance, "{id}");
        assert!(!capabilities.supports_negative_prompt, "{id}");
        assert!(capabilities.supports_true_cfg, "{id} image CFG");
        assert_eq!(
            capabilities.conditioning,
            vec![
                ConditioningKind::Reference,
                ConditioningKind::MultiReference,
            ],
            "{id} registered conditioned-image surface"
        );
    }
}

#[test]
fn complete_catalog_has_stable_conforming_surface() {
    let registry = super::provider_registry().unwrap();
    let generators: Vec<String> = registry
        .generators()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();
    let trainers: Vec<String> = registry
        .trainers()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();
    let captioners: Vec<String> = registry
        .captioners()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();
    let image_embedders: Vec<String> = registry
        .image_embedders()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();
    let text_embedders: Vec<String> = registry
        .text_embedders()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();

    // sc-25683: the Iris-3B restorer is the catalog's first (image) transform.
    let transforms: Vec<String> = registry
        .transforms()
        .map(|r| (r.descriptor)().id.to_string())
        .collect();
    assert_eq!(transforms, ["iris_3b_restore"]);
    assert!(registry
        .transforms()
        .all(|r| (r.descriptor)().backend == "candle"));
    assert_eq!(
        registry.descriptor_conformance_errors(),
        Vec::<String>::new()
    );
    assert!(registry
        .generators()
        .all(|r| (r.descriptor)().backend == "candle"));
    assert!(registry
        .trainers()
        .all(|r| (r.descriptor)().backend == "candle"));
    assert_eq!(
        generators,
        [
            "anima_base",
            "anima_aesthetic",
            "anima_turbo",
            "bernini_renderer",
            "bernini",
            "chroma1_hd",
            "chroma1_base",
            "chroma1_flash",
            "flux1_schnell",
            "flux1_dev",
            "flux1_dev_control",
            "flux1_dev_ip_adapter",
            "flux1_schnell_ip_adapter",
            "flux2_klein_9b",
            "flux2_dev",
            "flux2_klein_9b_edit",
            "flux2_dev_edit",
            "flux2_dev_control",
            "flux3_klein",
            "flux3_klein_base",
            "ideogram_4",
            "ideogram_4_turbo",
            "instantid",
            "iris_3b",
            "kolors",
            "kolors_ip_adapter",
            "kolors_control",
            "krea_2_turbo",
            "krea_2_raw",
            "krea_2_edit",
            "krea_2_turbo_edit",
            "krea_2_turbo_control",
            "ltx_2_3_distilled",
            "ltx_2_5_distilled",
            "minimax_h3",
            "minimax_h3_image",
            "mochi_1",
            "moss_image_base",
            "moss_image_sft",
            "pulid_flux",
            "qwen_image",
            "qwen_image_edit",
            "qwen_image_edit_2509",
            "qwen_image_edit_2511",
            "qwen_image_edit_2511_lightning",
            "qwen_image_control",
            "qwen_image_2_1",
            "qwen_image_2_1_turbo",
            "sana_1600m",
            "sana_sprint_1600m",
            "scail2_14b",
            "sd3_5_large",
            "sd3_5_large_turbo",
            "sd3_5_medium",
            "sdxl",
            "sdxl_edit",
            "sdxl_detail",
            "sdxl_control",
            "sdxl_ip_adapter",
            "seedvr2",
            "seedvr2_3b",
            "seedvr2_7b",
            "sensenova_u1_8b",
            "sensenova_u1_8b_fast",
            "supra2_img",
            "svd_xt",
            "wan2_2_ti2v_5b",
            "wan2_2_t2v_14b",
            "wan2_2_i2v_14b",
            "wan_vace",
            "wan2_2_vace_fun_14b",
            "z_image_turbo",
            "z_image",
            "z_image_turbo_control",
            "z_image_control",
        ]
    );
    assert_eq!(
        trainers,
        [
            "anima_base",
            "flux3_klein_base",
            "iris_3b",
            "iris_3b_depth",
            "iris_3b_restore",
            "kolors",
            "krea_2_raw",
            "krea_2_control",
            "ltx_2_3",
            "ltx_2_5_distilled",
            "minimax_h3_image",
            "moss_image_base",
            "moss_image_sft",
            "qwen_image_2_1",
            "sd3_5_large",
            "sd3_5_medium",
            "sdxl",
            "wan2_2_t2v_14b",
            "wan2_2_i2v_14b",
            "wan2_2_ti2v_5b",
            "z_image_turbo",
        ]
    );
    assert_eq!(
        captioners,
        ["fancyfeast/llama-joycaption-beta-one-hf-llava"]
    );
    assert_eq!(image_embedders, ["clip_vit_l14"]);
    assert_eq!(text_embedders, ["clip_vit_l14_text"]);

    // sc-16667: the pinned surface and the model-weight licence mapping move together — this is
    // where a surface change and a mapping change meet. Fifteen of the seventeen trainer ids are
    // also generator ids (`krea_2_control` and `ltx_2_3` are trainer-only), which is why 57
    // generators + 2 trainer-only ids + 1 captioner + 2 embedders are 62 distinct ids (sc-24109
    // adds `qwen_image_2_1`, a generator with its own component row; its sc-24160 trainer
    // reuses that row; sc-25680 adds `iris_3b`, a generator with its own complete row; sc-25683
    // adds the `iris_3b_restore` transform with its own complete row: 63 / 53; the sc-25686
    // `iris_3b` trainer reuses the generator's row and adds no id; the sc-25687 `iris_3b_depth`
    // trainer is a new id with its own complete row: 64 / 54; the sc-25688 `iris_3b_restore`
    // trainer reuses the transform's id and row and adds no id; sc-25901 adds
    // `qwen_image_2_1_turbo`, a generator with its own complete row: 65 / 55; sc-26235 adds
    // `flux3_klein`, a generator with its own complete row: 66 / 56; sc-26239 adds
    // `flux3_klein_base`, a generator with its own complete row: 67 / 57; the sc-26240
    // `flux3_klein_base` trainer reuses that generator's id and row and adds no id; sc-24214
    // adds `supra2_img`, a generator with its own complete row: 70 / 60 with the MOSS pair;
    // `krea_2_turbo_control` and SW-7091's `minimax_h3_image` each add a generator id with its own
    // row: 72 / 62).
    //
    // Registration is never conditioned on the mapping: 55 < 65 because ten ids load nothing
    // the shared checkpoint table covers, and they ship exactly as before. That gap is a hole in
    // our metadata for CI to report, and `licenses::tests` pins which ten and why — as
    // `#[cfg(test)]` data, so no gate can read it and suppress them.
    let distinct: std::collections::BTreeSet<&String> = generators
        .iter()
        .chain(&trainers)
        .chain(&captioners)
        .chain(&image_embedders)
        .chain(&text_embedders)
        .chain(&transforms)
        .collect();
    assert_eq!(distinct.len(), 82);
    assert_eq!(super::provider_components().len(), 78);
}

/// The manifest emitter runs on **this** catalog's three slices, and its output is
/// deterministic.
///
/// Deliberately cheap. Byte-stability of the shared emitter was settled in sc-16663 (#406,
/// #411) and the audio lane gates its bytes against a committed file; there is no committed
/// Candle media manifest to compare against, because merging the three catalogs into one
/// release artifact is sc-16664's job. So this pins only what is this crate's to pin: the
/// function is reachable, emits the schema-3 shape with all three layers present, and returns
/// the same bytes call to call.
#[test]
fn component_licenses_manifest_json_is_well_formed_and_stable() {
    let generated = super::component_licenses_manifest_json();
    assert!(!generated.is_empty());

    let parsed: serde_json::Value =
        serde_json::from_str(&generated).expect("manifest is valid JSON");
    assert_eq!(parsed["schema_version"], 3);
    assert_eq!(parsed["kind"], "model-weight-licenses");
    // A consumer reads one document and finds all three layers in it.
    for section in ["families", "components", "providers"] {
        assert!(
            parsed[section]
                .as_array()
                .is_some_and(|rows| !rows.is_empty()),
            "manifest section {section:?} is missing or empty"
        );
    }
    assert_eq!(
        parsed["providers"].as_array().expect("providers").len(),
        super::provider_components().len()
    );

    assert_eq!(
        super::component_licenses_manifest_json(),
        generated,
        "the emitter must be deterministic — a merged release artifact compares bytes"
    );
}

/// Pin the NVFP4 tier's catalog surface (epic 11037, sc-11042 Option A): the FP4 tier is exposed
/// **only** under the `cuda` feature (consumer Blackwell `sm_120`); the CPU candle bundle surfaces
/// no advanced tier. The MLX/macOS runtime uses a separate `mlx-gen-catalog` with no such surface —
/// the third leg of the pinned platform difference.
#[test]
fn nvfp4_tier_surface_is_cuda_only() {
    #[cfg(feature = "cuda")]
    assert_eq!(
        super::nvfp4_quant_tiers(),
        &[super::media::gen_core::Quant::Nvfp4],
        "NVFP4 must be surfaced on the cuda catalog"
    );
    #[cfg(not(feature = "cuda"))]
    assert!(
        super::nvfp4_quant_tiers().is_empty(),
        "NVFP4 must NOT be surfaced on a non-cuda (CPU) candle catalog"
    );

    // `SURFACES_NVFP4_TIER` is what dependent bundles read instead of a `cfg!` they cannot write;
    // it must never drift from the tier list itself.
    assert_eq!(
        super::SURFACES_NVFP4_TIER,
        !super::nvfp4_quant_tiers().is_empty(),
        "SURFACES_NVFP4_TIER must agree with nvfp4_quant_tiers()"
    );
}

#[test]
fn krea_cuda_memory_contract_is_not_exposed_by_the_cpu_catalog() {
    let registry = super::provider_registry().expect("catalog");
    let registered = registry
        .memory_strategy_registrations()
        .any(|registration| registration.provider_id == "krea_2_turbo");
    assert_eq!(registered, cfg!(feature = "cuda"));
}

#[test]
fn krea_catalog_rejects_missing_assets_when_cuda_contract_is_registered() {
    let registry = super::provider_registry().expect("catalog");
    let directory = tempfile::tempdir().unwrap();
    let spec = super::media::gen_core::LoadSpec::new(super::media::gen_core::WeightsSource::Dir(
        directory.path().join("missing"),
    ));
    let contract = registry.memory_strategy_contract("krea_2_turbo", &spec);
    #[cfg(feature = "cuda")]
    assert!(
        contract.is_err(),
        "CUDA production admission requires real assets"
    );
    #[cfg(not(feature = "cuda"))]
    assert!(contract.expect("known Krea generator").is_none());
}

/// sc-27309: Wan's sampler menus, pinned against the MLX twin (`mlx-gen-wan`). The dense 5B and both
/// VACE routes advertise exactly the MLX menus (the native flow-SNR `uni_pc` / `euler` / `dpmpp_2m`,
/// the 5B's gen-core fold-ins, the legacy aliases), so a recipe validates identically on both
/// platforms. The 14B MoE routes are the one deliberate difference: MLX also folds the gen-core
/// solvers (`euler_ancestral`, `heun`, `dpmpp_sde`, `ddim`) into its expert-routed denoise, while the
/// Candle 14B denoise drives only its native schedulers — so those four names are refused here.
#[test]
fn wan_sampler_menus_match_mlx_except_the_pinned_14b_fold_in_gap() {
    const NATIVE: [&str; 5] = ["uni_pc", "euler", "dpmpp_2m", "unipc", "dpmpp2m"];
    const MLX_FULL: [&str; 9] = [
        "uni_pc",
        "euler",
        "dpmpp_2m",
        "euler_ancestral",
        "heun",
        "dpmpp_sde",
        "ddim",
        "unipc",
        "dpmpp2m",
    ];
    let registry = super::provider_registry().unwrap();
    let menu = |id: &str| -> Vec<&'static str> {
        let descriptor = registry
            .generators()
            .map(|r| (r.descriptor)())
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("{id} is not registered"));
        descriptor.capabilities.samplers
    };
    assert_eq!(menu("wan2_2_ti2v_5b"), MLX_FULL);
    for id in ["wan_vace", "wan2_2_vace_fun_14b"] {
        assert_eq!(menu(id), NATIVE, "{id}");
    }
    for id in ["wan2_2_t2v_14b", "wan2_2_i2v_14b"] {
        assert_eq!(
            menu(id),
            NATIVE,
            "{id}: the Candle 14B denoise has no gen-core fold-in (MLX advertises one)"
        );
    }
}

/// SW-6132: every provider a product can run has a stated attention routing, so a job-level
/// lossy-attention opt-in is either honoured (the shared helpers) or refused upfront (bespoke).
#[test]
fn catalog_attention_routing_covers_every_provider() {
    let registry = super::provider_registry().unwrap();
    let mut registered: Vec<String> = registry
        .generators()
        .map(|r| (r.descriptor)().id.to_string())
        .chain(
            registry
                .transforms()
                .map(|r| (r.descriptor)().id.to_string()),
        )
        .chain(
            registry
                .captioners()
                .map(|r| (r.descriptor)().id.to_string()),
        )
        .chain(
            registry
                .image_embedders()
                .map(|r| (r.descriptor)().id.to_string()),
        )
        .chain(
            registry
                .text_embedders()
                .map(|r| (r.descriptor)().id.to_string()),
        )
        .collect();
    registered.sort();
    registered.dedup();
    let mut table: Vec<String> = super::SHARED_ATTENTION_ROUTING
        .iter()
        .map(|(id, _)| id.to_string())
        .collect();
    let rows = table.len();
    table.sort();
    table.dedup();
    assert_eq!(rows, table.len(), "a provider is listed twice");
    assert_eq!(
        table, registered,
        "every registered provider (and only those) states its attention routing"
    );
    use super::LossyServe::{Never, Served};
    use super::SharedAttentionRouting::{self as R, Bespoke, SharedHelpers};
    let serves = |id: &str| match super::shared_attention_routing(id) {
        Some(SharedHelpers { int8, sol }) => Some((int8 == Served, sol == Served)),
        Some(Bespoke) => None,
        None => panic!("{id} is not listed"),
    };
    for (id, want) in [
        ("krea_2_turbo", Some((true, true))),
        ("wan2_2_ti2v_5b", Some((true, true))),
        ("flux1_dev", Some((true, true))),
        // f32 attention runs at bf16 in the shared dispatch: both kernels.
        ("ltx_2_3_distilled", Some((true, true))),
        ("flux2_dev", Some((true, true))),
        ("svd_xt", Some((true, true))),
        // 64 / 120-wide heads are zero-padded to the kernels' widths: both kernels.
        ("sdxl", Some((true, true))),
        ("instantid", Some((true, true))),
        // Real kernel gaps only: a mask on every call, 256-wide heads, no self-attention.
        ("mochi_1", Some((false, false))),
        ("sensenova_u1_8b", Some((false, false))),
        ("ideogram_4", Some((false, false))),
        ("qwen_image_2_1", Some((true, false))),
        ("kolors", Some((true, true))),
        // The control / edit / IP-Adapter routes ride their base model's shared attention.
        ("kolors_ip_adapter", Some((true, true))),
        ("sdxl_control", Some((true, true))),
        ("flux1_dev_ip_adapter", Some((true, true))),
        ("flux2_dev_edit", Some((true, true))),
        ("qwen_image_edit_2511", Some((true, true))),
        ("z_image_control", Some((true, true))),
        ("moss_image_base", None),
        ("sana_1600m", None),
        ("supra2_img", None),
    ] {
        assert_eq!(serves(id), want, "{id}");
    }
    // Every `Never` carries a reason for the typed refusal.
    for (id, routing) in super::SHARED_ATTENTION_ROUTING {
        if let SharedHelpers { int8, sol } = routing {
            for serve in [int8, sol] {
                if let Never(why) = serve {
                    assert!(!why.trim().is_empty(), "{id}");
                }
            }
        }
    }
    assert_eq!(
        R::ALL,
        SharedHelpers {
            int8: Served,
            sol: Served
        }
    );
    assert_eq!(super::shared_attention_routing("no_such_model"), None);
}

/// SW-6132: the upfront admission of a job's lossy-attention opt-ins is typed for every refusal.
#[test]
fn lossy_attention_admission_is_typed() {
    use super::media::fused_attention::{
        Int8AttentionConfig, LossyAttentionOptIns, SolConfig, INT8_ATTN_COMPILED, SOL_ATTN_COMPILED,
    };
    use super::media::gen_core::Error;
    let admit = super::admit_lossy_attention;
    let int8 = LossyAttentionOptIns {
        int8: Some(Int8AttentionConfig::default()),
        sol: None,
    };
    let sol = LossyAttentionOptIns {
        int8: None,
        sol: Some(SolConfig::top_k(0.25)),
    };
    let unsupported = |r: super::media::gen_core::Result<()>, needle: &str| match r {
        Err(Error::Unsupported(m)) => assert!(m.contains(needle), "{m}"),
        other => panic!("expected Unsupported({needle}), got {other:?}"),
    };
    // Nothing requested: always admitted, even for a bespoke or unknown id.
    for id in ["moss_image_base", "no_such_model", "krea_2_turbo"] {
        admit(id, &LossyAttentionOptIns::OFF).unwrap();
    }
    unsupported(admit("moss_image_base", &int8), "runs its own attention");
    unsupported(admit("sana_1600m", &sol), "runs its own attention");
    unsupported(admit("no_such_model", &int8), "not a Candle provider");
    let bad = LossyAttentionOptIns {
        int8: None,
        sol: Some(SolConfig::top_k(0.0)),
    };
    unsupported(admit("wan2_2_t2v_14b", &bad), "topk_ratio");
    for (opt_ins, compiled, needle) in [
        (int8, INT8_ATTN_COMPILED, "INT8 attention kernel"),
        (sol, SOL_ATTN_COMPILED, "Sol-Attn kernel"),
    ] {
        for id in ["krea_2_turbo", "wan2_2_ti2v_5b", "flux1_dev", "pulid_flux"] {
            let got = admit(id, &opt_ins);
            if compiled {
                got.unwrap();
            } else {
                unsupported(got, needle);
            }
        }
    }
    // A kernel the provider's attention can never take is refused upfront with its reason, even
    // when the other requested kernel would serve (never admitted and then rendered exact).
    let both = LossyAttentionOptIns {
        int8: Some(Int8AttentionConfig::default()),
        sol: Some(SolConfig::top_k(0.25)),
    };
    unsupported(
        admit("mochi_1", &int8),
        "int8_attention: `mochi_1` attends under its text padding mask",
    );
    unsupported(admit("sensenova_u1_8b", &sol), "block-causal mask");
    unsupported(admit("ideogram_4", &int8), "256-wide attention heads");
    unsupported(admit("qwen_image_2_1", &sol), "block-causally");
    unsupported(
        admit("qwen_image_2_1", &both),
        "sol_attention: `qwen_image_2_1`",
    );
    // Operand layout is never refused: f32 attention and 64 / 120-wide heads take both kernels.
    if INT8_ATTN_COMPILED && SOL_ATTN_COMPILED {
        for id in [
            "flux2_dev",
            "ltx_2_3_distilled",
            "svd_xt",
            "sdxl",
            "instantid",
            "kolors",
        ] {
            admit(id, &both).unwrap();
        }
        admit("qwen_image_2_1", &int8).unwrap();
    }
}

/// SW-6979 (`REG-1`, `REG-2`, `AP5`): every registered generator in the Candle media catalog is
/// backed by a [`RouteRecord`], and both route-record and descriptor conformance sweeps pass on
/// both the production catalog and the weights-free contract-surface catalog.
#[test]
fn every_registered_generator_is_backed_by_a_conforming_route_record() {
    for (label, registry) in [
        ("provider_registry", super::provider_registry().unwrap()),
        (
            "memory_contract_surface_registry",
            super::memory_contract_surface_registry().unwrap(),
        ),
    ] {
        let generators: Vec<&'static str> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert!(
            !generators.is_empty(),
            "Candle {label} registered no generators"
        );
        for id in &generators {
            assert!(
                registry.route_record(id).is_some(),
                "Candle {label} generator `{id}` must register through a RouteRecord (REG-1)"
            );
        }
        assert_eq!(
            registry.route_conformance_errors(),
            Vec::<String>::new(),
            "Candle {label} route-record conformance sweep failed"
        );
        assert_eq!(
            registry.descriptor_conformance_errors(),
            Vec::<String>::new(),
            "Candle {label} descriptor conformance sweep failed"
        );
    }
}

/// SW-6979 (`HOOK-4`, `AP5`): `krea_2_raw`'s render-plan compiler only compiles explicit
/// multi-phase requests (`req.phases.is_some()`), so its `RouteRecord` must declare
/// `RenderPlanScope::MultiphaseOnly`: `krea_multiphase` stays applicable while `hires_fix`
/// and `inert_phase_split` are refused with typed inapplicability codes.
#[test]
fn krea_2_raw_advertises_multiphase_only_feature_applicability() {
    use candle_gen::gen_core::{FeatureInapplicabilityCode, RenderPlanScope};

    let registry = super::provider_registry().unwrap();
    let raw_record = registry
        .route_record("krea_2_raw")
        .expect("krea_2_raw must be registered via RouteRecord");
    assert_eq!(
        raw_record.bindings.render_plan_scope,
        RenderPlanScope::MultiphaseOnly
    );

    let raw_desc = registry
        .generator_descriptor("krea_2_raw")
        .expect("krea_2_raw descriptor");
    let raw_features = registry.generator_feature_applicability(raw_desc);
    assert!(
        raw_features["krea_multiphase"].applicable,
        "krea_2_raw must advertise krea_multiphase as applicable: {:?}",
        raw_features["krea_multiphase"]
    );
    assert!(
        !raw_features["hires_fix"].applicable,
        "krea_2_raw must refuse hires_fix (compile_raw_render_plan rejects Reference with phases and returns Ok(None) without phases)"
    );
    assert!(
        raw_features["hires_fix"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingProducedReferenceSupport),
        "expected MissingProducedReferenceSupport for krea_2_raw hires_fix, got {:?}",
        raw_features["hires_fix"].reasons
    );
    assert!(
        !raw_features["inert_phase_split"].applicable,
        "krea_2_raw must refuse inert_phase_split"
    );
    assert!(
        raw_features["inert_phase_split"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingPackedImageTrajectory),
        "expected MissingPackedImageTrajectory for krea_2_raw inert_phase_split, got {:?}",
        raw_features["inert_phase_split"].reasons
    );

    let turbo_record = registry
        .route_record("krea_2_turbo")
        .expect("krea_2_turbo must be registered via RouteRecord");
    assert_eq!(
        turbo_record.bindings.render_plan_scope,
        RenderPlanScope::SingleAndMultiPass
    );
    let turbo_desc = registry
        .generator_descriptor("krea_2_turbo")
        .expect("krea_2_turbo descriptor");
    let turbo_features = registry.generator_feature_applicability(turbo_desc);
    assert!(turbo_features["hires_fix"].applicable);
    assert!(turbo_features["inert_phase_split"].applicable);
    assert!(!turbo_features["krea_multiphase"].applicable);
}

/// Machine-readable bespoke memory waivers remain well-formed, point to existing crate files,
/// and stay absent from the ordinary generator and memory-strategy registries.
#[test]
fn bespoke_memory_route_waivers_are_valid() {
    use std::collections::BTreeSet;
    use std::path::Path;

    let waivers = super::BESPOKE_MEMORY_ROUTE_WAIVERS;
    assert!(
        waivers.is_empty(),
        "expected zero bespoke waivers after SW-6982 registered pulid_flux and instantid"
    );
    let waived_crates: BTreeSet<_> = waivers.iter().map(|w| w.crate_name).collect();
    assert_eq!(
        waived_crates.len(),
        waivers.len(),
        "the waiver table must not repeat a crate"
    );

    let registry = super::memory_contract_surface_registry().unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(4)
        .expect("candle-gen-catalog sits four levels below the workspace root");
    for waiver in waivers {
        assert!(
            super::BESPOKE_UTILITY_CRATES.contains(&waiver.crate_name),
            "waived crate {:?} is not a declared bespoke utility crate",
            waiver.crate_name
        );
        assert_eq!(waiver.owner, format!("candle-gen-{}", waiver.crate_name));
        assert!(
            !waiver.provider_id.trim().is_empty() && !waiver.reason.trim().is_empty(),
            "waiver {:?} must name a route and a reason",
            waiver.crate_name
        );
        for path in [waiver.contract_path, waiver.verification_path] {
            let expected_prefix = format!("crates/media/candle-gen/{}/src/", waiver.owner);
            assert!(
                path.starts_with(&expected_prefix),
                "waiver {:?} cites {path:?}, outside its owning crate",
                waiver.crate_name
            );
            assert!(
                repo_root.join(path).is_file(),
                "waiver {:?} cites missing file {path:?}",
                waiver.crate_name
            );
        }
        assert!(
            registry.generators().all(|registration| {
                let id = (registration.descriptor)().id;
                id != waiver.provider_id && id != waiver.crate_name
            }),
            "waived route {:?} has a generator registration after all",
            waiver.provider_id
        );
        assert!(
            registry
                .memory_strategy_registrations()
                .all(|registration| registration.provider_id != waiver.provider_id),
            "waived route {:?} has a memory-strategy registration after all",
            waiver.provider_id
        );
    }
}

/// Every catalog provider whose registration surface (`register_providers`, `register_memory_*`,
/// or `RouteRecord` / `RouteBindings` / `ProviderRegistryBuilder` helpers across `src/**/*.rs`)
/// gates registration on `feature = "cuda"` must receive that feature from `candle-gen-catalog`'s
/// `cuda` feature.
#[test]
fn cuda_feature_forwarding_covers_every_cuda_gated_catalog_registration() {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    fn skip_string_or_char(bytes: &[u8], i: usize) -> Option<usize> {
        match bytes[i] {
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() {
                    if bytes[j] == b'\\' {
                        j += 2;
                        continue;
                    }
                    if bytes[j] == b'"' {
                        return Some(j + 1);
                    }
                    j += 1;
                }
                Some(bytes.len())
            }
            b'\'' => {
                // Distinguish char literals (`'{'`, `'\''`, `'\n'`) from lifetimes (`'a`, `'static`).
                if i + 2 < bytes.len() && bytes[i + 1] == b'\\' {
                    let mut j = i + 3;
                    while j < bytes.len() && bytes[j] != b'\'' {
                        j += 1;
                    }
                    if j < bytes.len() {
                        return Some(j + 1);
                    }
                } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                    return Some(i + 3);
                }
                None
            }
            _ => None,
        }
    }

    fn find_matching_delim(src: &str, open_idx: usize, open: u8, close: u8) -> Option<usize> {
        let bytes = src.as_bytes();
        let mut depth = 1usize;
        let mut i = open_idx + 1;
        while i < bytes.len() {
            if let Some(next) = skip_string_or_char(bytes, i) {
                i = next;
                continue;
            }
            if bytes[i] == open {
                depth += 1;
            } else if bytes[i] == close {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    fn function_body<'a>(source: &'a str, function: &str) -> &'a str {
        let start = source
            .find(function)
            .unwrap_or_else(|| panic!("missing {function:?}"));
        let rest = &source[start..];
        let open = rest
            .find('{')
            .unwrap_or_else(|| panic!("{function:?} has no body"));
        let close = find_matching_delim(rest, open, b'{', b'}')
            .unwrap_or_else(|| panic!("{function:?} has an unterminated body"));
        &rest[open + 1..close]
    }

    fn strip_line_comments(src: &str) -> String {
        src.lines()
            .map(|line| {
                let bytes = line.as_bytes();
                let mut i = 0;
                while i + 1 < bytes.len() {
                    if let Some(next) = skip_string_or_char(bytes, i) {
                        i = next;
                        continue;
                    }
                    if bytes[i] == b'/' && bytes[i + 1] == b'/' {
                        return &line[..i];
                    }
                    i += 1;
                }
                line
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn is_test_only_cfg(inner: &str) -> bool {
        let compact: String = inner.chars().filter(|c| !c.is_whitespace()).collect();
        compact == "test"
            || (compact.starts_with("all(")
                && !compact.contains("any(")
                && (compact.contains("(test,")
                    || compact.contains(",test,")
                    || compact.contains(",test)")))
    }

    /// Strip `#[cfg(test)]` / `#[cfg(all(test, ...))]` modules and items while preserving
    /// production `#[cfg(any(feature = "cuda", test))]` blocks.
    fn strip_cfg_test_only_items(src: &str) -> String {
        let bytes = src.as_bytes();
        let mut out = String::with_capacity(src.len());
        let mut i = 0;
        while i < bytes.len() {
            if let Some(next) = skip_string_or_char(bytes, i) {
                out.push_str(&src[i..next]);
                i = next;
                continue;
            }
            if src[i..].starts_with("#[cfg(") {
                let paren_open = i + "#[cfg".len();
                if let Some(paren_close) = find_matching_delim(src, paren_open, b'(', b')') {
                    let inner = &src[paren_open + 1..paren_close];
                    if is_test_only_cfg(inner) {
                        let mut j = paren_close + 1;
                        if j < bytes.len() && bytes[j] == b']' {
                            j += 1;
                        }
                        // Advance past chained attributes (`#[...]`) to the gated item's `;` or `{...}`.
                        while j < bytes.len() {
                            if let Some(next) = skip_string_or_char(bytes, j) {
                                j = next;
                                continue;
                            }
                            if bytes[j] == b'#' && j + 1 < bytes.len() && bytes[j + 1] == b'[' {
                                if let Some(attr_close) =
                                    find_matching_delim(src, j + 1, b'[', b']')
                                {
                                    j = attr_close + 1;
                                    continue;
                                }
                            }
                            if bytes[j] == b';' {
                                j += 1;
                                break;
                            }
                            if bytes[j] == b'{' {
                                j = find_matching_delim(src, j, b'{', b'}')
                                    .map_or(bytes.len(), |c| c + 1);
                                break;
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                }
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    fn has_cuda_cfg(body: &str) -> bool {
        let mut rest = body;
        while let Some(offset) = rest.find("#[cfg(") {
            let paren_open = offset + "#[cfg".len();
            let Some(paren_close) = find_matching_delim(rest, paren_open, b'(', b')') else {
                break;
            };
            let inner = &rest[paren_open + 1..paren_close];
            if inner.contains("feature") && inner.contains("\"cuda\"") {
                return true;
            }
            rest = &rest[paren_close + 1..];
        }
        false
    }

    fn collect_non_test_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().unwrap().to_string_lossy();
            if path.is_dir() {
                if name == "tests" {
                    continue;
                }
                collect_non_test_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && name != "tests.rs"
                && !name.ends_with("_tests.rs")
            {
                out.push(path);
            }
        }
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_'
    }

    /// True if any route/provider registration function in `src` contains a CUDA `#[cfg(...)]`.
    fn file_has_cuda_gated_registration(src: &str) -> bool {
        let bytes = src.as_bytes();
        let mut i = 0;
        while i + 3 < bytes.len() {
            if let Some(next) = skip_string_or_char(bytes, i) {
                i = next;
                continue;
            }
            let at_fn = bytes[i] == b'f'
                && bytes[i + 1] == b'n'
                && bytes[i + 2].is_ascii_whitespace()
                && (i == 0 || !is_ident_byte(bytes[i - 1]));
            if !at_fn {
                i += 1;
                continue;
            }
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < bytes.len() && is_ident_byte(bytes[j]) {
                j += 1;
            }
            let fn_name = &src[name_start..j];
            if fn_name.is_empty() {
                i += 2;
                continue;
            }
            // Skip optional generics `<...>` and locate parameter list `(...)`.
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'<' {
                if let Some(close_gen) = find_matching_delim(src, j, b'<', b'>') {
                    j = close_gen + 1;
                }
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= bytes.len() || bytes[j] != b'(' {
                i = j;
                continue;
            }
            let params_start = j;
            let Some(params_close) = find_matching_delim(src, params_start, b'(', b')') else {
                break;
            };
            // Scan return type + optional where clause up to `{` or `;`.
            let mut k = params_close + 1;
            let mut body_open = None;
            while k < bytes.len() {
                if let Some(next) = skip_string_or_char(bytes, k) {
                    k = next;
                    continue;
                }
                if bytes[k] == b';' {
                    break;
                }
                if bytes[k] == b'{' {
                    body_open = Some(k);
                    break;
                }
                k += 1;
            }
            let Some(open) = body_open else {
                i = k + 1;
                continue;
            };
            let Some(close) = find_matching_delim(src, open, b'{', b'}') else {
                break;
            };
            let sig = &src[params_start..open];
            let is_registration_fn = fn_name == "register_providers"
                || fn_name.starts_with("register_memory_")
                || sig.contains("RouteRecord")
                || sig.contains("RouteBindings")
                || sig.contains("ProviderRegistryBuilder");
            if is_registration_fn && has_cuda_cfg(&src[open + 1..close]) {
                return true;
            }
            i = open + 1;
        }
        false
    }

    let candle_gen_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("candle-gen-catalog sits under crates/media/candle-gen");
    let catalog_lib = strip_line_comments(
        &std::fs::read_to_string(candle_gen_root.join("candle-gen-catalog/src/lib.rs")).unwrap(),
    );
    let register_providers_body = function_body(&catalog_lib, "pub fn register_providers");
    assert!(
        register_providers_body.contains("register_providers_with_flux3_mode("),
        "register_providers must delegate to the shared register_providers_with_flux3_mode spine"
    );
    let cuda_descriptor_wrapper_body =
        function_body(&catalog_lib, "pub fn cuda_descriptor_provider_registry");
    assert!(
        cuda_descriptor_wrapper_body.contains("register_cuda_descriptor_providers("),
        "cuda_descriptor_provider_registry must delegate to register_cuda_descriptor_providers"
    );
    let cuda_descriptor_body =
        function_body(&catalog_lib, "pub fn register_cuda_descriptor_providers");
    assert!(
        cuda_descriptor_body.contains("register_providers_with_flux3_mode("),
        "register_cuda_descriptor_providers must delegate to the shared register_providers_with_flux3_mode spine"
    );
    let catalog_registration = function_body(&catalog_lib, "fn register_providers_with_flux3_mode");
    let contract_surface_registration =
        function_body(&catalog_lib, "pub fn memory_contract_surface_registry");

    let mut cuda_gated = BTreeSet::new();
    let mut surface_registered = BTreeSet::new();
    let mut cuda_descriptor_surface_registered = BTreeSet::new();
    let mut cuda_behavior_crates = BTreeSet::new();
    let mut crate_dirs: Vec<_> = std::fs::read_dir(candle_gen_root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("src/lib.rs").is_file())
        .collect();
    crate_dirs.sort();
    for crate_dir in crate_dirs {
        let dir = crate_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        if dir == "candle-gen-catalog" {
            continue;
        }
        let crate_ident = dir.replace('-', "_");
        let provider_call = format!("{crate_ident}::register_providers(");
        if !catalog_registration.contains(&provider_call) {
            continue;
        }
        let surface_call = format!("{crate_ident}::register_memory_contract_surfaces(");
        let cuda_descriptor_provider_call =
            format!("{crate_ident}::register_cuda_descriptor_providers(");
        if contract_surface_registration.contains(&surface_call) {
            surface_registered.insert(dir.clone());
        }
        if cuda_descriptor_body.contains(&surface_call)
            || catalog_registration.contains(&cuda_descriptor_provider_call)
        {
            cuda_descriptor_surface_registered.insert(dir.clone());
        }
        let mut rs_files = Vec::new();
        collect_non_test_rs_files(&crate_dir.join("src"), &mut rs_files);
        let stripped_sources: Vec<String> = rs_files
            .iter()
            .map(|path| {
                let raw = std::fs::read_to_string(path).unwrap();
                strip_cfg_test_only_items(&strip_line_comments(&raw))
            })
            .collect();
        let has_cuda_gate = stripped_sources
            .iter()
            .any(|stripped| file_has_cuda_gated_registration(stripped));
        if has_cuda_gate {
            cuda_gated.insert(dir.clone());
            let with_behavior_calls: usize = stripped_sources
                .iter()
                .map(|s| s.matches(".with_memory_behavior_registration(").count())
                .sum();
            let surface_behavior_calls: usize = stripped_sources
                .iter()
                .map(|s| s.matches(".register_memory_behavior(").count())
                .sum();
            let with_execution_calls: usize = stripped_sources
                .iter()
                .map(|s| s.matches(".with_memory_execution_registration(").count())
                .sum();
            let surface_execution_calls: usize = stripped_sources
                .iter()
                .map(|s| s.matches(".register_memory_execution(").count())
                .sum();
            if with_behavior_calls > 0 {
                cuda_behavior_crates.insert(dir.clone());
                assert!(
                    surface_behavior_calls >= with_behavior_calls,
                    "{dir} registers {with_behavior_calls} CUDA memory behavior(s) via \
                     .with_memory_behavior_registration(...) but only {surface_behavior_calls} via \
                     .register_memory_behavior(...) in non-test sources; hosted candle-cuda export \
                     would diverge from live runtime-cuda on memory.has_memory_behavior"
                );
                assert_eq!(
                    with_execution_calls, with_behavior_calls,
                    "{dir} registers {with_behavior_calls} CUDA memory behavior(s) via \
                     .with_memory_behavior_registration(...) but {with_execution_calls} via \
                     .with_memory_execution_registration(...)"
                );
                assert!(
                    surface_execution_calls >= with_execution_calls,
                    "{dir} registers {with_execution_calls} CUDA memory execution(s) via \
                     .with_memory_execution_registration(...) but only {surface_execution_calls} via \
                     .register_memory_execution(...) in non-test sources; hosted candle-cuda export \
                     would diverge from live runtime-cuda on memory_execution"
                );
            }
        }
    }

    let expected_cuda_gated: BTreeSet<String> = [
        "candle-gen-bernini",
        "candle-gen-flux",
        "candle-gen-flux2",
        "candle-gen-krea",
        "candle-gen-ltx",
        "candle-gen-minimax-h3",
        "candle-gen-pulid",
        "candle-gen-qwen-image",
        "candle-gen-scail2",
        "candle-gen-wan",
        "candle-gen-z-image",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert!(
        !cuda_gated.is_empty() && expected_cuda_gated.is_subset(&cuda_gated),
        "expected CUDA-gated catalog providers to cover all {expected_cuda_gated:?}, got {cuda_gated:?}"
    );
    assert!(
        !surface_registered.is_empty() && surface_registered.is_subset(&cuda_gated),
        "every crate in memory_contract_surface_registry ({surface_registered:?}) must be detected as CUDA-gated ({cuda_gated:?})"
    );
    assert_eq!(
        cuda_descriptor_surface_registered, cuda_gated,
        "cuda_descriptor_provider_registry must invoke register_memory_contract_surfaces for every CUDA-gated crate"
    );
    assert!(
        cuda_behavior_crates.len() >= 11,
        "expected at least 11 CUDA-gated crates with memory behaviors, got {cuda_behavior_crates:?}"
    );

    // Runtime parity check: cuda_descriptor_provider_registry() must register MemoryBehaviorRegistration
    // for every route in the 11 CUDA-gated behavior-bearing crates (all 20 generator routes across
    // flux, flux2, krea, lens, mage, qwen-image, z-image plus bernini, ltx, minimax-h3, wan, and
    // the 3 composed edit/control routes).
    let cuda_descriptor_registry = super::cuda_descriptor_provider_registry()
        .expect("cuda_descriptor_provider_registry must compose cleanly");
    let registered_behaviors: BTreeSet<&str> = cuda_descriptor_registry
        .memory_behavior_registrations()
        .map(|b| b.provider_id)
        .collect();
    let registered_executions: BTreeSet<&str> = cuda_descriptor_registry
        .memory_execution_registrations()
        .map(|e| e.provider_id)
        .collect();
    assert_eq!(
        registered_executions, registered_behaviors,
        "cuda_descriptor_provider_registry() memory_execution_registrations must match memory_behavior_registrations"
    );
    let provider_registry =
        super::provider_registry().expect("provider_registry must compose cleanly");
    let provider_behaviors: BTreeSet<&str> = provider_registry
        .memory_behavior_registrations()
        .map(|b| b.provider_id)
        .collect();
    let provider_executions: BTreeSet<&str> = provider_registry
        .memory_execution_registrations()
        .map(|e| e.provider_id)
        .collect();
    assert_eq!(
        provider_executions, provider_behaviors,
        "provider_registry() memory_execution_registrations must match memory_behavior_registrations"
    );
    for expected_behavior_id in [
        "flux1_schnell",
        "flux1_dev",
        "flux2_dev",
        "flux2_klein_9b",
        "flux3_klein",
        "flux3_klein_base",
        "krea_2_turbo",
        "krea_2_raw",
        "krea_2_edit",
        "krea_2_turbo_edit",
        "krea_2_turbo_control",
        "qwen_image",
        "qwen_image_edit",
        "z_image",
        "z_image_turbo",
        "z_image_control",
        "z_image_turbo_control",
        "bernini",
        "bernini_renderer",
        "ltx_2_3_distilled",
        "ltx_2_5_distilled",
        "minimax_h3",
        "minimax_h3_image",
        "pulid_flux",
        "wan2_2_ti2v_5b",
        "wan2_2_t2v_14b",
        "wan2_2_i2v_14b",
    ] {
        assert!(
            registered_behaviors.contains(expected_behavior_id),
            "cuda_descriptor_provider_registry() is missing MemoryBehaviorRegistration for `{expected_behavior_id}`"
        );
        assert!(
            registered_executions.contains(expected_behavior_id),
            "cuda_descriptor_provider_registry() is missing MemoryExecutionRegistration for `{expected_behavior_id}`"
        );
    }

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(4)
        .expect("candle-gen-catalog sits four levels below the workspace root");
    let output = std::process::Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--no-deps",
            "--offline",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(workspace_root.join("Cargo.toml"))
        .output()
        .expect("cargo metadata");
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let features = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|package| package["name"] == "candle-gen-catalog")
        .unwrap()["features"]
        .as_object()
        .unwrap();
    let feature_members = |feature: &str| {
        features[feature]
            .as_array()
            .unwrap()
            .iter()
            .map(|member| member.as_str().unwrap())
            .collect::<BTreeSet<_>>()
    };

    let cuda_forwarded = feature_members("cuda");
    for provider in &cuda_gated {
        let forwarding = format!("{provider}/cuda");
        assert!(
            cuda_forwarded.contains(forwarding.as_str()),
            "{provider} has a CUDA-gated route/provider registration branch, so candle-gen-catalog's \
             cuda feature must forward {forwarding:?}"
        );
    }
    assert!(
        feature_members("metal").contains("candle-gen-minimax-h3/metal"),
        "candle-gen-catalog's metal feature must forward candle-gen-minimax-h3/metal"
    );
}

/// 100% of active Candle `RouteRecord`s in both `provider_registry()` and
/// `cuda_descriptor_provider_registry()` attach a declarative [`WeightPlan`] (`SW-6993`,
/// `REG-1`, `WGT-1`) that validates cleanly and passes `route_record_conformance_errors`.
#[test]
fn candle_catalog_routes_attach_valid_declarative_weight_plans() {
    for (label, registry) in [
        ("provider_registry", super::provider_registry().unwrap()),
        (
            "cuda_descriptor_provider_registry",
            super::cuda_descriptor_provider_registry().unwrap(),
        ),
    ] {
        let conformance_errors = registry.route_conformance_errors();
        assert!(
            conformance_errors.is_empty(),
            "{label} route_record_conformance_errors not empty: {conformance_errors:#?}"
        );
        let mut missing = Vec::new();
        for route in registry.route_records() {
            match route.structure.weight_plan.plan.as_ref() {
                Some(plan) => {
                    plan.validate_definition().unwrap_or_else(|e| {
                        panic!(
                            "{label} route `{}` weight plan invalid: {e}",
                            route.route_id
                        )
                    });
                    candle_gen::gen_core::verify_route_conformance(route).unwrap_or_else(|e| {
                        panic!(
                            "{label} route `{}` failed route conformance: {e}",
                            route.route_id
                        )
                    });
                }
                None => missing.push(route.route_id),
            }
        }
        assert!(
            missing.is_empty(),
            "{label} has Candle routes without declarative WeightPlan: {missing:?}"
        );
    }
}

/// SW-6994 (`WGT-3`, `REG-1`, AC1): 100% of adapter-capable Candle routes attach valid
/// [`CanonicalAdapterRouting`] metadata, preserve dense `FusedMerge` defaults (AP13 class (a)),
/// switch residual-capable routes to `ForwardResidual` ONLY on explicit runtime-scale requests,
/// and structurally refuse runtime scales on merge-only routes with typed `DEC-13` errors.
#[test]
fn sw6994_candle_catalog_adapter_routing_conformance_and_policy_enforcement() {
    use candle_gen::gen_core::{
        resolve_adapter_install_policy, AdapterInstallPolicy, AdapterInstallRequest, AdapterKind,
        AdapterRoutingError, AdapterSpec, AdapterWeightKind, InstallPolicySwitch,
    };

    let default_specs = [AdapterSpec::new(
        "style.safetensors".into(),
        1.0,
        AdapterKind::Lora,
    )];
    let phase_specs = [
        AdapterSpec::new("phase.safetensors".into(), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]),
    ];
    for (label, registry) in [
        ("provider_registry", super::provider_registry().unwrap()),
        (
            "cuda_descriptor_provider_registry",
            super::cuda_descriptor_provider_registry().unwrap(),
        ),
    ] {
        let mut missing_routing = Vec::new();
        let mut merge_only_checked = 0usize;
        let mut residual_switch_checked = 0usize;
        for route in registry.route_records() {
            let adapters = &route.structure.adapters;
            let supports_adapters = adapters.supports_lora || adapters.supports_lokr;
            if !supports_adapters {
                assert!(
                    adapters.routing.is_none(),
                    "{label}: non-adapter Candle route `{}` must not declare adapter routing",
                    route.route_id
                );
                continue;
            }
            let Some(routing) = adapters.routing.as_ref() else {
                missing_routing.push(route.route_id);
                continue;
            };
            routing.validate().unwrap_or_else(|err| {
                panic!(
                    "{label}: Candle route `{}` routing `{}` invalid: {err}",
                    route.route_id, routing.routing_id
                )
            });

            let default_req = AdapterInstallRequest::from_specs(
                route.route_id,
                &default_specs,
                &[AdapterWeightKind::Lora],
                false,
            );
            let default_plan = resolve_adapter_install_policy(adapters, &default_req)
                .unwrap_or_else(|err| {
                    panic!(
                        "{label}: Candle route `{}` default policy failed: {err}",
                        route.route_id
                    )
                });
            assert_eq!(default_plan.effective_policy, adapters.install_policy);
            assert_eq!(
                default_plan.policy_switch,
                InstallPolicySwitch::PreservedRouteDefault
            );

            let phase_req = AdapterInstallRequest::from_specs(
                route.route_id,
                &phase_specs,
                &[AdapterWeightKind::Lora],
                true,
            );
            match (adapters.install_policy, routing.supports_residual_switch) {
                (AdapterInstallPolicy::FusedMerge, false) => {
                    let err = resolve_adapter_install_policy(adapters, &phase_req).unwrap_err();
                    assert!(
                        matches!(
                            err,
                            AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute { .. }
                        ),
                        "{label}: merge-only route `{}` must refuse runtime scales structurally, got {err:?}",
                        route.route_id
                    );
                    merge_only_checked += 1;
                }
                (AdapterInstallPolicy::FusedMerge, true) => {
                    let plan = resolve_adapter_install_policy(adapters, &phase_req)
                        .unwrap_or_else(|err| {
                            panic!(
                                "{label}: residual-capable route `{}` must switch on runtime scales: {err}",
                                route.route_id
                            )
                        });
                    assert_eq!(plan.effective_policy, AdapterInstallPolicy::ForwardResidual);
                    assert_eq!(
                        plan.policy_switch,
                        InstallPolicySwitch::SwitchedToResidualForRuntimeScales
                    );
                    residual_switch_checked += 1;
                }
                (AdapterInstallPolicy::ForwardResidual, _) => {
                    let plan = resolve_adapter_install_policy(adapters, &phase_req)
                        .unwrap_or_else(|err| {
                            panic!(
                                "{label}: ForwardResidual route `{}` must allow runtime scales: {err}",
                                route.route_id
                            )
                        });
                    assert_eq!(plan.effective_policy, AdapterInstallPolicy::ForwardResidual);
                    assert_eq!(
                        plan.policy_switch,
                        InstallPolicySwitch::PreservedRouteDefault
                    );
                }
                _ => {}
            }
        }
        assert!(
            missing_routing.is_empty(),
            "{label}: Candle routes missing CanonicalAdapterRouting: {missing_routing:?}"
        );
        assert!(
            merge_only_checked >= 2,
            "{label}: expected merge-only routes (sdxl/sd3/kolors) to be verified, got {merge_only_checked}"
        );
        assert!(
            residual_switch_checked >= 3,
            "{label}: expected residual-switchable FusedMerge routes to be verified, got {residual_switch_checked}"
        );
    }
}

#[test]
fn slice_a_exemplar_routes_derive_memory_contracts_without_legacy_fixtures() {
    let registry = super::memory_contract_surface_registry().unwrap();
    for id in [
        "flux1_schnell",
        "flux1_dev",
        "minimax_h3",
        "minimax_h3_image",
    ] {
        assert!(
            registry
                .route_record(id)
                .is_some_and(|route| route.structure.memory_contract.is_some()),
            "expected Candle exemplar route '{id}' to declare structure.memory_contract"
        );
    }
}

#[test]
fn slice_c_migrated_routes_derive_memory_contracts_without_legacy_fixtures() {
    use std::collections::BTreeSet;

    let migrated_routes = [
        // Resident-only routes
        "chroma1_hd",
        "chroma1_base",
        "chroma1_flash",
        "kolors",
        "sdxl",
        "sd3_5_large",
        "sd3_5_large_turbo",
        "sd3_5_medium",
        "sana_1600m",
        "sana_sprint_1600m",
        "supra2_img",
        // Optimized & custom routes migrated in Slices A, C, and D
        "anima_base",
        "anima_aesthetic",
        "anima_turbo",
        "bernini_renderer",
        "bernini",
        "flux1_schnell",
        "flux1_dev",
        "flux2_klein_9b",
        "flux2_dev",
        "flux3_klein",
        "flux3_klein_base",
        "ideogram_4",
        "ideogram_4_turbo",
        "iris_3b",
        "iris_3b_depth",
        "iris_3b_restore",
        "krea_2_raw",
        "krea_2_edit",
        "krea_2_turbo",
        "krea_2_turbo_edit",
        "krea_2_turbo_control",
        "ltx_2_3_distilled",
        "ltx_2_5_distilled",
        "minimax_h3",
        "minimax_h3_image",
        "moss_image_base",
        "moss_image_sft",
        "pulid_flux",
        "qwen_image",
        "qwen_image_edit",
        "qwen_image_2_1",
        "qwen_image_2_1_turbo",
        "scail2_14b",
        "sensenova_u1_8b",
        "sensenova_u1_8b_fast",
        "svd_xt",
        "wan2_2_t2v_14b",
        "wan2_2_i2v_14b",
        "wan2_2_ti2v_5b",
        "z_image",
        "z_image_turbo",
        "z_image_control",
        "z_image_turbo_control",
    ];
    let non_standalone_sub_routes = [
        "flux2_dev_edit",
        "flux2_klein_9b_edit",
        "flux2_dev_control",
        "kolors_ip_adapter",
        "kolors_control",
        "qwen_image_edit_2509",
        "qwen_image_edit_2511",
        "qwen_image_edit_2511_lightning",
        "qwen_image_control",
        "sdxl_edit",
        "sdxl_detail",
        "sdxl_control",
        "sdxl_ip_adapter",
    ];

    for (label, registry) in [
        (
            "memory_contract_surface_registry",
            super::memory_contract_surface_registry().unwrap(),
        ),
        (
            "cuda_descriptor_provider_registry",
            super::cuda_descriptor_provider_registry().unwrap(),
        ),
    ] {
        for id in migrated_routes {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "{label}: expected migrated route '{id}' to declare structure.memory_contract"
            );
        }
        let all_registered: BTreeSet<&str> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        for id in all_registered {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "{label}: every registered memory strategy '{id}' must declare structure.memory_contract"
            );
        }

        for id in non_standalone_sub_routes {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_none()),
                "{label}: expected alias/sub-route '{id}' to clear structure.memory_contract"
            );
        }
    }
}
