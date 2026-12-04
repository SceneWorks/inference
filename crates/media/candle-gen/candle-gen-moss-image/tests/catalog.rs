//! Public weights-free catalog checks.
#[test]
fn registers_both_native_routes() {
    let r = candle_gen_moss_image::register_providers(
        candle_gen::gen_core::ProviderRegistryBuilder::new(),
    )
    .build()
    .unwrap();
    assert!(r.descriptor_conformance_errors().is_empty());
    let ids: Vec<_> = r.generators().map(|r| (r.descriptor)().id).collect();
    assert_eq!(ids, vec!["moss_image_base", "moss_image_sft"]);
}

#[test]
fn checkpoint_import_reuses_the_existing_base_loader() {
    use candle_gen::gen_core::{
        ImportedModelOperation, ImportedModelSource, LoadSpec, WeightsSource,
    };
    let registry = candle_gen_moss_image::register_providers(
        candle_gen::gen_core::ProviderRegistryBuilder::new(),
    )
    .build()
    .unwrap();
    let descriptor = registry
        .imported_model_descriptor(
            "moss-image",
            ImportedModelSource::TransformerFile,
            ImportedModelOperation::Generate,
        )
        .unwrap();
    assert_eq!(descriptor.id, "moss_image_base");
    assert!(!descriptor.capabilities.supports_lora && !descriptor.capabilities.supports_lokr);
    let spec = LoadSpec::new(WeightsSource::Dir("unused-snapshot".into()));
    let error = registry
        .load_imported(
            "moss-image",
            ImportedModelSource::TransformerFile,
            ImportedModelOperation::Generate,
            &spec,
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("missing imported"));
}

#[test]
fn checkpoint_import_reaches_sft_only_when_named() {
    use candle_gen::gen_core::{
        ImportedModelOperation, ImportedModelSource, LoadSpec, WeightsSource,
    };
    let registry = candle_gen_moss_image::register_providers(
        candle_gen::gen_core::ProviderRegistryBuilder::new(),
    )
    .build()
    .unwrap();
    let descriptor = |id| {
        registry.imported_model_descriptor_as(
            "moss-image",
            ImportedModelSource::TransformerFile,
            ImportedModelOperation::Generate,
            id,
        )
    };
    assert_eq!(descriptor(None).unwrap().id, "moss_image_base");
    let sft = descriptor(Some("moss_image_sft")).unwrap();
    assert_eq!(sft.id, "moss_image_sft");
    assert!(sft.capabilities.samplers.contains(&"er_sde"));
    assert!(!sft.capabilities.supports_lora && !sft.capabilities.supports_lokr);
    assert!(descriptor(Some("krea_2_raw")).is_none());
    // The SFT provider owns its companions, so it reaches source preparation from one snapshot.
    let spec = LoadSpec::new(WeightsSource::Dir("missing-snapshot".into()))
        .with_checkpoint_component(
            "transformer",
            WeightsSource::File("caller-owned.safetensors".into()),
        );
    let error = registry
        .load_imported_as(
            "moss-image",
            ImportedModelSource::TransformerFile,
            ImportedModelOperation::Generate,
            Some("moss_image_sft"),
            &spec,
        )
        .err()
        .unwrap()
        .to_string();
    assert!(!error.contains("moss-shared-snapshot"), "{error}");
}

#[test]
fn imported_transformer_runs_the_unmerged_modes_and_refuses_the_fp32_ones() {
    use candle_gen::gen_core::{LoadSpec, WeightsSource};
    use gen_core_moss_image::moss_image::{
        MossDmdPrecision, MossImageAcceleration as Mode, MossImageVariant,
    };
    let spec = LoadSpec::new(WeightsSource::Dir("unused-snapshot".into()))
        .with_checkpoint_component(
            "transformer",
            WeightsSource::File("caller-owned.safetensors".into()),
        );
    let error = |variant, mode| {
        candle_gen_moss_image::memory_strategy::selected_asset_facts(variant, &spec, mode)
            .err()
            .unwrap()
            .to_string()
    };
    for mode in [
        Mode::Dmd(MossDmdPrecision::FullFp32),
        Mode::Turbo4Fp32,
        Mode::Turbo8Fp32,
    ] {
        let error = error(MossImageVariant::Sft, mode);
        assert!(
            error.contains("cannot run an FP32 acceleration mode"),
            "{error}"
        );
    }
    for mode in [
        Mode::Turbo4Bf16,
        Mode::Turbo8Bf16,
        Mode::Dmd(MossDmdPrecision::UnmergedBf16),
    ] {
        // Past the import gate: the next thing missing is the mode's own low-rank component.
        let sft = error(MossImageVariant::Sft, mode);
        assert!(sft.contains("closure missing"), "{sft}");
    }
}
