/// Complements the real header/packing math tests: a stock literal at the render call site
/// must not survive merely because a helper can express the selected geometry.
#[test]
fn render_wires_selected_patch_and_actual_reference_channels_before_conditioning() {
    // `model.rs` up to its test module, plus the production submodules it was split into
    // (sc-27342).
    let src = [
        include_str!("../model.rs")
            .split("\n#[cfg(test)]\n")
            .next()
            .unwrap(),
        include_str!("descriptor.rs"),
        include_str!("generate.rs"),
        include_str!("load.rs"),
        include_str!("prompt.rs"),
        include_str!("ref2va.rs"),
        include_str!("request.rs"),
        include_str!("windows.rs"),
    ]
    .concat();
    assert!(
        !src.contains("PATCH_SIZE"),
        "render conditioning cannot use the stock patch constant"
    );
    let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(compact.contains("letcfg=self.task_dit_config(task)?;letpatch=cfg.patch_size;"));
    assert!(compact.contains("letpatch=self.task_dit_config(task)?.patch_size;"));
    // SW-6060: the composed body encodes every anchor and native reference through one visual
    // encoder closure, at the selected patch.
    assert_eq!(
        compact
            .matches("keyframe_condition_rows(&c,patch,&KeyframeNoise::Seeded,index)")
            .count(),
        1
    );
    // SW-6059: the fl2va keyframes and the composed anchors, references and RefMods build blurred
    // rows exactly when the request carries a step curve, and both renders wrap the DiT in the step
    // curve.
    assert!(compact.contains(
        "build_condition_rows_with_blur(&vae,&pixels,&anchors,patch,&crate::conditioning::KeyframeNoise::Seeded,step_curve.is_some(),)"
    ));
    assert_eq!(
        compact
            .matches("letstep_curve=gen_core_h3::h3_refmod::request_step_curve(req);")
            .count(),
        2
    );
    assert!(compact.contains("letblur=step_curve.is_some();"));
    assert!(compact.contains(
        "letblurred=ifblur{Some(crate::step_curve::blurred_condition_rows(&c,patch,&KeyframeNoise::Seeded,index,)?)}"
    ));
    assert!(compact.contains("refmod_condition_rows_with_blur(refmods,patch,self.dtype,&KeyframeNoise::Seeded,noise_index+normalized.len(),blur,)"));
    assert_eq!(
        compact
            .matches("crate::step_curve::StepCurveVelocity::new(&mutmodel,curve);")
            .count(),
        2
    );
    assert_eq!(
        compact
            .matches("render_latents_with_carry(&mutcurved,")
            .count(),
        2
    );
    assert!(compact.contains("reference_audio_channels.push(t.shape()[0]);"));
    assert!(compact.contains("crate::pipeline::composed_layout(geometry,text_tags,anchors,references,audio_channels,patch,)"));
    assert!(compact.contains("layout:VideoLayout::Composed{text_tags,anchors:anchor_geometries,references:geometries,audio_channels:reference_audio_channels,}"));
    assert_eq!(compact.matches("letcurve=prepared.curve(req)?;").count(), 2);
    assert!(compact.contains("StepCurveVelocity::new(model,conditioning.curve.clone())"));
}

#[test]
fn selected_task_patch_header_is_resolved_without_tensor_payloads() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("tier/transformer");
    let reference = base.with_file_name("transformer_ref");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::create_dir_all(&reference).unwrap();
    let model = generator_at(base.to_str().unwrap());
    let stock = r#"{"num_attention_heads":56,"attention_head_dim":128,"hidden_size":5376,"num_layers":50,"num_refiner_layers":2,"ffn_dim":14336,"in_channels":24,"audio_in_channels":32,"patch_size":[1,2,2],"text_dim":5120,"freq_dim":256,"time_embed_hidden_dim":5376,"time_embed_dim":2688,"rope_freq_dim":16,"rope_theta":10000.0,"norm_eps":0.00001,"qk_norm_eps":0.00001,"final_norm_eps":0.00001}"#;
    std::fs::write(base.join("config.json"), stock).unwrap();
    std::fs::write(
        reference.join("config.json"),
        stock.replace("[1,2,2]", "[1,1,1]"),
    )
    .unwrap();
    // These selected tier directories have no shards: any accidental DiT load fails.
    assert_eq!(
        model
            .task_dit_config(MiniMaxH3Task::T2va)
            .unwrap()
            .patch_size,
        [1, 2, 2]
    );
    assert_eq!(
        model
            .task_dit_config(MiniMaxH3Task::Fl2va)
            .unwrap()
            .patch_size,
        [1, 2, 2]
    );
    assert_eq!(
        model
            .task_dit_config(MiniMaxH3Task::Ref2va)
            .unwrap()
            .patch_size,
        [1, 1, 1]
    );
    std::fs::write(
        base.join("config.json"),
        stock.replace("[1,2,2]", "[1,1,1]"),
    )
    .unwrap();
    assert_eq!(
        model
            .task_dit_config(MiniMaxH3Task::Fl2va)
            .unwrap()
            .patch_size,
        [1, 1, 1]
    );
    std::fs::remove_file(base.join("config.json")).unwrap();
    let error = model
        .task_dit_config(MiniMaxH3Task::T2va)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no task config")
            && error.contains("transformer")
            && error.contains("reimport")
            && error.contains("select a partition"),
        "{error}"
    );
    assert!(
        error.contains(base.join("config.json").to_str().unwrap()),
        "{error}"
    );
    assert_eq!(
        model
            .task_dit_config(MiniMaxH3Task::Ref2va)
            .unwrap()
            .patch_size,
        [1, 1, 1]
    );
}

#[test]
fn malformed_veda_controls_fail_at_native_request_boundary() {
    for enabled in [false, true] {
        for bad in [
            mlx_gen::gen_core::VedaBudget::KeyTiles(0),
            mlx_gen::gen_core::VedaBudget::SparsityPercent(f64::NAN),
            mlx_gen::gen_core::VedaBudget::SparsityPercent(100.0),
        ] {
            let mut request = request(1344, 768);
            request.extensions.h3_mut().veda = Some(mlx_gen::gen_core::VedaRequest {
                enabled,
                generated: bad,
                ..Default::default()
            });
            let error = validate_request(&descriptor().capabilities, &request)
                .unwrap_err()
                .to_string();
            assert!(error.contains("generated: Veda"), "{error}");
        }
        for steps in [4, 8, 50] {
            let mut request = request(1344, 768);
            request.steps = Some(steps);
            request.extensions.h3_mut().veda = Some(mlx_gen::gen_core::VedaRequest {
                enabled,
                full_attention_steps: vec![steps as usize],
                ..Default::default()
            });
            let error = validate_request(&descriptor().capabilities, &request)
                .unwrap_err()
                .to_string();
            assert!(error.contains("zero-based index"), "{error}");
            request
                .extensions
                .h3_mut()
                .veda
                .as_mut()
                .unwrap()
                .full_attention_steps = vec![steps as usize - 1];
            request
                .extensions
                .h3_mut()
                .veda
                .as_mut()
                .unwrap()
                .full_attention_layers = vec![50];
            assert!(validate_request(&descriptor().capabilities, &request)
                .unwrap_err()
                .to_string()
                .contains("full_attention_layers"));
            request
                .extensions
                .h3_mut()
                .veda
                .as_mut()
                .unwrap()
                .full_attention_layers = vec![49];
            validate_request(&descriptor().capabilities, &request).unwrap();
        }
    }
}

use super::*;
use mlx_gen::gen_core::CancelFlag;
use mlx_gen::runtime::{AdapterKind, MoeExpert};

#[test]
fn fl2va_phase_boundaries_preserve_the_actionable_metal_timeout() {
    const TIMEOUT: &str = "[METAL] Command buffer execution failed: Caused GPU Timeout Error \
             (00000002:kIOGPUCommandBufferCallbackErrorTimeout)";

    for phase in [FL2VA_GROUNDED_QWEN3_VL_PHASE, FL2VA_KEYFRAME_VAE_PHASE] {
        let error = in_fl2va_phase::<()>(phase, Err(Error::Msg(TIMEOUT.into())))
            .expect_err("injected Metal timeout must remain a failure")
            .to_string();
        assert!(error.starts_with(phase), "missing FL2VA phase: {error}");
        assert!(
            error.contains("kIOGPUCommandBufferCallbackErrorTimeout"),
            "the original driver classification was hidden: {error}"
        );
    }
}

#[test]
fn fl2va_phase_boundaries_do_not_stringify_typed_request_outcomes() {
    assert_eq!(
        in_fl2va_phase(FL2VA_KEYFRAME_VAE_PHASE, Ok(3.25_f32))
            .expect("a successful phase remains numerically transparent"),
        3.25
    );
    assert!(matches!(
        in_fl2va_phase::<()>(FL2VA_GROUNDED_QWEN3_VL_PHASE, Err(Error::Canceled)),
        Err(Error::Canceled)
    ));
    assert!(matches!(
        in_fl2va_phase::<()>(
            FL2VA_KEYFRAME_VAE_PHASE,
            Err(Error::Unsupported("fixture".into()))
        ),
        Err(Error::Unsupported(message)) if message == "fixture"
    ));
    assert!(matches!(
        in_fl2va_phase::<()>(
            FL2VA_KEYFRAME_VAE_PHASE,
            Err(Error::MissingTensor("fixture.weight".into()))
        ),
        Err(Error::MissingTensor(key)) if key == "fixture.weight"
    ));
}

fn request(width: u32, height: u32) -> GenerationRequest {
    GenerationRequest {
        prompt: "a slow pan across a rainy street at night".into(),
        width,
        height,
        cancel: CancelFlag::default(),
        ..Default::default()
    }
}

/// A generator over a snapshot that does not exist, at an explicit load shape.
///
/// The contract is resolved from a spec carrying **that same shape** rather than being pinned
/// here, because `load` resolves the two from one `LoadSpec` and a fixture that let them
/// disagree would be testing a state the loader cannot produce (sc-18650).
pub(crate) fn generator_with(dit_dir: &str, load_shape: mlx_gen::gen_core::LoadShape) -> MiniMaxH3 {
    let spec =
        LoadSpec::new(WeightsSource::Dir(PathBuf::from("/snap"))).with_load_shape(load_shape);
    MiniMaxH3 {
        fixture: None,
        veda_component: None,
        veda_report: Default::default(),
        descriptor: descriptor(),
        reference_enabled: true,
        root: PathBuf::from("/snap"),
        dit_dir: PathBuf::from(dit_dir),
        text_encoder_dir: PathBuf::from("/snap/text_encoder"),
        dtype: Dtype::Bfloat16,
        adapters: Vec::new(),
        load_shape,
        memory_strategy: crate::memory_strategy::contract_for(&spec).expect("contract"),
        memory_tier: crate::memory_strategy::numeric_tier(&spec),
        load_spec: spec,
    }
}

/// The shape rung 4 is `Implemented` at. NOT `LoadSpec::new`'s default — that is
/// `EagerMaterialization`; a caller must ask for the deferred shape, and the resident-load
/// refusal below constructs the eager twin explicitly.
fn generator_at(dit_dir: &str) -> MiniMaxH3 {
    generator_with(
        dit_dir,
        mlx_gen::gen_core::LoadShape::DeferredMaterialization,
    )
}

/// Write the structurally complete **weights-free** snapshot [`load`] probes for.
///
/// Every path here is stat'd or parsed as JSON by the loader; not one tensor is read. The
/// shards are **sparse** files of the measured component sizes with valid dense headers, so
/// tier detection parses real tensor facts while stat accounting preserves the family's asset
/// facts without materializing the sparse payload. That is what lets the assertions below distinguish the
/// production contract from the zero-footprint weights-free one.
fn weightless_snapshot(root: &Path) {
    for (dir, probe) in [
        (BASE_DIT_PARTITION, "config.json"),
        (REFERENCE_DIT_PARTITION, "config.json"),
        ("text_encoder", "config.json"),
        ("vae", "config.json"),
        ("audio_vae", "config.json"),
        ("tokenizer", "tokenizer.json"),
        ("FL2VA/audio_vae", "config.json"),
        ("FL2VA/audio_vae", "config.yaml"),
        ("FL2VA/audio_vae", "metadata.json"),
    ] {
        let dir = root.join(dir);
        std::fs::create_dir_all(&dir).expect("component dir");
        std::fs::write(dir.join(probe), b"{}").expect("probe document");
    }
    for (component, bytes) in [
        (BASE_DIT_PARTITION, crate::memory_strategy::DIT_BF16_BYTES),
        ("text_encoder", crate::memory_strategy::TEXT_ENCODER_BYTES),
        ("vae", crate::memory_strategy::VIDEO_VAE_BYTES),
        ("audio_vae", crate::memory_strategy::AUDIO_VAE_BYTES),
    ] {
        let mut shard =
            std::fs::File::create(root.join(component).join("model.safetensors")).expect("shard");
        use std::io::Write;
        // Header and both payload intervals cover the exact sparse file, including odd
        // measured lengths. A real BF16 tensor proves dense storage; U8 padding is not a
        // pretend floating parameter and must not alter stat-derived component charges.
        let mut padding = 0_u64;
        let header = loop {
            let header = format!(
                r#"{{"w":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}},"padding":{{"dtype":"U8","shape":[{padding:20}],"data_offsets":[2,{:20}]}}}}"#,
                padding + 2
            );
            let remaining = (bytes)
                .checked_sub(8 + header.len() as u64 + 2)
                .expect("fixture fits header");
            if padding == remaining {
                break header;
            }
            padding = remaining;
        };
        shard
            .write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        shard.write_all(header.as_bytes()).unwrap();
        shard.set_len(bytes).expect("sparse shard");
    }
}

#[test]
fn base_scope_loads_a_q8_split_without_reading_a_reference_checkpoint() {
    let root = tempfile::tempdir().unwrap();
    for probe in [
        "vae/config.json",
        "audio_vae/config.json",
        "tokenizer/tokenizer.json",
        "FL2VA/audio_vae/config.json",
        "FL2VA/audio_vae/config.yaml",
        "FL2VA/audio_vae/metadata.json",
    ] {
        let path = root.path().join("snapshot").join(probe);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"{}").unwrap();
    }
    let base = root.path().join("tier/transformer");
    let text = root.path().join("tier/text_encoder");
    for path in [&base, &text] {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(
            path.join("config.json"),
            br#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
    }
    let mut spec = LoadSpec::new(WeightsSource::Dir(root.path().join("snapshot")))
        .with_component(DIT_COMPONENT, WeightsSource::Dir(base))
        .with_component(TEXT_ENCODER_COMPONENT, WeightsSource::Dir(text))
        .with_quant(Quant::Q8)
        .with_load_shape(mlx_gen::gen_core::LoadShape::DeferredMaterialization);
    spec.bind_source_inventory(mlx_gen::gen_core::SourceInventory::capture(&spec).unwrap())
        .unwrap();

    let provider = load_base(&spec).expect("only Base and its shared sources are needed");
    assert!(provider.supports_video_windows());
    let mut req = GenerationRequest {
        prompt: "a Base-only timeline".into(),
        width: 384,
        height: 224,
        ..Default::default()
    };
    req.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Base);
    provider.validate(&req).unwrap();
    req.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Reference);
    assert!(provider
        .validate(&req)
        .unwrap_err()
        .to_string()
        .contains("Base-only"));
    assert!(load(&spec)
        .err()
        .unwrap()
        .to_string()
        .contains(REFERENCE_DIT_PARTITION));
}

#[test]
fn loaded_mlx_h3_advertises_continuous_video_windows() {
    let root = tempfile::tempdir().expect("fixture root");
    weightless_snapshot(root.path());
    let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
    let generator = load(&spec).expect("weights-free provider load");

    assert!(generator.supports_video_windows());
}

/// **The loaded generator publishes the provider's memory-strategy contract** (sc-18650).
///
/// This is the seam SceneWorks admission reads: `Generator::memory_strategy_contract` on the
/// boxed generator `load` hands back. `mlx_gen::impl_generator!` emits only `descriptor` /
/// `validate` / `generate`, so before this story the vtable slot resolved to the trait default
/// `None` and every MiniMax-H3 render skipped request-geometry admission entirely — while
/// `memory_strategy::contract_for` built a full contract that nothing ever asked for.
///
/// Asserted through `dyn Generator` rather than on the concrete struct, because the default is
/// what a `Box<dyn Generator>` would dispatch to.
///
/// Both load shapes are driven, because rung 4's support is the one entry that varies with the
/// shape — a single-shape test would pass against a contract pinned to either constant.
#[test]
fn a_loaded_generator_publishes_the_providers_memory_strategy_contract() {
    use mlx_gen::gen_core::{LoadShape, MemoryStrategy, MemoryStrategySupport};
    let root = tempfile::tempdir().expect("fixture root");
    weightless_snapshot(root.path());

    for (load_shape, rung4) in [
        (
            LoadShape::DeferredMaterialization,
            MemoryStrategySupport::Implemented,
        ),
        (
            LoadShape::EagerMaterialization,
            MemoryStrategySupport::Missing,
        ),
    ] {
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()))
            .with_load_shape(load_shape);
        let generator = load(&spec).expect("weights-free load");
        let published = generator
            .memory_strategy_contract()
            .expect("a loaded generator must publish its memory-strategy contract");

        // It is the provider's own contract for THIS spec — not some other shape's, and not the
        // resident-only compatibility default the trait falls back to.
        assert_eq!(
            published,
            &crate::memory_strategy::contract_for(&spec).expect("contract")
        );
        assert_eq!(published.load_shape, load_shape);
        // ...and the PRODUCTION one. The weights-free fixture contract differs from it only in
        // asset facts, so every assertion below would hold against it too; this is the one that
        // proves `load` resolved the snapshot it had just probed.
        assert_ne!(
            published,
            &crate::memory_strategy::weights_free_contract(&spec).expect("fixture contract"),
            "the published contract must carry the resolved snapshot's asset facts"
        );
        assert_eq!(
            published.asset_facts.transformer_bytes,
            crate::memory_strategy::DIT_BF16_BYTES
        );

        // The rungs it advertises are `memory_strategy::strategies()`'s, for this load shape.
        let support = |strategy: MemoryStrategy| {
            published
                .capability(strategy)
                .unwrap_or_else(|| panic!("{strategy:?} must appear in the strategy table"))
                .support
                .clone()
        };
        for implemented in [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
        ] {
            assert_eq!(
                support(implemented),
                MemoryStrategySupport::Implemented,
                "{implemented:?}"
            );
        }
        // Rung 3 is measured inapplicable on MLX for this family, at every shape.
        assert!(
            matches!(
                support(MemoryStrategy::BoundedAttention),
                MemoryStrategySupport::StructurallyNotApplicable { .. }
            ),
            "rung 3 must stay structurally inapplicable, got {:?}",
            support(MemoryStrategy::BoundedAttention)
        );
        // Rung 4 exists only where its shared prerequisite — the deferred shape — does.
        assert_eq!(
            support(MemoryStrategy::BoundedTransformerResidency),
            rung4,
            "{load_shape:?}"
        );
    }
}

/// **The published safety check and request scope refuse what this provider cannot run**
/// (sc-18650).
///
/// Publishing a contract without these two is worse than publishing nothing: the trait's own
/// `memory_strategy_safety_check` default would accept any selection the capability table
/// allows **without** this family's `route_gate`, and its `prepare_memory_execution`
/// default hard-errors for a contract declaring implemented optimized rungs. So each arm here
/// is a live guard, not a restatement of `memory_strategy`'s own tests:
///
/// * the accepted arm dies if `prepare_memory_execution` is dropped (the default errors);
/// * the geometry arms die if `memory_strategy_safety_check` is dropped (the default runs no
///   route gate and admits both);
/// * the rung-4 arm is the same context judged by two generators, so it cannot pass by
///   accident: it fails if the shape stops reaching the declaration.
#[test]
fn the_published_admission_refuses_selections_this_provider_cannot_serve() {
    use mlx_gen::gen_core::{LoadShape, MemorySafetyDecision, MemoryStrategy};
    let root = tempfile::tempdir().expect("fixture root");
    weightless_snapshot(root.path());
    let spec_at = |load_shape| {
        LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf())).with_load_shape(load_shape)
    };
    let deferred_spec = spec_at(LoadShape::DeferredMaterialization);
    let deferred = load(&deferred_spec).expect("weights-free load");
    let contract = deferred.memory_strategy_contract().expect("contract");

    // The provider's own fixture builder supplies the contexts, so every parameter is one this
    // contract published — a hand-rolled context would risk testing the parameter validator
    // instead of the rung.
    let fixture_for = |strategy| {
        crate::memory_strategy::registered_fixture(&deferred_spec, contract, strategy)
            .expect("fixtures")
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("{strategy:?} must publish at least one route fixture"))
    };

    let req_for = |context: &mlx_gen::gen_core::MemoryRunContext| GenerationRequest {
        width: context.geometry.width,
        height: context.geometry.height,
        count: context.geometry.batch,
        frames: Some(context.geometry.frames),
        ..Default::default()
    };

    // --- accepted: the legal rung-2 selection admits, and opens a real scope ----------------
    let admitted = fixture_for(MemoryStrategy::BoundedDecode).context;
    assert_eq!(
        deferred.memory_strategy_safety_check(&admitted),
        MemorySafetyDecision::Accept
    );
    assert!(
        deferred
            .prepare_memory_execution(&req_for(&admitted), &admitted, None)
            .expect("an admitted selection must open an execution handle, not error")
            .is_some(),
        "an implemented optimized rung must hand back a live execution handle"
    );

    // --- refused: a rung this LOADED route does not have ------------------------------------
    // The identical context, judged by the eager twin whose contract declares rung 4 `Missing`.
    let streamed = fixture_for(MemoryStrategy::BoundedTransformerResidency).context;
    assert_eq!(
        deferred.memory_strategy_safety_check(&streamed),
        MemorySafetyDecision::Accept,
        "the deferred load implements rung 4"
    );
    let eager = load(&spec_at(LoadShape::EagerMaterialization)).expect("weights-free load");
    assert!(
        matches!(
            eager.memory_strategy_safety_check(&streamed),
            MemorySafetyDecision::Reject { .. }
        ),
        "a resident load must refuse block streaming, not silently accept it"
    );
    assert!(
        eager
            .prepare_memory_execution(&req_for(&streamed), &streamed, None)
            .is_err(),
        "a refused selection must not open an execution handle"
    );

    // --- refused: a geometry the render itself would reject ---------------------------------
    // Off the `17n + 5` lattice. Only `route_gate` knows this, and only the override runs it.
    let mut off_lattice = admitted.clone();
    off_lattice.geometry.frames += 1;
    let MemorySafetyDecision::Reject { reason } =
        deferred.memory_strategy_safety_check(&off_lattice)
    else {
        panic!("an off-lattice frame count must be refused");
    };
    assert!(reason.contains("17n+5"), "{reason}");
    assert!(
        deferred
            .prepare_memory_execution(&req_for(&off_lattice), &off_lattice, None)
            .is_err(),
        "a refused geometry must not open an execution handle"
    );

    // --- refused: a decode tile outside the PUBLISHED PARAMETER DOMAIN -----------------------
    //
    // Deliberately not titled "`validate_decode_geometry` runs": it does not, and cannot, from
    // here. `contract.validate_selection` checks the owned parameter domains *before*
    // `route_gate` is ever called, and rung 2's published domain is the same singleton
    // `validate_decode_geometry` admits — so no value exists that clears one and trips the
    // other, and every out-of-domain tile is refused by the domain check.
    let mut retiled = admitted;
    retiled.selection.parameters.decode_tile_edge =
        Some(crate::memory_strategy::DECODE_TILE_EDGE + SPATIAL_STRIDE);
    let MemorySafetyDecision::Reject { reason } = deferred.memory_strategy_safety_check(&retiled)
    else {
        panic!("an out-of-domain decode tile must be refused");
    };
    assert!(
        reason.contains("outside the declared production candidates"),
        "{reason}"
    );

    // --- admitted: rung 4 on an ADAPTER-CARRYING deferred load (SW-7096) ----------------------
    //
    // sc-18650 declared this `Missing` because a window rebuilt each block from the staged tier
    // and dropped the residuals. The block stream now re-applies them to every rebuilt block, so
    // the same spec must publish the rung `Implemented`, admit the selection and open an execution handle.
    let lora = root.path().join("turbo.safetensors");
    std::fs::write(&lora, b"\x00").expect("adapter file");
    let adapted_spec =
        spec_at(LoadShape::DeferredMaterialization).with_adapters(vec![AdapterSpec {
            path: lora,
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        }]);
    let adapted = load(&adapted_spec).expect("weights-free load with an adapter");
    let adapted_contract = adapted.memory_strategy_contract().expect("contract");
    assert_eq!(
        adapted_contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .expect("rung 4 must appear in the strategy table")
            .support,
        mlx_gen::gen_core::MemoryStrategySupport::Implemented,
        "an adapter load keeps rung 4 — the stream re-applies the residuals to each block"
    );
    assert_eq!(
        adapted.memory_strategy_safety_check(&streamed),
        MemorySafetyDecision::Accept,
        "an adapter load must admit block streaming at the safety check"
    );
    assert!(
        adapted
            .prepare_memory_execution(&req_for(&streamed), &streamed, None)
            .expect("an adapter load must open a streaming execution handle")
            .is_some(),
        "an adapter load must hand back a live streaming execution handle"
    );
    // ...and the adapter's resident bytes are charged rather than declared away (sc-18650).
    assert_eq!(
        adapted_contract.asset_facts.overlay_bytes, 1,
        "the forward-time residual factors are resident for the whole render"
    );
    assert_eq!(
        contract.asset_facts.overlay_bytes, 0,
        "a render with no adapter has no overlay"
    );
}

/// **The rung-4 admission mirrors the contract in both directions** (sc-18662).
///
/// `requested_transformer_window` is the single seam every render's residency decision goes
/// through — `generate_impl` resolves it once and threads it to the conditioning, the DiT load
/// and the `JointDit` construction on all three routes. Each guard is mutated individually:
/// a streamed request must come back `Some(1)` (not `None` — a silent downgrade to the
/// resident path would be this test's false green), and each refusal must name its reason.
#[test]
fn transformer_streaming_is_admitted_and_refused_exactly_as_declared() {
    use mlx_gen::gen_core::{GenerationMemory, LoadShape, TransformerComponent};
    let streamed = |memory: GenerationMemory| GenerationRequest {
        prompt: "a slow pan across a rainy street at night".into(),
        memory: Some(memory),
        ..Default::default()
    };
    let stream_request = GenerationMemory {
        stage_residency: true,
        stream_transformer_blocks: true,
        transformer_window_size: Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE),
        transformer_window_component: Some(TransformerComponent::Both),
        ..Default::default()
    };
    let generator = generator_at("/snap/transformer");

    // The happy path admits the published window — `Some`, never a silent `None`.
    assert_eq!(
        generator
            .requested_transformer_window(&streamed(stream_request))
            .expect("the declared selection must be admitted"),
        Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE)
    );
    // An untouched request is byte-for-byte unaffected: no memory block, no window.
    assert_eq!(
        generator
            .requested_transformer_window(&request(576, 320))
            .expect("a request without a memory block is the resident path"),
        None
    );
    // `stream_transformer_blocks: false` is the resident path even with parameters present.
    assert_eq!(
        generator
            .requested_transformer_window(&streamed(GenerationMemory {
                stream_transformer_blocks: false,
                ..stream_request
            }))
            .expect("an unstreamed selection is the resident path"),
        None
    );

    // A resident load genuinely does not have the rung (its contract declares `Missing`).
    let resident = generator_with("/snap/transformer", LoadShape::EagerMaterialization);
    let refusal = resident
        .requested_transformer_window(&streamed(stream_request))
        .expect_err("a resident load must refuse streaming, not downgrade it")
        .to_string();
    assert!(refusal.contains("DeferredMaterialization"), "{refusal}");

    // Adapters are admitted (SW-7096): the stream re-applies them to every rebuilt block.
    let adapted = MiniMaxH3 {
        adapters: vec![AdapterSpec {
            path: PathBuf::from("/nonexistent.safetensors"),
            scale: 1.0,
            kind: AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        }],
        ..generator_at("/snap/transformer")
    };
    assert_eq!(
        adapted
            .requested_transformer_window(&streamed(stream_request))
            .expect("a streamed render with adapters must be admitted"),
        Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE)
    );

    // The component defaults to `Dit` (SC-15794), which is deliberately outside this
    // provider's published domain — so both the explicit and the defaulted forms refuse.
    for component in [None, Some(TransformerComponent::Dit)] {
        let refusal = generator
            .requested_transformer_window(&streamed(GenerationMemory {
                transformer_window_component: component,
                ..stream_request
            }))
            .expect_err("a Dit-only window must be refused (AC3)")
            .to_string();
        assert!(refusal.contains("Both"), "{refusal}");
    }

    // A window outside the measured singleton domain is an advertised lever that does nothing.
    let refusal = generator
        .requested_transformer_window(&streamed(GenerationMemory {
            transformer_window_size: Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE + 1),
            ..stream_request
        }))
        .expect_err("an out-of-domain window must be refused")
        .to_string();
    assert!(
        refusal.contains("outside the published domain"),
        "{refusal}"
    );
    // `None` means the provider's own default and is admitted.
    assert_eq!(
        generator
            .requested_transformer_window(&streamed(GenerationMemory {
                transformer_window_size: None,
                ..stream_request
            }))
            .expect("a defaulted window size uses the provider's constant"),
        Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE)
    );
}

/// **`decode_video` consults the request's rung-2 selection, and does so before it maps the
/// 10.42 GB VAE** (sc-18660 AC4).
///
/// This is the call-site half of reachability. `memory_strategy` proves the selection travels
/// as far as `pipeline::decode_tiling_for`; nothing there can prove `decode_video` *calls* it —
/// a doc comment saying so is not evidence. This drives the real method on a root with no
/// weights at all and pins **which** error comes back:
///
/// * an unadmitted geometry ⇒ the tiling refusal, proving the resolution ran;
/// * an admitted geometry ⇒ the missing-`config.json` error, proving the refusal is not a
///   blanket failure and that the method proceeds to the load.
///
/// Deleting the `decode_tiling_for` call turns the first arm into the second and fails here.
#[test]
fn decode_video_resolves_the_requests_tiling_before_it_loads_the_vae() {
    use mlx_gen::gen_core::GenerationMemory;
    let generator = generator_at("/snap/transformer");
    let latents = mlx_rs::Array::from_slice(&[0.0f32; 24], &[1, 24, 1, 1, 1]);
    let request = |edge: u32, overlap: u32| GenerationRequest {
        prompt: "a slow pan across a rainy street at night".into(),
        memory: Some(GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(edge),
            decode_overlap: Some(overlap),
            ..Default::default()
        }),
        ..Default::default()
    };

    let refused = generator
        .decode_video(&request(128, 32), &latents)
        .expect_err("an unadmitted tile must be refused")
        .to_string();
    assert!(
        refused.contains("bounded decode admits only the reference geometry"),
        "expected the rung-2 refusal, got: {refused}"
    );
    assert!(
        !refused.contains("config.json"),
        "the refusal must fire BEFORE the VAE load, got: {refused}"
    );

    // A starved overlap takes the same path — the corruption it causes is cross-frame and no
    // memory number could see it, so admission is the only place it can be stopped.
    let starved = generator
        .decode_video(
            &request(crate::memory_strategy::DECODE_TILE_EDGE, 0),
            &latents,
        )
        .expect_err("a zero overlap must be refused")
        .to_string();
    assert!(starved.contains("bounded decode admits only the reference geometry"));

    // The control arm: an ADMITTED geometry gets past the resolution and fails at the load,
    // which is what proves the refusal above is specific rather than a blanket rejection.
    let loaded = generator
        .decode_video(
            &request(
                crate::memory_strategy::DECODE_TILE_EDGE,
                crate::memory_strategy::DECODE_OVERLAP,
            ),
            &latents,
        )
        .expect_err("there are no weights at /snap")
        .to_string();
    assert!(
        loaded.contains("config.json"),
        "an admitted geometry must proceed to the load, got: {loaded}"
    );
}

/// `ref2va` reads its partition from **beside the resolved DiT**, not from under the root.
///
/// The sc-17149 / sc-17150 seam. Before tiering, `ref2va` loaded `root.join("transformer_ref")`
/// and that was right because `dit_dir` was always `root/transformer`. On a tiered install the
/// DiT is staged outside the snapshot root entirely — `root/transformer_ref` does not exist, and
/// resolving there would either fail at load or, worse, find a stale dense checkpoint next to a
/// `q4` base and silently mix tiers across two branches of the same render.
#[test]
fn the_reference_partition_follows_the_tier_not_the_root() {
    // Flat upstream layout: the sibling IS the root-relative path, so nothing regresses.
    let flat = generator_at("/snap/transformer");
    assert_eq!(
        flat.task_dit_dir(MiniMaxH3Task::Ref2va),
        PathBuf::from("/snap/transformer_ref")
    );
    assert_eq!(
        flat.task_dit_dir(MiniMaxH3Task::T2va),
        PathBuf::from("/snap/transformer")
    );

    // Tiered/split layout: both partitions come from the SAME tier directory, and neither is
    // under `/snap`. This is the case `root.join(partition)` got wrong.
    let tiered = generator_at("/tiers/q4/transformer");
    assert_eq!(
        tiered.task_dit_dir(MiniMaxH3Task::Ref2va),
        PathBuf::from("/tiers/q4/transformer_ref")
    );
    assert_eq!(
        tiered.task_dit_dir(MiniMaxH3Task::T2va),
        PathBuf::from("/tiers/q4/transformer")
    );
    assert_eq!(
        tiered.task_dit_dir(MiniMaxH3Task::Fl2va),
        tiered.task_dit_dir(MiniMaxH3Task::T2va),
        "fl2va shares the base partition"
    );

    // The two partitions are never the same directory — the whole point of the split.
    for dir in ["/snap/transformer", "/tiers/q8/transformer"] {
        let g = generator_at(dir);
        assert_ne!(
            g.task_dit_dir(MiniMaxH3Task::Ref2va),
            g.task_dit_dir(MiniMaxH3Task::T2va)
        );
    }
}

/// The descriptor's shape: a Mac-only video model with no guidance surface and no conditioning.
#[test]
fn the_descriptor_declares_a_guidance_free_video_model() {
    let d = descriptor();
    assert_eq!(d.id, MODEL_ID);
    assert_eq!(d.backend, "mlx");
    assert!(matches!(d.modality, Modality::Video));
    assert!(!d.capabilities.supports_guidance);
    assert!(!d.capabilities.supports_negative_prompt);
    assert!(!d.capabilities.supports_true_cfg);
    assert_eq!(d.capabilities.max_count, 1);
    assert_eq!(d.capabilities.min_size, SPATIAL_STRIDE);
    assert!(d.capabilities.mac_only);
    assert!(
        d.capabilities.audio_sample_rates.is_empty(),
        "the audio surface describes an audio REQUEST, which a video model has none of"
    );
}

/// **The geometry gate fires from `validate`, before any weight is read.** This is the
/// acceptance criterion's "rejected, not silently refit" at the contract boundary.
#[test]
fn validate_rejects_off_lattice_geometry() {
    let caps = descriptor().capabilities;

    // An explicit off-lattice frame count.
    for frames in [123u32, 125, 129, 200] {
        let req = GenerationRequest {
            frames: Some(frames),
            ..request(576, 320)
        };
        let e = validate_request(&caps, &req).unwrap_err().to_string();
        assert!(e.contains("17n + 5"), "{frames}: {e}");
    }
    // A canvas that is 16-aligned but not 32-aligned.
    let e = validate_request(&caps, &request(592, 320))
        .unwrap_err()
        .to_string();
    assert!(e.contains("multiple of 32"), "{e}");

    // ...and the legal request passes.
    validate_request(
        &caps,
        &GenerationRequest {
            frames: Some(124),
            ..request(576, 320)
        },
    )
    .unwrap();
}

/// Every resolution SceneWorks advertises for `minimax_h3` and `minimax_h3_ref`.
///
/// Copied from `config/manifests/builtin.models.jsonc` — both partitions declare this exact
/// list, and it drives the resolution `<select>` in `apps/web/src/resolutionOverride.js`. A
/// bucket the menu offers and the engine refuses is a submit error the user cannot avoid, so
/// this list is the acceptance criterion rather than an illustration.
const ADVERTISED_BUCKETS: [(u32, u32); 9] = [
    (1536, 672),
    (672, 1536),
    (1344, 768),
    (768, 1344),
    (1024, 768),
    (768, 1024),
    (768, 768),
    (576, 320),
    (320, 576),
];

/// **The per-edge ceiling is the widest canvas the model's own resolver emits** (sc-17152).
///
/// The number is *derived here*, not restated: a maintained literal inside the test that exists
/// to catch a wrong literal proves nothing. The sweep walks the model's whole legal aspect
/// range and asks [`crate::keyframe::resolve_canvas_size`] — the arithmetic that turns a
/// reference's ratio into a canvas — for each canvas, then asserts `max_size` equals the widest
/// edge that came back. A ceiling below it would refuse a canvas the model resolves to on its
/// own; above it would advertise an edge nothing can produce.
#[test]
fn the_capability_ceiling_is_the_widest_canvas_the_resolver_emits() {
    const STEPS: u32 = 40_000;
    let mut widest = 0u32;
    for i in 0..=STEPS {
        let ratio = crate::keyframe::MIN_ASPECT_RATIO
            + (crate::keyframe::MAX_ASPECT_RATIO - crate::keyframe::MIN_ASPECT_RATIO)
                * f64::from(i)
                / f64::from(STEPS);
        let (h, w) = crate::keyframe::resolve_canvas_size(
            ratio,
            1.0,
            SPATIAL_STRIDE as i32,
            crate::pipeline::CANVAS_SHORT_EDGE as i32,
            i64::from(crate::pipeline::CANVAS_MAX_PIXELS),
        )
        .unwrap();
        widest = widest.max(w as u32).max(h as u32);
    }
    assert_eq!(
        descriptor().capabilities.max_size,
        widest,
        "max_size must be the widest edge `resolve_canvas_size` can emit across 1:4..=4:1"
    );
    assert_eq!(descriptor().capabilities.max_size, MAX_CANVAS_EDGE);

    // The advertised menu must fit under it — this is the defect the story was filed for.
    let advertised = ADVERTISED_BUCKETS
        .iter()
        .flat_map(|&(w, h)| [w, h])
        .max()
        .unwrap();
    assert!(
        advertised <= descriptor().capabilities.max_size,
        "SceneWorks advertises a {advertised} px edge; the engine ceiling is {}",
        descriptor().capabilities.max_size
    );
}

/// **Every advertised bucket validates** — the user-visible half of sc-17152.
#[test]
fn every_advertised_resolution_bucket_validates() {
    let caps = descriptor().capabilities;
    for (w, h) in ADVERTISED_BUCKETS {
        // The manifest list must itself be inside the checkpoint's envelope, or the engine is
        // right to refuse and the manifest is the thing that is wrong.
        assert!(
            u64::from(w) * u64::from(h) <= u64::from(crate::pipeline::CANVAS_MAX_PIXELS),
            "{w}x{h} is over the area budget"
        );
        validate_request(
            &caps,
            &GenerationRequest {
                frames: Some(124),
                ..request(w, h)
            },
        )
        .unwrap_or_else(|e| panic!("{w}x{h} is advertised but refused: {e}"));
    }
}

/// **Raising the per-edge ceiling did not widen the area envelope** (sc-17152).
///
/// Both shapes here are *inside* `max_size` on both edges and 32-aligned, so the per-edge gate
/// and the stride gate are both satisfied and only the area gate can refuse them — asserted
/// explicitly, because a refusal that came from the edge gate would make this test pass while
/// proving the opposite of what it claims. The error is named rather than checked with
/// `is_err`.
#[test]
fn an_over_area_canvas_is_still_refused_by_the_area_gate() {
    let caps = descriptor().capabilities;
    for (w, h) in [(1536u32, 1536u32), (1344u32, 1344u32)] {
        assert!(
            w <= caps.max_size && h <= caps.max_size,
            "{w}x{h} must be INSIDE the per-edge ceiling or this proves nothing"
        );
        assert!(w.is_multiple_of(SPATIAL_STRIDE) && h.is_multiple_of(SPATIAL_STRIDE));
        assert!(u64::from(w) * u64::from(h) > u64::from(crate::pipeline::CANVAS_MAX_PIXELS));

        let e = validate_request(
            &caps,
            &GenerationRequest {
                frames: Some(124),
                ..request(w, h)
            },
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("canvas budget"), "{w}x{h}: {e}");
        assert!(
            !e.contains("outside supported range"),
            "{w}x{h} must be refused by the AREA gate, not the per-edge gate: {e}"
        );
    }

    // The one shape the raised ceiling newly admits: the 4:1 canvas the resolver itself emits.
    // The short edge is derived — the ceiling divides the area budget exactly, which is what
    // makes `MAX_CANVAS_EDGE x short` sit at the budget rather than over it.
    let short = crate::pipeline::CANVAS_MAX_PIXELS / MAX_CANVAS_EDGE;
    assert_eq!(short * MAX_CANVAS_EDGE, crate::pipeline::CANVAS_MAX_PIXELS);
    assert!(short.is_multiple_of(SPATIAL_STRIDE));
    for (w, h) in [(MAX_CANVAS_EDGE, short), (short, MAX_CANVAS_EDGE)] {
        validate_request(
            &caps,
            &GenerationRequest {
                frames: Some(124),
                ..request(w, h)
            },
        )
        .unwrap_or_else(|e| panic!("{w}x{h} is the resolver's own 4:1 canvas: {e}"));
    }

    // …and one stride past it on the long edge is outside the per-edge ceiling again.
    let e = validate_request(
        &caps,
        &GenerationRequest {
            frames: Some(124),
            ..request(MAX_CANVAS_EDGE + SPATIAL_STRIDE, short)
        },
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("outside supported range"), "{e}");
}

/// sc-18729 — **the video sigma shift is a per-request override, and the default is a byte-exact
/// no-op.**
///
/// Three claims, because two of them are individually satisfiable by a wrong implementation:
///
/// 1. `scheduler_shift: None` builds exactly what `JointSchedule::new` builds. An implementation
///    that quietly defaulted to, say, 6.0 would still "honor the knob" by every other check
///    here — this is the arm that pins the base checkpoint's schedule unchanged.
/// 2. `Some(6.0)` moves the **video** grid and leaves the **audio** grid alone. Asserting only
///    that something changed would pass an implementation that fed one shift to both modalities,
///    which is the sc-17146 defect: it moves audio 1.81e-1 at cosine 0.9846.
/// 3. A non-positive shift is refused at `validate`, not 20 minutes later inside
///    `SigmaSchedule::with_shift` — `validate` is the only gate that runs before the 53 GB text
///    encoder maps.
#[test]
fn the_video_sigma_shift_is_overridable_and_defaults_to_the_published_grid() {
    let caps = descriptor().capabilities;

    // (1) The default path is the published pair, exactly.
    let default = JointSchedule::with_shifts(9, VIDEO_SIGMA_SHIFT, AUDIO_SIGMA_SHIFT).unwrap();
    assert_eq!(
        default,
        JointSchedule::new(9).unwrap(),
        "an unset scheduler_shift must reproduce the base checkpoint's schedule exactly"
    );

    // (2) The turbo 768p shift moves the video grid and only the video grid.
    let turbo = JointSchedule::with_shifts(5, 6.0, AUDIO_SIGMA_SHIFT).unwrap();
    assert_ne!(
        turbo.video(),
        default.video(),
        "shift 6.0 must produce a different video sigma grid than 12.0"
    );
    assert_eq!(
        turbo.audio().shift(),
        AUDIO_SIGMA_SHIFT,
        "the audio shift must stay at its published 3.0 — the override is video-only"
    );

    // (3) Refused at the contract boundary, with the knob named.
    for bad in [0.0f32, -1.0] {
        let req = GenerationRequest {
            frames: Some(124),
            scheduler_shift: Some(bad),
            ..request(576, 320)
        };
        let e = validate_request(&caps, &req).unwrap_err().to_string();
        assert!(
            e.contains("scheduler_shift") && e.contains("must be > 0"),
            "shift {bad}: {e}"
        );
    }
    // ...and the documented turbo value passes.
    validate_request(
        &caps,
        &GenerationRequest {
            frames: Some(124),
            scheduler_shift: Some(6.0),
            ..request(576, 320)
        },
    )
    .expect("the documented 768p turbo shift must validate");
}

/// sc-23402 — `validate` is wired to the reference-image short-edge gate, so an out-of-range
/// value is refused **here**, before the 53 GB text encoder maps.
///
/// Deleting the call in `validate_request` leaves the contract-level test in `gen-core` green
/// and reds only this one; that is the point of asserting it through THIS entry point.
#[test]
fn validate_refuses_a_reference_image_short_edge_outside_1024_to_2048() {
    let caps = descriptor().capabilities;
    let with = |edge: u32| GenerationRequest {
        frames: Some(124),
        extensions: mlx_gen::gen_core::FamilyExtensions {
            h3: Some(mlx_gen::gen_core::H3Extension {
                reference_image_short_edge: Some(edge),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..request(576, 320)
    };

    for bad in [1023u32, 2049] {
        let e = validate_request(&caps, &with(bad)).unwrap_err().to_string();
        assert!(
            e.contains("reference_image_short_edge")
                && e.contains(&bad.to_string())
                && e.contains("1024..=2048"),
            "{bad}: {e}"
        );
    }
    validate_request(&caps, &with(1024)).expect("1024 is admitted");
    validate_request(&caps, &with(2048)).expect("2048 is admitted");
    validate_request(
        &caps,
        &GenerationRequest {
            frames: Some(124),
            ..request(576, 320)
        },
    )
    .expect("an absent knob is vacuous");
}

/// `frames` is exact and `duration` is aligned — the split, pinned in both directions.
#[test]
fn frames_are_exact_and_duration_is_aligned() {
    // 5.3 s has no lattice point; it aligns UP to 141 frames.
    let by_duration = GenerationRequest {
        duration: Some(5.3),
        ..request(576, 320)
    };
    assert_eq!(
        request_geometry(&by_duration).unwrap().joint.num_frames,
        141
    );

    // The same clip requested as 127 frames is refused rather than aligned.
    let by_frames = GenerationRequest {
        frames: Some(127),
        ..request(576, 320)
    };
    assert!(request_geometry(&by_frames).is_err());

    // `frames` wins when both are given.
    let both = GenerationRequest {
        frames: Some(124),
        duration: Some(15.0),
        ..request(576, 320)
    };
    assert_eq!(request_geometry(&both).unwrap().joint.num_frames, 124);

    // No frames, no duration: the shortest legal render.
    assert_eq!(
        request_geometry(&request(576, 320))
            .unwrap()
            .joint
            .num_frames,
        crate::pipeline::SMALLEST_LEGAL_FRAMES
    );
}

/// The model generates at 24 fps and says so rather than quietly retiming.
#[test]
fn a_foreign_frame_rate_is_rejected() {
    let req = GenerationRequest {
        fps: Some(30),
        ..request(576, 320)
    };
    let e = request_geometry(&req).unwrap_err().to_string();
    assert!(e.contains("24 fps"), "{e}");
}

fn image(w: u32, h: u32) -> mlx_gen::media::Image {
    mlx_gen::media::Image {
        width: w,
        height: h,
        pixels: vec![0u8; (w * h * 3) as usize],
    }
}

fn image_ref() -> Conditioning {
    Conditioning::Reference {
        image: image(64, 64),
        strength: None,
    }
}

fn track() -> mlx_gen::media::AudioTrack {
    mlx_gen::media::AudioTrack {
        samples: vec![0.0; 64],
        // The engine ships no resampler, so `Ref2VaReferences::new` admits only this rate.
        sample_rate: AUDIO_SAMPLE_RATE,
        channels: 1,
        stems: Vec::new(),
    }
}

fn clip_ref() -> Conditioning {
    Conditioning::ReferenceVideo {
        // 24, not 1: at 24 fps source == kept, and `MIN_REFERENCE_CLIP_FRAMES` is 22, so a
        // shorter clip is refused by `validate` (sc-27256).
        frames: vec![image(64, 64); 24],
        fps: 24.0,
        audio: None,
    }
}

fn audio_ref() -> Conditioning {
    Conditioning::ReferenceAudio {
        audio: track(),
        strength: None,
    }
}

fn with(conditioning: Vec<Conditioning>) -> GenerationRequest {
    GenerationRequest {
        frames: Some(124),
        conditioning,
        ..request(576, 320)
    }
}

/// **The task selects the checkpoint, and only `ref2va` moves.**
///
/// The two partitions are byte-different but structurally identical — same config, same 638
/// tensor names — so this mapping is the *only* thing standing between a `ref2va` request and a
/// plausible render off the wrong 66 GB of weights. SW-6060: the decision is the shared
/// `gen_core_h3::h3_task` resolver; keyframes and references compose rather than being refused.
#[test]
fn the_task_picks_the_partition_and_only_ref2va_moves() {
    let task = |c: Vec<Conditioning>| MiniMaxH3Task::resolve_request(&with(c)).unwrap().0;
    let keyframe = || Conditioning::Keyframe {
        image: image(64, 64),
        frame_idx: 0,
        strength: 1.0,
    };
    assert_eq!(task(vec![]), MiniMaxH3Task::T2va);
    assert_eq!(task(vec![keyframe()]), MiniMaxH3Task::Fl2va);
    assert_eq!(task(vec![image_ref()]), MiniMaxH3Task::Ref2va);
    // Keyframes beside native references compose on the reference checkpoint.
    assert_eq!(task(vec![keyframe(), image_ref()]), MiniMaxH3Task::Ref2va);

    assert_eq!(MiniMaxH3Task::T2va.partition(), "transformer");
    assert_eq!(MiniMaxH3Task::Fl2va.partition(), "transformer");
    assert_eq!(MiniMaxH3Task::Ref2va.partition(), "transformer_ref");
    // Stated as an inequality too: if someone "simplifies" the match into one arm, the equality
    // assertions above could still be satisfied by a constant.
    assert_ne!(
        MiniMaxH3Task::Ref2va.partition(),
        MiniMaxH3Task::T2va.partition(),
        "ref2va must NOT read the base checkpoint"
    );

    // The vision tower may be read by both grounded tasks and by neither text-only one.
    assert!(!MiniMaxH3Task::T2va.needs_vision_tower());
    assert!(MiniMaxH3Task::Fl2va.needs_vision_tower());
    assert!(MiniMaxH3Task::Ref2va.needs_vision_tower());

    // An explicit base checkpoint cannot carry native references: refused, never re-routed.
    let mut base = with(vec![keyframe(), image_ref()]);
    base.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Base);
    let e = MiniMaxH3Task::resolve_request(&base).unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)), "{e}");
}

/// **Every `ref2va` cap is enforced at the engine boundary**, by `validate`, before a weight is
/// read — the story's second acceptance criterion.
#[test]
fn the_reference_caps_are_enforced_by_validate() {
    let caps = descriptor().capabilities;
    let err = |c: Vec<Conditioning>| {
        validate_request(&caps, &with(c))
            .expect_err("expected a rejection")
            .to_string()
    };

    // 10 images.
    let e = err(vec![image_ref(); 10]);
    assert!(e.contains("at most 9 image"), "{e}");
    // 4 clips.
    let e = err(vec![clip_ref(); 4]);
    assert!(e.contains("at most 3 video"), "{e}");
    // 4 audio (paired, so the audio-alone rule is not what fires).
    let mut four_audio = vec![image_ref()];
    four_audio.extend(vec![audio_ref(); 4]);
    let e = err(four_audio);
    assert!(e.contains("at most 3 audio"), "{e}");
    // 13 total, with every per-modality cap satisfied.
    let mut thirteen = vec![image_ref(); 9];
    thirteen.extend(vec![clip_ref(); 3]);
    thirteen.push(audio_ref());
    let e = err(thirteen);
    assert!(e.contains("at most 12 references in total"), "{e}");

    // …and the legal saturated shapes are ACCEPTED. Without these arms every assertion above
    // would still pass with a gate that rejected everything.
    let mut twelve = vec![image_ref(); 9];
    twelve.extend(vec![clip_ref(); 2]);
    twelve.push(audio_ref());
    validate_request(&caps, &with(twelve)).expect("9 + 2 + 1 = 12 is legal");
    validate_request(&caps, &with(vec![image_ref(); 9])).expect("9 images is legal");
    validate_request(&caps, &with(vec![clip_ref(); 3])).expect("3 clips is legal");
}

/// An in-context clip is **refused**, not silently ignored (sc-17149). This is the arm that
/// makes dropping `ConditioningKind::VideoClip` from the descriptor a real gate rather than a
/// cosmetic edit: `request_references` no longer reads the variant, so without default-deny a
/// `VideoClip` would sail through and render a plausible clip that dropped the caller's
/// conditioning entirely.
#[test]
fn an_in_context_video_clip_is_refused_as_unsupported() {
    let caps = descriptor().capabilities;
    let e = validate_request(
        &caps,
        &with(vec![Conditioning::VideoClip {
            frames: vec![image(64, 64)],
            frame_idx: 7,
            strength: 0.5,
        }]),
    )
    .unwrap_err();
    assert!(
        matches!(e, Error::Unsupported(_)),
        "an unadvertised kind must be the typed Unsupported, got {e:?}"
    );
}

/// **`validate` refuses exactly the clips `generate` would refuse** (sc-27256): the shared
/// `MIN_REFERENCE_CLIP_FRAMES` floor applies at the boundary, on the normalized count.
#[test]
fn validate_refuses_a_clip_shorter_than_the_vae_chunk_floor() {
    use crate::reference::MIN_REFERENCE_CLIP_FRAMES;

    let caps = descriptor().capabilities;
    let clip = |frames: usize, fps: f32| {
        with(vec![Conditioning::ReferenceVideo {
            frames: vec![image(64, 64); frames],
            fps,
            audio: None,
        }])
    };
    for (frames, fps) in [(4usize, 24.0f32), (21, 24.0), (4, 30.0), (26, 30.0)] {
        let e = validate_request(&caps, &clip(frames, fps))
            .expect_err("a clip normalizing below the floor must be refused by validate")
            .to_string();
        assert!(
            e.contains(&format!("{MIN_REFERENCE_CLIP_FRAMES}-frame floor")),
            "{frames}@{fps}: {e}"
        );
    }
    for (frames, fps) in [(22usize, 24.0f32), (24, 24.0), (28, 30.0)] {
        validate_request(&caps, &clip(frames, fps))
            .unwrap_or_else(|e| panic!("{frames}@{fps} clears the floor: {e}"));
    }
}

/// A reference clip carries **its own frame rate**, and the rate survives the mapping.
///
/// This is the hole the old `VideoClip` carrier could not close: it had no rate, so the mapping
/// read `req.fps` — which `request_geometry` rejects unless it is exactly 24.0. A 30 fps
/// reference was therefore conditioned on as 24 fps with nothing raised. Asserting `30.0`
/// *while the request's own fps stays unset* is what pins that the two are separate quantities.
#[test]
fn a_reference_clip_carries_its_own_frame_rate() {
    let req = with(vec![Conditioning::ReferenceVideo {
        // 30 frames at 30 fps normalize to 24 at 24 fps, clearing the 22-frame floor.
        frames: vec![image(64, 64); 30],
        fps: 30.0,
        audio: None,
    }]);
    assert!(req.fps.is_none(), "the request's own output rate is unset");
    let refs = request_references(&req).unwrap().unwrap();
    match &refs.as_slice()[0] {
        Ref2VaReference::Video(v) => assert!(
            (v.fps - 30.0).abs() < f64::EPSILON,
            "the clip's own rate must survive, got {}",
            v.fps
        ),
        other => panic!("expected a video reference, got {other:?}"),
    }
    // And it is legal: a reference does not bind the output rate, so a 30 fps reference on a
    // 24 fps render is a valid request rather than a geometry conflict.
    validate_request(&descriptor().capabilities, &req).expect("a 30 fps reference is legal");
}

/// A reference clip's **own soundtrack** reaches the engine on the clip, not as a standalone
/// audio reference — the distinction the whole carrier exists for.
///
/// The two assertions are one claim each and both are needed: the soundtrack is *present* on the
/// video reference, and it did *not* also become a reference of its own (which is what sending
/// it as a separate `ReferenceAudio` would have done, consuming an audio cap slot and taking its
/// own rotary origin instead of sharing the clip's).
#[test]
fn a_reference_clips_own_soundtrack_rides_the_clip() {
    let req = with(vec![Conditioning::ReferenceVideo {
        frames: vec![image(64, 64); 24],
        fps: 24.0,
        audio: Some(track()),
    }]);
    let refs = request_references(&req).unwrap().unwrap();
    assert_eq!(refs.as_slice().len(), 1, "one reference, not two");
    match &refs.as_slice()[0] {
        Ref2VaReference::Video(v) => {
            assert!(v.audio.is_some(), "the soundtrack must ride the clip")
        }
        other => panic!("expected a video reference, got {other:?}"),
    }
    assert_eq!(
        refs.audio_count(),
        0,
        "a clip's own soundtrack must not consume a standalone audio-reference slot"
    );
    validate_request(&descriptor().capabilities, &req)
        .expect("a lone video reference with its own soundtrack is legal");

    // The same waveform sent as a *standalone* reference is a different request: two
    // references, and one of them does consume an audio slot.
    let standalone = with(vec![clip_ref(), audio_ref()]);
    let refs = request_references(&standalone).unwrap().unwrap();
    assert_eq!(refs.as_slice().len(), 2);
    assert_eq!(refs.audio_count(), 1);
}

/// SW-6060: a request carrying keyframes **and** native references composes on the reference
/// checkpoint (upstream packs `minimax_keyframes` beside `minimax_refs`); only an explicit base
/// checkpoint, which cannot present the references, is refused at the boundary.
#[test]
fn keyframes_and_references_compose_on_the_reference_checkpoint() {
    let caps = descriptor().capabilities;
    let mut both = with(vec![
        Conditioning::Keyframe {
            image: image(576, 320),
            frame_idx: 0,
            strength: 1.0,
        },
        image_ref(),
    ]);
    validate_request(&caps, &both).unwrap();
    assert_eq!(
        MiniMaxH3Task::resolve_request(&both).unwrap().0,
        MiniMaxH3Task::Ref2va
    );
    both.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Base);
    let e = validate_request(&caps, &both).unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)), "{e}");
    assert!(e.to_string().contains("checkpoint `reference`"), "{e}");
}

/// SW-6060: guide clips validate against the resolved clip before any weight is read — a
/// continuation fits, a guide past the end and an interior trim are refused.
#[test]
fn guide_clips_are_validated_at_the_boundary() {
    let caps = descriptor().capabilities;
    assert!(caps.conditioning.contains(&ConditioningKind::GuideClip));
    let guide = |n: usize, frame_idx: i32, trim: bool| Conditioning::GuideClip {
        frames: vec![image(576, 320); n],
        audio: Some(mlx_gen::media::AudioTrack {
            samples: vec![0.0; 32_000 * 2],
            sample_rate: AUDIO_SAMPLE_RATE,
            channels: 2,
            stems: Vec::new(),
        }),
        frame_idx,
        trim_overlap: trim,
    };
    validate_request(&caps, &with(vec![guide(22, 0, true)])).unwrap();
    assert_eq!(
        MiniMaxH3Task::resolve_request(&with(vec![guide(22, 0, true)]))
            .unwrap()
            .0,
        MiniMaxH3Task::Fl2va
    );
    let e = validate_request(&caps, &with(vec![guide(22, 110, false)])).unwrap_err();
    assert!(e.to_string().contains("does not fit"), "{e}");
    let e = validate_request(&caps, &with(vec![guide(1, 50, true)])).unwrap_err();
    assert!(e.to_string().contains("inside the clip"), "{e}");
    // An audio-only guide (a soundtrack continuation) validates on the composed base route; it
    // has no frames, so it cannot trim an overlap.
    validate_request(&caps, &with(vec![guide(0, 0, false)])).unwrap();
    let (task, resolution) =
        MiniMaxH3Task::resolve_request(&with(vec![guide(0, 0, false)])).unwrap();
    assert_eq!(task, MiniMaxH3Task::Fl2va);
    assert!(resolution.is_composed());
    let e = validate_request(&caps, &with(vec![guide(0, 0, true)])).unwrap_err();
    assert!(e.to_string().contains("carries no frames"), "{e}");
    // Text-only on an explicit reference checkpoint validates (SW-6060 decision).
    let mut text_on_ref = with(Vec::new());
    text_on_ref.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Reference);
    validate_request(&caps, &text_on_ref).unwrap();
    assert_eq!(
        MiniMaxH3Task::resolve_request(&text_on_ref).unwrap().0,
        MiniMaxH3Task::Ref2va
    );
}

/// sc-19571 — **refuse, do not ignore.** MiniMax-H3 anchors at the checkpoint's trained-in
/// `KEYFRAME_NOISE_AUG_T`, so `Keyframe.strength` has nothing to weight here; a request asking
/// for a partial pin must be told so rather than rendered as a full one. Gated in BOTH places a
/// request can arrive: `validate_request` (before the 53 GB text encoder maps) and
/// `keyframe_anchors` (the render's own path), so neither can be the only one carrying it.
///
/// Mutation guard: delete the `reject_keyframe_strength` call in `validate_request` and the
/// first `unwrap_err` panics; delete the one in `keyframe_anchors` and the second does.
#[test]
fn a_keyframe_conditioning_strength_is_refused_not_ignored() {
    let caps = descriptor().capabilities;
    let kf = |strength: f32| Conditioning::Keyframe {
        image: image(576, 320),
        frame_idx: 0,
        strength,
    };
    // A full pin — the only thing the checkpoint expresses — is admitted.
    assert!(validate_request(&caps, &with(vec![kf(1.0)])).is_ok());

    let e = validate_request(&caps, &with(vec![kf(0.6)]))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("conditioning strength is not supported") && e.contains("0.999"),
        "{e}"
    );

    // …and the render path refuses it independently of validate.
    let img = image(576, 320);
    let refs = [KeyframeRef {
        image: &img,
        frame_idx: 0,
        strength: 0.6,
    }];
    let e = keyframe_anchors(&refs, 124).unwrap_err().to_string();
    assert!(e.contains("conditioning strength is not supported"), "{e}");
    // `keyframe_images` re-runs the same validation, so it cannot disagree.
    assert!(keyframe_images(&refs, 124).is_err());
}

/// sc-26691 — the keyframe index contract is the SHARED one (`gen_core_h3::h3_keyframe`), so this
/// engine and the candle engine resolve every `frame_idx` identically: `-1` and `n - 1` are the LAST
/// frame, `0` the FIRST, anything else (another negative, an out-of-range or an interior index) a
/// refusal; `keyframe_images` packs first-then-last whatever the request order.
#[test]
fn keyframe_indices_follow_the_shared_contract() {
    use crate::dit::positions::KeyframeAnchor::{First, Last};
    let a = image(32, 32);
    let b = image(48, 48);
    let kf = |image, frame_idx| KeyframeRef {
        image,
        frame_idx,
        strength: 1.0,
    };
    assert_eq!(keyframe_anchors(&[kf(&a, -1)], 124).unwrap(), vec![Last]);
    assert_eq!(keyframe_anchors(&[kf(&a, 123)], 124).unwrap(), vec![Last]);
    assert_eq!(keyframe_anchors(&[kf(&a, 0)], 124).unwrap(), vec![First]);
    for n in [2, 25, 121, 124] {
        let refs = [kf(&b, -1), kf(&a, 0)];
        assert_eq!(keyframe_anchors(&refs, n).unwrap(), vec![First, Last]);
        let images = keyframe_images(&refs, n).unwrap();
        assert!(std::ptr::eq(images[0], &a) && std::ptr::eq(images[1], &b));
    }
    for bad in [-2, 124, 60] {
        let e = keyframe_anchors(&[kf(&a, bad)], 124)
            .unwrap_err()
            .to_string();
        assert!(e.contains(&bad.to_string()), "{e}");
        assert!(keyframe_images(&[kf(&a, bad)], 124).is_err());
    }
    // `-1` and `n - 1` name the same end.
    assert!(keyframe_anchors(&[kf(&a, -1), kf(&b, 123)], 124).is_err());
}

/// The reference list keeps **request order** across modalities — order is semantic for
/// `ref2va`, and re-sorting it would silently rewrite the request.
#[test]
fn the_reference_list_preserves_request_order_across_modalities() {
    let req = with(vec![clip_ref(), image_ref(), audio_ref(), image_ref()]);
    let refs = request_references(&req).unwrap().unwrap();
    let kinds: Vec<_> = refs.as_slice().iter().map(|r| r.kind()).collect();
    assert_eq!(
        kinds,
        vec![
            crate::reference::ReferenceKind::Video,
            crate::reference::ReferenceKind::Image,
            crate::reference::ReferenceKind::Audio,
            crate::reference::ReferenceKind::Image,
        ],
        "grouping by modality would silently reorder a ref2va request"
    );
    // A request with no reference at all is `None`, which is what makes this the t2va/fl2va
    // discriminator too.
    assert!(request_references(&request(576, 320)).unwrap().is_none());
}

/// An empty prompt and an out-of-range step count are contract errors.
#[test]
fn malformed_requests_are_rejected() {
    let caps = descriptor().capabilities;
    let blank = GenerationRequest {
        prompt: "   ".into(),
        ..request(576, 320)
    };
    assert!(validate_request(&caps, &blank).is_err());
    let too_many = GenerationRequest {
        steps: Some(MAX_STEPS + 1),
        ..request(576, 320)
    };
    assert!(validate_request(&caps, &too_many).is_err());
    let none = GenerationRequest {
        steps: Some(0),
        ..request(576, 320)
    };
    assert!(validate_request(&caps, &none).is_err());
}

/// A missing partition is a load error naming the path, not a mid-render surprise.
#[test]
fn a_snapshot_missing_a_partition_fails_at_load() {
    let dir = tempfile::tempdir().unwrap();
    // `Box<dyn Generator>` is not `Debug`, so the error is destructured rather than unwrapped.
    let message = |spec: &LoadSpec| match load(spec) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("this spec must not load"),
    };
    let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
    let e = message(&spec);
    assert!(e.contains("transformer"), "{e}");
    // A single file is the wrong shape entirely.
    let file = LoadSpec::new(WeightsSource::File(dir.path().join("x.safetensors")));
    let e = message(&file);
    assert!(e.contains("directory"), "{e}");
}

/// sc-18724 — the adapter surface is **declared and reachable**, and the two shared-spec knobs
/// this model cannot honor are refused rather than silently ignored.
///
/// `supports_lora` alone proves nothing: before this slice `load` rejected every adapter spec
/// outright, so a `true` there would have advertised a path no request could take.
#[test]
fn the_adapter_surface_is_declared_and_the_unusable_knobs_are_refused() {
    let caps = descriptor().capabilities;
    assert!(caps.supports_lora);
    assert!(caps.supports_lokr);

    let dir = tempfile::tempdir().unwrap();
    let message = |spec: &LoadSpec| match load(spec) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("this spec must not load"),
    };
    let missing = dir.path().join("nope.safetensors");
    let with = |adapter: AdapterSpec| {
        let mut spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        spec.adapters = vec![adapter];
        spec
    };

    // A mistyped path fails at load, naming the file — not 20 minutes into a render.
    let e = message(&with(AdapterSpec::new(
        missing.clone(),
        1.0,
        AdapterKind::Lora,
    )));
    assert!(e.contains("does not exist"), "{e}");
    assert!(e.contains("nope.safetensors"), "{e}");

    // A real file gets past the adapter gate and fails on the (absent) snapshot instead, which
    // is what proves the gate no longer refuses adapters wholesale.
    let real = dir.path().join("real.safetensors");
    std::fs::write(&real, b"not-really-safetensors").unwrap();
    let e = message(&with(AdapterSpec::new(
        real.clone(),
        1.0,
        AdapterKind::Lora,
    )));
    assert!(
        e.contains("transformer") && !e.contains("adapter"),
        "an existing adapter must fall through to the snapshot probe; got {e}"
    );

    // LTX's per-pass strengths and Wan's MoE expert selector have no meaning here.
    let mut per_pass = AdapterSpec::new(real.clone(), 1.0, AdapterKind::Lora);
    per_pass.pass_scales = Some(vec![1.0, 0.5]);
    let e = message(&with(per_pass));
    assert!(e.contains("per-pass scales"), "{e}");
    let mut expert = AdapterSpec::new(real, 1.0, AdapterKind::Lora);
    expert.moe_expert = Some(MoeExpert::High);
    let e = message(&with(expert));
    assert!(e.contains("MoE expert"), "{e}");
}

/// sc-18724 — the render-path seam: `load_task_dit` really folds the configured adapters into
/// the DiT it maps, on the partition the task selects. The install itself is gated in
/// `tests/turbo_lora.rs`; what this adds is that the **generator** reaches it at all.
///
/// `MINIMAX_H3_TURBO_DIT` is a `transformer/` directory (any tier) and `MINIMAX_H3_TURBO_LORA`
/// the downloaded `lightx2v/Minimax-h3-Turbo` dir.
#[test]
#[ignore = "needs a real MiniMax-H3 transformer/ (MINIMAX_H3_TURBO_DIT) + the turbo LoRA \
                (MINIMAX_H3_TURBO_LORA) + Metal"]
fn the_render_path_folds_the_configured_adapters() {
    use mlx_gen::adapters::AdaptableHost;

    let dit_dir = std::env::var("MINIMAX_H3_TURBO_DIT").unwrap_or_default();
    assert!(
        !dit_dir.is_empty(),
        "MINIMAX_H3_TURBO_DIT must point at a MiniMax-H3 `transformer/` directory"
    );
    let lora_dir = std::env::var("MINIMAX_H3_TURBO_LORA").unwrap_or_default();
    assert!(
        !lora_dir.is_empty(),
        "MINIMAX_H3_TURBO_LORA must point at a lightx2v/Minimax-h3-Turbo snapshot dir"
    );
    let lora = PathBuf::from(lora_dir).join("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors");
    assert!(lora.is_file(), "missing {}", lora.display());

    let mut gen = generator_at(&dit_dir);
    gen.adapters = vec![AdapterSpec::new(lora, 1.0, AdapterKind::Lora)];
    let mut dit = gen
        .load_task_dit(MiniMaxH3Task::T2va)
        .unwrap_or_else(|e| panic!("load_task_dit: {e}"));

    // Every one of the 312 published targets carries exactly one residual, reached through the
    // generator rather than by calling the installer directly.
    let cfg = dit.config().clone();
    let mut adapted = 0usize;
    for path in crate::adapters::adapter_target_paths(&cfg) {
        let segs: Vec<&str> = path.split('.').collect();
        let lin = dit
            .adaptable_mut(&segs)
            .unwrap_or_else(|| panic!("unreachable target {path}"));
        assert_eq!(lin.adapters().len(), 1, "{path}");
        adapted += 1;
    }
    println!("[render seam] {adapted} module(s) folded via MiniMaxH3::load_task_dit");
    assert_eq!(adapted, 312);
    crate::model_inference_device::record_model_inference_device();
}

/// The requested step count is model EVALUATIONS; the schedule adds the terminal σ = 0.
#[test]
fn the_requested_step_count_is_evaluations() {
    let s = JointSchedule::new(DEFAULT_STEPS as usize + 1).unwrap();
    assert_eq!(s.num_evals(), DEFAULT_STEPS as usize);
    assert_eq!(DEFAULT_STEPS, 50);
}

/// SW-6056: the route advertises `RefModLatent`; a RefMod-only request validates and resolves to
/// the ref2va task with no native reference (so the prompt is encoded as plain text); strength 0
/// drops the block (t2va); RefMods beside keyframes compose (SW-6060); out-of-range strengths are
/// refused before any weight is read.
#[test]
fn refmod_requests_resolve_to_ref2va_and_are_validated_up_front() {
    use mlx_gen::gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
    let caps = descriptor().capabilities;
    assert!(caps.conditioning.contains(&ConditioningKind::RefModLatent));
    let refmod = |strength: f32| Conditioning::RefModLatent {
        latent: RefModLatentTensor::new(
            [24, 2, 8, 8],
            (0..24 * 2 * 64).map(|i| (i % 5) as f32).collect(),
            RefModSourceDtype::F16,
        )
        .unwrap(),
        strength,
        options: Default::default(),
    };
    let with = |conditioning: Vec<Conditioning>| GenerationRequest {
        conditioning,
        ..request(1344, 768)
    };

    let only = with(vec![refmod(1.0)]);
    validate_request(&caps, &only).unwrap();
    let refs = request_references(&only)
        .unwrap()
        .expect("a RefMod is a reference");
    assert!(
        refs.is_empty(),
        "no native reference reaches the conditioner"
    );
    assert_eq!(refs.refmods().len(), 1);
    assert_eq!(
        MiniMaxH3Task::resolve_request(&only).unwrap().0,
        MiniMaxH3Task::Ref2va
    );

    let zero = with(vec![refmod(0.0)]);
    validate_request(&caps, &zero).unwrap();
    assert!(
        request_references(&zero).unwrap().is_none(),
        "strength 0 removes the block"
    );

    let mut keyframed = with(vec![refmod(1.0)]);
    keyframed.conditioning.push(Conditioning::Keyframe {
        image: mlx_gen::media::Image {
            width: 64,
            height: 64,
            pixels: vec![0; 64 * 64 * 3],
        },
        frame_idx: 0,
        strength: 1.0,
    });
    // SW-6060: RefMods beside keyframes compose on the base checkpoint the keyframes select.
    validate_request(&caps, &keyframed).unwrap();
    assert_eq!(
        MiniMaxH3Task::resolve_request(&keyframed).unwrap().0,
        MiniMaxH3Task::Fl2va
    );

    let e = validate_request(&caps, &with(vec![refmod(1.25)]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("outside 0..=1"), "{e}");
}

/// SW-6059: RefMod composition through the **real provider render** — `Generator::generate`,
/// request resolution, `generate_composed`, the step-curve wrapper, the packed DiT and the scheduler
/// — on one warm provider instance, with the committed tiny DiT and the fixture conditioner and
/// decoders (`veda_fixture`). Sequential requests reproduce exactly regardless of what ran
/// between them, and each composition control (step curve, retention) changes the render.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn refmod_composition_renders_through_the_provider_and_inherits_no_prior_state() {
    use mlx_gen::gen_core::refmod::{
        RefModComposition, RefModCurveDirection, RefModCurveEnvelope, RefModCurveShape,
        RefModEntryOptions, RefModLatentTensor, RefModSourceDtype,
    };
    use mlx_gen::gen_core::{Conditioning, GenerationOutput, Generator, LoadShape};
    let root = crate::veda_fixture::source_root(&crate::veda_fixture::config());
    let partition = root.path().join(crate::model::REFERENCE_DIT_PARTITION);
    let mut generator =
        generator_with(partition.to_str().unwrap(), LoadShape::EagerMaterialization);
    generator.root = root.path().to_path_buf();
    generator.fixture = Some(crate::veda_fixture::Fixture::default());
    generator.dtype = Dtype::Float32;
    let latent = |frames: usize, seed: f32| {
        RefModLatentTensor::new(
            [24, frames, 4, 4],
            (0..24 * frames * 16)
                .map(|i| ((i as f32) * 0.041 + seed).sin() * 1.3)
                .collect(),
            RefModSourceDtype::F16,
        )
        .unwrap()
    };
    let request = |seed: f32, composition: Option<RefModComposition>| {
        let mut r = GenerationRequest {
            prompt: "a portrait".into(),
            width: 256,
            height: 256,
            frames: Some(124),
            seed: Some(6059),
            steps: Some(3),
            conditioning: vec![
                Conditioning::RefModLatent {
                    latent: latent(2, seed),
                    strength: 0.8,
                    options: RefModEntryOptions {
                        copies: 2,
                        ..Default::default()
                    },
                },
                Conditioning::RefModLatent {
                    latent: latent(1, seed + 0.5),
                    strength: 1.0,
                    options: Default::default(),
                },
            ],
            ..Default::default()
        };
        r.extensions.h3_mut().refmods = composition;
        r
    };
    let render = |r: &GenerationRequest| -> Vec<u8> {
        let Ok(GenerationOutput::Video { frames, .. }) = generator.generate(r, &mut |_| {}) else {
            panic!("a video render")
        };
        assert_eq!(frames.len(), 124);
        frames[0].pixels.clone()
    };
    let curved = RefModComposition {
        retention: 0.7,
        step_curve: Some(RefModCurveEnvelope {
            direction: RefModCurveDirection::Constant,
            shape: RefModCurveShape::Linear,
            value: 0.25,
        }),
        ..Default::default()
    };
    let a = request(0.0, Some(curved.clone()));
    let first = render(&a);
    // Other compositions in between: no curve, other RefMods, other retention.
    let plain = render(&request(0.0, None));
    let other = render(&request(2.0, Some(curved.clone())));
    let retained = render(&request(
        0.0,
        Some(RefModComposition {
            retention: 0.2,
            ..curved.clone()
        }),
    ));
    let again = render(&a);
    assert_eq!(first, again, "a warm provider carries no composition state");
    assert_ne!(first, plain, "the step curve changes the render");
    assert_ne!(first, other, "the RefMods change the render");
    assert_ne!(first, retained, "retention changes the render");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::refmod_composition_renders_through_the_provider_and_inherits_no_prior_state");
}

/// SW-6060 provider-render helpers: the fixture generator (committed tiny DiT, fixture conditioner,
/// VAE/audio encoders and decoders — `veda_fixture`) and deterministic media.
mod sw6060 {
    use super::*;
    use mlx_gen::gen_core::refmod::{RefModLatentTensor, RefModSourceDtype};
    use mlx_gen::gen_core::{Conditioning, GenerationOutput, LoadShape};

    pub(super) fn fixture_generator() -> (tempfile::TempDir, MiniMaxH3) {
        let root = crate::veda_fixture::source_root(&crate::veda_fixture::config());
        let partition = root.path().join(crate::model::BASE_DIT_PARTITION);
        let mut generator =
            generator_with(partition.to_str().unwrap(), LoadShape::EagerMaterialization);
        generator.root = root.path().to_path_buf();
        generator.fixture = Some(crate::veda_fixture::Fixture::default());
        generator.dtype = Dtype::Float32;
        (root, generator)
    }

    pub(super) fn picture(w: u32, h: u32, seed: u8) -> mlx_gen::media::Image {
        mlx_gen::media::Image {
            width: w,
            height: h,
            pixels: (0..w * h * 3)
                .map(|i| ((i as u64 * 7 + u64::from(seed) * 31) % 251) as u8)
                .collect(),
        }
    }

    pub(super) fn soundtrack(seconds: f64, seed: f32) -> mlx_gen::media::AudioTrack {
        let n = (seconds * 32_000.0) as usize;
        mlx_gen::media::AudioTrack {
            samples: (0..n * 2)
                .map(|i| ((i as f32) * 0.0007 + seed).sin() * 0.4)
                .collect(),
            sample_rate: AUDIO_SAMPLE_RATE,
            channels: 2,
            stems: Vec::new(),
        }
    }

    pub(super) fn refmod(frames: usize, seed: f32) -> Conditioning {
        Conditioning::RefModLatent {
            latent: RefModLatentTensor::new(
                [24, frames, 4, 4],
                (0..24 * frames * 16)
                    .map(|i| ((i as f32) * 0.041 + seed).sin() * 1.3)
                    .collect(),
                RefModSourceDtype::F16,
            )
            .unwrap(),
            strength: 1.0,
            options: Default::default(),
        }
    }

    pub(super) fn request(conditioning: Vec<Conditioning>) -> GenerationRequest {
        GenerationRequest {
            prompt: "a portrait".into(),
            width: 256,
            height: 256,
            frames: Some(124),
            seed: Some(6060),
            steps: Some(3),
            conditioning,
            ..Default::default()
        }
    }

    pub(super) fn render(
        generator: &MiniMaxH3,
        r: &GenerationRequest,
    ) -> (Vec<mlx_gen::media::Image>, mlx_gen::media::AudioTrack) {
        match generator.generate(r, &mut |_| {}) {
            Ok(GenerationOutput::Video {
                frames,
                audio: Some(audio),
                ..
            }) => (frames, audio),
            Ok(_) => panic!("a video render with audio"),
            Err(e) => panic!("render failed: {e}"),
        }
    }

    /// A tiny LoRA on the fixture DiT's `transformer_blocks.0.ff.net.2` (`[64, 32]`), rank 2.
    pub(super) fn tiny_lora(dir: &std::path::Path) -> PathBuf {
        let a: Vec<f32> = (0..2 * 32)
            .map(|i| ((i as f32) * 0.37).sin() * 0.5)
            .collect();
        let b: Vec<f32> = (0..64 * 2)
            .map(|i| ((i as f32) * 0.23).cos() * 0.5)
            .collect();
        let path = dir.join("tiny_lora.safetensors");
        let down = mlx_rs::Array::from_slice(&a, &[2, 32]);
        let up = mlx_rs::Array::from_slice(&b, &[64, 2]);
        let entries: Vec<(&str, &mlx_rs::Array)> = vec![
            ("transformer_blocks.0.ff.net.2.lora_A.weight", &down),
            ("transformer_blocks.0.ff.net.2.lora_B.weight", &up),
        ];
        let meta = std::collections::HashMap::from([
            ("format".to_string(), "pt".to_string()),
            ("alpha".to_string(), "2".to_string()),
        ]);
        mlx_rs::Array::save_safetensors(entries, Some(&meta), &path).unwrap();
        path
    }
}

/// SW-6060: RefMods compose with first/last keyframes through the **real provider render** —
/// `Generator::generate`, the shared task resolver (the base checkpoint, grounded keyframe
/// presentation), `generate_composed`, the composed packed layout (keyframe anchors on the target
/// canvas then RefMod rows), the packed DiT and the scheduler. Both the keyframes and the RefMods
/// reach the render; an explicit reference checkpoint is honoured.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn refmods_compose_with_first_last_keyframes_through_the_provider() {
    use sw6060::*;
    let (_root, generator) = fixture_generator();
    let keyframes = |seed: u8| {
        vec![
            Conditioning::Keyframe {
                image: picture(256, 256, seed),
                frame_idx: 0,
                strength: 1.0,
            },
            Conditioning::Keyframe {
                image: picture(256, 256, seed.wrapping_add(9)),
                frame_idx: -1,
                strength: 1.0,
            },
        ]
    };
    let with_refmod = |kf: u8, rm: f32| {
        let mut c = keyframes(kf);
        c.push(refmod(2, rm));
        request(c)
    };
    let a = with_refmod(1, 0.0);
    let (task, resolution) = MiniMaxH3Task::resolve_request(&a).unwrap();
    assert_eq!(task, MiniMaxH3Task::Fl2va);
    assert_eq!(resolution.checkpoint, mlx_gen::gen_core::H3Checkpoint::Base);
    assert!(resolution.is_composed());
    let (first, audio) = render(&generator, &a);
    assert_eq!(first.len(), 124);
    assert_eq!(audio.channels, 2);
    assert_eq!(render(&generator, &a).0[0].pixels, first[0].pixels);
    let other_refmod = render(&generator, &with_refmod(1, 3.0)).0;
    assert_ne!(
        other_refmod[0].pixels, first[0].pixels,
        "the RefMod reaches the render"
    );
    let other_keyframes = render(&generator, &with_refmod(77, 0.0)).0;
    assert_ne!(
        other_keyframes[0].pixels, first[0].pixels,
        "the keyframes reach the render"
    );
    // The same composition on an explicit reference checkpoint resolves to it and renders.
    let mut on_reference = with_refmod(1, 0.0);
    on_reference.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Reference);
    assert_eq!(
        MiniMaxH3Task::resolve_request(&on_reference).unwrap().0,
        MiniMaxH3Task::Ref2va
    );
    assert_eq!(render(&generator, &on_reference).0.len(), 124);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::refmods_compose_with_first_last_keyframes_through_the_provider");
}

/// SW-6062: an audio reference whose only visual partner is a RefMod — refused before, accepted by
/// upstream — renders through the **real provider render**: the shared resolver picks the reference
/// checkpoint and the References presentation, the prompt is presented as the `<Audio 1>` label and
/// the prompt through the text-only pass (no vision tower), and the audio reference's rows then the
/// RefMod's rows are packed. Both reach the render; the audio reference alone is still refused.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn an_audio_reference_partnered_only_by_a_refmod_renders_through_the_provider() {
    use sw6060::*;
    let (_root, generator) = fixture_generator();
    let audio = |seed: f32| Conditioning::ReferenceAudio {
        audio: soundtrack(2.0, seed),
        strength: None,
    };
    let with = |audio_seed: f32, refmod_seed: f32| {
        request(vec![audio(audio_seed), refmod(2, refmod_seed)])
    };
    let a = with(0.0, 0.0);
    let (task, resolution) = MiniMaxH3Task::resolve_request(&a).unwrap();
    assert_eq!(task, MiniMaxH3Task::Ref2va);
    assert_eq!(
        resolution.presentation,
        gen_core_h3::h3_task::H3Presentation::References
    );
    let (first, first_audio) = render(&generator, &a);
    assert_eq!(first.len(), 124);
    let (again, again_audio) = render(&generator, &a);
    assert_eq!(again[0].pixels, first[0].pixels, "deterministic");
    assert_eq!(again_audio.samples, first_audio.samples);
    let other_refmod = render(&generator, &with(0.0, 3.0)).0;
    assert_ne!(
        other_refmod[0].pixels, first[0].pixels,
        "the RefMod reaches the render"
    );
    let (other_video, other_audio) = render(&generator, &with(1.7, 0.0));
    assert!(
        other_video[0].pixels != first[0].pixels || other_audio.samples != first_audio.samples,
        "the audio reference reaches the render"
    );
    let alone = generator
        .generate(&request(vec![audio(0.0)]), &mut |_| {})
        .expect_err("audio alone is still refused")
        .to_string();
    assert!(alone.contains("audio"), "{alone}");
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::an_audio_reference_partnered_only_by_a_refmod_renders_through_the_provider");
}

/// SW-6060: clip continuation through the **real provider render** — a first clip with a RefMod
/// on the base checkpoint, then a continuation whose guide clip is the first clip's last 22
/// frames and their soundtrack at frame 0, with the same RefMod, trimmed of the overlap. The
/// guide's motion and audio context both reach the render, the RefMod is carried with the same
/// checkpoint across both clips, and the trim drops exactly the 22 guided frames and their audio.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn clip_continuation_with_refmods_trims_the_overlap_through_the_provider() {
    use sw6060::*;
    let (_root, generator) = fixture_generator();
    let base = |mut r: GenerationRequest| {
        r.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Base);
        r
    };
    // Clip 1: RefMod only, on the base checkpoint.
    let clip1 = base(request(vec![refmod(2, 0.0)]));
    assert_eq!(
        MiniMaxH3Task::resolve_request(&clip1).unwrap().0,
        MiniMaxH3Task::T2va
    );
    let (frames1, audio1) = render(&generator, &clip1);
    assert_eq!(frames1.len(), 124);
    // Its last 22 frames and their audio are the saved continuation context.
    let tail = frames1[124 - 22..].to_vec();
    let start = (102.0 * 32_000.0 / 24.0) as usize;
    let tail_audio = mlx_gen::media::AudioTrack {
        samples: audio1.samples[start * 2..].to_vec(),
        ..audio1.clone()
    };
    let continuation = |rm: Option<f32>, audio: bool, trim: bool| {
        let mut c = vec![Conditioning::GuideClip {
            frames: tail.clone(),
            audio: audio.then(|| tail_audio.clone()),
            frame_idx: 0,
            trim_overlap: trim,
        }];
        if let Some(seed) = rm {
            c.push(refmod(2, seed));
        }
        base(request(c))
    };
    let clip2 = continuation(Some(0.0), true, true);
    assert_eq!(
        MiniMaxH3Task::resolve_request(&clip2).unwrap().1.checkpoint,
        mlx_gen::gen_core::H3Checkpoint::Base,
        "the continuation keeps clip 1's checkpoint"
    );
    let (trimmed, trimmed_audio) = render(&generator, &clip2);
    let (untrimmed, untrimmed_audio) = render(&generator, &continuation(Some(0.0), true, false));
    assert_eq!(untrimmed.len(), 124);
    assert_eq!(trimmed.len(), 124 - 22, "the 22 guided frames are trimmed");
    let dropped = (22.0 * 32_000.0 / 24.0) as usize;
    assert_eq!(
        trimmed_audio.samples.len(),
        untrimmed_audio.samples.len() - dropped * 2,
        "the guided frames' audio is trimmed with them"
    );
    assert_eq!(
        &trimmed_audio.samples[..64],
        &untrimmed_audio.samples[dropped * 2..dropped * 2 + 64]
    );
    // The RefMod, the guide's motion and its audio context each reach the render.
    let no_refmod = render(&generator, &continuation(None, true, false)).0;
    assert_ne!(no_refmod[0].pixels, untrimmed[0].pixels);
    let no_audio = render(&generator, &continuation(Some(0.0), false, false)).0;
    assert_ne!(no_audio[0].pixels, untrimmed[0].pixels);
    assert_ne!(untrimmed[0].pixels, frames1[0].pixels);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::clip_continuation_with_refmods_trims_the_overlap_through_the_provider");
}

/// SW-6060: Ref2VA with native image, video-with-soundtrack and audio references plus RefMods and
/// an H3 LoRA through the **real provider render** — the reference checkpoint, the Ref2VA
/// presentation, native rows then RefMod rows, the adapter folded onto the task DiT. The LoRA and
/// the RefMods each change the render; a first-frame keyframe composes beside the references.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ref2va_native_references_with_refmods_and_a_lora_through_the_provider() {
    use sw6060::*;
    let (root, generator) = fixture_generator();
    let natives = || {
        vec![
            Conditioning::Reference {
                image: picture(128, 96, 3),
                strength: None,
            },
            Conditioning::ReferenceVideo {
                frames: (0..24).map(|i| picture(96, 64, i)).collect(),
                fps: 24.0,
                audio: Some(soundtrack(1.0, 0.3)),
            },
            Conditioning::ReferenceAudio {
                audio: soundtrack(0.5, 1.1),
                strength: None,
            },
        ]
    };
    let with = |rm: Option<f32>| {
        let mut c = natives();
        if let Some(seed) = rm {
            c.push(refmod(1, seed));
        }
        request(c)
    };
    let a = with(Some(0.0));
    let (task, resolution) = MiniMaxH3Task::resolve_request(&a).unwrap();
    assert_eq!(task, MiniMaxH3Task::Ref2va);
    assert_eq!(
        resolution.presentation,
        gen_core_h3::h3_task::H3Presentation::References
    );
    let plain = render(&generator, &a).0;
    assert_eq!(plain.len(), 124);
    assert_ne!(
        render(&generator, &with(None)).0[0].pixels,
        plain[0].pixels,
        "the RefMod reaches the render beside native references"
    );
    let mut lora = generator;
    lora.adapters = vec![AdapterSpec::new(
        tiny_lora(root.path()),
        1.0,
        AdapterKind::Lora,
    )];
    let adapted = render(&lora, &a).0;
    assert_eq!(adapted.len(), 124);
    assert_ne!(
        adapted[0].pixels, plain[0].pixels,
        "the LoRA folds onto the ref2va DiT"
    );
    // A first-frame keyframe composes beside the native references (latent-only anchor).
    let mut keyed = with(Some(0.0));
    keyed.conditioning.insert(
        0,
        Conditioning::Keyframe {
            image: picture(256, 256, 5),
            frame_idx: 0,
            strength: 1.0,
        },
    );
    let keyed_frames = render(&lora, &keyed).0;
    assert_ne!(keyed_frames[0].pixels, adapted[0].pixels);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::ref2va_native_references_with_refmods_and_a_lora_through_the_provider");
}

/// SW-6060 (disabled comparison on the reference checkpoint): a request carrying only
/// zero-strength RefMods on an explicit reference checkpoint renders **identically** to the same
/// request with no RefMods — zero strength removes the contribution — through the real provider
/// render (the plain text-to-video body on `transformer_ref`).
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn zero_strength_refmods_on_the_reference_checkpoint_render_as_none_through_the_provider() {
    use sw6060::*;
    let (_root, generator) = fixture_generator();
    let on_reference = |conditioning: Vec<Conditioning>| {
        let mut r = request(conditioning);
        r.extensions.h3_mut().checkpoint = Some(mlx_gen::gen_core::H3Checkpoint::Reference);
        r
    };
    let mut zero = refmod(2, 0.0);
    if let Conditioning::RefModLatent { strength, .. } = &mut zero {
        *strength = 0.0;
    }
    let disabled = on_reference(vec![zero]);
    let none = on_reference(Vec::new());
    for r in [&disabled, &none] {
        let (task, resolution) = MiniMaxH3Task::resolve_request(r).unwrap();
        assert_eq!(task, MiniMaxH3Task::Ref2va);
        assert!(!resolution.is_composed());
    }
    let (a, a_audio) = render(&generator, &disabled);
    let (b, b_audio) = render(&generator, &none);
    assert_eq!(a.len(), 124);
    assert_eq!(a, b, "zero strength renders exactly as no RefMod");
    assert_eq!(a_audio, b_audio);
    let enabled = render(&generator, &on_reference(vec![refmod(2, 0.0)])).0;
    assert_ne!(
        enabled[0].pixels, a[0].pixels,
        "a non-zero RefMod does change it"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::zero_strength_refmods_on_the_reference_checkpoint_render_as_none_through_the_provider");
}

/// SW-6060: RefMods beside first/last keyframes on the **base** checkpoint with an H3 LoRA,
/// through the real provider render — the adapter folds onto the base DiT on the composed path.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn refmods_and_keyframes_on_base_with_a_lora_through_the_provider() {
    use sw6060::*;
    let (root, generator) = fixture_generator();
    let r = request(vec![
        Conditioning::Keyframe {
            image: picture(256, 256, 2),
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::Keyframe {
            image: picture(256, 256, 11),
            frame_idx: -1,
            strength: 1.0,
        },
        refmod(2, 0.0),
    ]);
    let (task, resolution) = MiniMaxH3Task::resolve_request(&r).unwrap();
    assert_eq!(task, MiniMaxH3Task::Fl2va);
    assert_eq!(resolution.checkpoint, mlx_gen::gen_core::H3Checkpoint::Base);
    let plain = render(&generator, &r).0;
    let mut lora = generator;
    lora.adapters = vec![AdapterSpec::new(
        tiny_lora(root.path()),
        1.0,
        AdapterKind::Lora,
    )];
    let adapted = render(&lora, &r).0;
    assert_eq!(adapted.len(), 124);
    assert_ne!(
        adapted[0].pixels, plain[0].pixels,
        "the LoRA folds onto the base DiT"
    );
    assert_eq!(render(&lora, &r).0, adapted);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::refmods_and_keyframes_on_base_with_a_lora_through_the_provider");
}

/// SW-6060: a **Turbo-shaped** request — a distillation adapter, a reduced step count and the
/// turbo video shift — with RefMods and a first-frame keyframe, through the real provider render.
/// Each Turbo knob reaches the render beside the RefMods.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn turbo_shaped_refmod_request_through_the_provider() {
    use sw6060::*;
    let (root, mut generator) = fixture_generator();
    generator.adapters = vec![AdapterSpec::new(
        tiny_lora(root.path()),
        1.0,
        AdapterKind::Lora,
    )];
    let turbo = |steps: u32, shift: Option<f32>| {
        let mut r = request(vec![
            Conditioning::Keyframe {
                image: picture(256, 256, 4),
                frame_idx: 0,
                strength: 1.0,
            },
            refmod(2, 0.5),
            refmod(1, 1.5),
        ]);
        r.steps = Some(steps);
        r.scheduler_shift = shift;
        r
    };
    let fast = render(&generator, &turbo(4, Some(6.0))).0;
    assert_eq!(fast.len(), 124);
    assert_ne!(
        render(&generator, &turbo(4, None)).0[0].pixels,
        fast[0].pixels,
        "the turbo shift reaches the schedule"
    );
    assert_ne!(
        render(&generator, &turbo(2, Some(6.0))).0[0].pixels,
        fast[0].pixels,
        "the step count reaches the schedule"
    );
    let mut bare = generator;
    bare.adapters.clear();
    assert_ne!(
        render(&bare, &turbo(4, Some(6.0))).0[0].pixels,
        fast[0].pixels,
        "the adapter reaches the DiT"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::turbo_shaped_refmod_request_through_the_provider");
}

#[test]
fn continuity_publication_respects_the_final_cancellation_boundary() {
    use gen_core_h3::h3_continuity::prepare;
    use mlx_gen::gen_core::h3_continuity::{
        H3CarryCapture, H3CarryGeometry, H3CarrySink, H3Continuity,
    };
    use mlx_gen::gen_core::H3Checkpoint;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let cancel = mlx_gen::CancelFlag::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut request = GenerationRequest::default();
    let call_count = Arc::clone(&calls);
    let sink_cancel = cancel.clone();
    request.extensions.h3_mut().continuity = Some(H3Continuity {
        capture: Some(H3CarryCapture {
            tail_frames: 1,
            head_frames: None,
            sink: H3CarrySink::new(move |_| {
                call_count.fetch_add(1, Ordering::Relaxed);
                sink_cancel.cancel();
            }),
        }),
        ..Default::default()
    });
    let mut plan = prepare(
        &request,
        &H3CarryGeometry {
            width: 32,
            height: 32,
            frames: 124,
            video_rows_per_latent: 1,
            video_features: 1,
            audio_channels: 0,
            audio_features: 0,
        },
        H3Checkpoint::Base,
        [9; 32],
    )
    .unwrap()
    .unwrap();
    plan.record_sampling(1, 4, 1.0, 12.0);
    let publication = || {
        plan.build_publication(Some(vec![1.0]), vec![2.0], None, None, None)
            .unwrap()
    };

    let canceled = mlx_gen::CancelFlag::default();
    canceled.cancel();
    assert!(matches!(
        finish_generation((1, Some(publication())), true, &canceled),
        Err(mlx_gen::gen_core::Error::Canceled)
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        finish_generation((1, Some(publication())), true, &cancel).unwrap(),
        1
    );
    assert!(
        cancel.is_cancelled(),
        "the sink canceled only after the commit point"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn native_memory_prepare_prices_the_unified_carry_allowance_once() {
    use mlx_gen::gen_core::{
        h3_continuity::{H3CarryCapture, H3CarrySink, H3Continuity},
        LoadShape, MemoryStrategy,
    };

    let root = tempfile::tempdir().expect("fixture root");
    weightless_snapshot(root.path());
    let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()))
        .with_load_shape(LoadShape::DeferredMaterialization);
    let model = load(&spec).expect("weights-free load");
    let contract = model
        .memory_strategy_contract()
        .expect("loaded memory contract");
    let mut context =
        crate::memory_strategy::registered_fixture(&spec, contract, MemoryStrategy::BoundedDecode)
            .expect("bounded decode contexts")
            .into_iter()
            .next()
            .expect("text-to-video context")
            .context;
    let mut req = GenerationRequest {
        prompt: "a lighthouse".into(),
        width: context.geometry.width,
        height: context.geometry.height,
        frames: Some(context.geometry.frames),
        ..Default::default()
    };
    let baseline = context.predicted_peak_bytes;
    let mut plain = req.clone();
    let mut ordinary = model
        .prepare_memory_execution(&plain, &context, None)
        .unwrap()
        .unwrap();
    ordinary.apply_to_request(&mut plain).unwrap();
    ordinary.validate_admitted_request(&plain).unwrap();
    req.extensions.h3_mut().continuity = Some(H3Continuity {
        capture: Some(H3CarryCapture {
            tail_frames: 39,
            head_frames: None,
            sink: H3CarrySink::new(|_| panic!("native memory preparation must not publish")),
        }),
        ..Default::default()
    });
    let allowance = crate::drivers::render_video_plan_for_request(&req)
        .unwrap()
        .continuity_memory_allowance()
        .unwrap()
        .combined_bytes();
    assert!(allowance > 0);
    let assert_continuity_refusal = |error: mlx_gen::gen_core::Error| {
        assert!(error.to_string().contains("admitted"), "{error}");
    };
    assert_continuity_refusal(ordinary.apply_to_request(&mut req).unwrap_err());
    let mut added = req.clone();
    added.memory = plain.memory;
    assert_continuity_refusal(ordinary.validate_admitted_request(&added).unwrap_err());
    assert_continuity_refusal(
        ordinary
            .execution()
            .validate_admitted_request(&added)
            .unwrap_err(),
    );
    drop(ordinary);
    context.budget.total_bytes = baseline + allowance - 1;
    let refusal = model
        .prepare_memory_execution(&req, &context, None)
        .err()
        .expect("one byte below the carry budget must be refused");
    assert!(
        refusal.to_string().contains("exceeds effective budget"),
        "{refusal}"
    );
    context.budget.total_bytes += 1;
    let mut admitted = model
        .prepare_memory_execution(&req, &context, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        admitted.execution().predicted_peak_bytes,
        baseline + allowance
    );
    admitted.apply_to_request(&mut req).unwrap();
    admitted.validate_admitted_request(&req).unwrap();
    admitted
        .execution()
        .validate_admitted_request(&req.clone())
        .unwrap();
    req.extensions
        .h3_mut()
        .continuity
        .as_mut()
        .unwrap()
        .capture
        .as_mut()
        .unwrap()
        .tail_frames = 56;
    assert_continuity_refusal(admitted.apply_to_request(&mut req).unwrap_err());
    assert_continuity_refusal(admitted.validate_admitted_request(&req).unwrap_err());
    assert_continuity_refusal(
        admitted
            .execution()
            .validate_admitted_request(&req)
            .unwrap_err(),
    );
}

/// SW-7522: the video routes declare the one H3 NAG capability, resolve and report an active
/// request on text-to-video, keyframe and reference routes, treat phi or alpha 0 as no NAG, and
/// refuse CFG, a CFG negative prompt, PAG, a blank NAG prompt and NAG beside Veda sparse attention
/// — typed, before any weight is read. No forward runs.
#[test]
fn video_nag_capability_resolves_reports_and_refuses_cfg_pag_and_veda() {
    use mlx_gen::gen_core::{NagConfig, NagExecutionReport, PagConfig, VedaRequest};
    let caps = descriptor().capabilities;
    let capability = gen_core_h3::h3_image_nag::minimax_h3_video_nag_capability();
    assert_eq!(caps.nag, Some(capability));
    let dit = crate::dit::MiniMaxH3DitConfig::default();
    let workspace = capability.workspace.unwrap();
    assert_eq!(
        [
            workspace.hidden_size,
            workspace.intermediate_size,
            workspace.text_embedding_width,
            workspace.image_patch_edge,
        ],
        [
            dit.num_attention_heads * dit.attention_head_dim,
            dit.ffn_dim,
            dit.text_dim,
            // One DiT row per 32 x 32 pixels of a frame: the VAE's 16x stride by the 2x2 patch.
            SPATIAL_STRIDE as i32,
        ]
        .map(|n| n as u32)
    );

    let guided = |conditioning: Vec<Conditioning>| {
        let mut req = with(conditioning);
        req.features.nag = Some(NagConfig {
            negative_prompt: "blurry, distorted".into(),
            ..Default::default()
        });
        req
    };
    let keyframe = Conditioning::Keyframe {
        image: image(576, 320),
        frame_idx: 0,
        strength: 1.0,
    };
    let routes = [vec![], vec![keyframe], vec![image_ref()]];
    for conditioning in &routes {
        let req = guided(conditioning.clone());
        validate_request(&caps, &req).unwrap();
        let nag = caps.resolve_nag(&req).unwrap().unwrap();
        assert_eq!(
            nag.execution_report(DEFAULT_STEPS),
            NagExecutionReport {
                phi: 4.0,
                tau: 2.5,
                alpha: 0.25,
                active_steps: DEFAULT_STEPS,
            }
        );
    }
    for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
        let mut off = guided(vec![]);
        let nag = off.features.nag.as_mut().unwrap();
        (nag.phi, nag.alpha) = (phi, alpha);
        validate_request(&caps, &off).unwrap();
        assert!(caps.resolve_nag(&off).unwrap().is_none());
    }

    type Change = fn(&mut GenerationRequest);
    let refused: [(&str, Change); 4] = [
        ("CFG", |r| r.guidance = Some(4.0)),
        ("a CFG negative prompt", |r| {
            r.negative_prompt = Some("low quality".into())
        }),
        ("PAG", |r| {
            r.features.pag = Some(PagConfig {
                scale: 1.2,
                ..Default::default()
            })
        }),
        ("a blank NAG prompt", |r| {
            r.features.nag.as_mut().unwrap().negative_prompt = " ".into()
        }),
    ];
    for (what, change) in refused {
        let mut req = guided(vec![]);
        change(&mut req);
        assert!(validate_request(&caps, &req).is_err(), "{what}");
    }
    let veda = |mut req: GenerationRequest| {
        req.extensions.h3_mut().veda = Some(VedaRequest {
            enabled: true,
            ..Default::default()
        });
        req
    };
    for conditioning in &routes {
        assert!(matches!(
            validate_request(&caps, &veda(guided(conditioning.clone()))),
            Err(Error::Unsupported(message)) if message.contains("Veda")
        ));
    }
    // Veda alone, and Veda beside NAG off, still validate.
    let mut off = veda(guided(vec![]));
    off.features.nag.as_mut().unwrap().phi = 0.0;
    validate_request(&caps, &off).unwrap();
    let mut plain = off;
    plain.features.nag = None;
    validate_request(&caps, &plain).unwrap();
}

/// SW-7522 AC2 through the **real provider render**: on the text-to-video arm, first/last
/// keyframes beside a RefMod (vision-grounded caption, anchor rows) and native references
/// (vision-grounded caption, reference clip with its soundtrack, standalone audio), NAG off
/// (phi or alpha 0) renders bit-identically to a request without NAG and reports nothing; an
/// active NAG binds the negative caption, changes the render and reports every step guided.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn video_nag_through_the_provider_is_bit_identical_off_and_guides_every_route() {
    use mlx_gen::gen_core::{Conditioning, GenerationOutput, NagConfig, NagExecutionReport};
    use sw6060::*;
    let (_root, generator) = fixture_generator();
    let keyframes = vec![
        Conditioning::Keyframe {
            image: picture(256, 256, 1),
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::Keyframe {
            image: picture(256, 256, 10),
            frame_idx: -1,
            strength: 1.0,
        },
        refmod(2, 0.0),
    ];
    let references = vec![
        Conditioning::Reference {
            image: picture(128, 96, 3),
            strength: None,
        },
        Conditioning::ReferenceVideo {
            frames: (0..24).map(|i| picture(96, 64, i)).collect(),
            fps: 24.0,
            audio: Some(soundtrack(1.0, 0.3)),
        },
        Conditioning::ReferenceAudio {
            audio: soundtrack(0.5, 1.1),
            strength: None,
        },
    ];
    let with_nag = |req: &GenerationRequest, phi: f32, alpha: f32| {
        let mut req = req.clone();
        req.features.nag = Some(NagConfig {
            negative_prompt: "blurry, distorted".into(),
            phi,
            tau: 2.5,
            alpha,
        });
        req
    };
    let report = |req: &GenerationRequest| {
        let report = generator.generate_with_report(req, &mut |_| {}).unwrap();
        let Some(GenerationOutput::Video {
            frames,
            audio: Some(audio),
            ..
        }) = report.output
        else {
            panic!("a video render with audio")
        };
        let pixels: Vec<Vec<u8>> = frames.into_iter().map(|f| f.pixels).collect();
        (pixels, audio.samples, report.nag)
    };
    for (route, conditioning) in [
        ("t2va", vec![]),
        ("fl2va", keyframes),
        ("ref2va", references),
    ] {
        let plain = request(conditioning);
        let (_, resolution) = MiniMaxH3Task::resolve_request(&plain).unwrap();
        assert_eq!(resolution.is_composed(), route != "t2va", "{route}");
        assert_eq!(
            resolution.presentation,
            match route {
                "t2va" => gen_core_h3::h3_task::H3Presentation::Text,
                "fl2va" => gen_core_h3::h3_task::H3Presentation::GroundedKeyframes,
                _ => gen_core_h3::h3_task::H3Presentation::References,
            },
            "{route}"
        );
        let (frames, audio, nag) = report(&plain);
        assert_eq!(nag, None, "{route}");
        let off: &[(f32, f32)] = if route == "t2va" {
            &[(0.0, 0.25), (4.0, 0.0)]
        } else {
            &[(0.0, 0.25)]
        };
        for &(phi, alpha) in off {
            let (off_frames, off_audio, off_nag) = report(&with_nag(&plain, phi, alpha));
            assert_eq!(off_nag, None, "{route}: NAG off reports nothing");
            assert!(
                off_frames == frames,
                "{route}: NAG off is bit-identical video"
            );
            assert!(
                off_audio == audio,
                "{route}: NAG off is bit-identical audio"
            );
        }
        let (guided, _, guided_nag) = report(&with_nag(&plain, 4.0, 0.25));
        assert_eq!(
            guided_nag,
            Some(NagExecutionReport {
                phi: 4.0,
                tau: 2.5,
                alpha: 0.25,
                active_steps: 3,
            }),
            "{route}"
        );
        assert_eq!(guided.len(), frames.len(), "{route}");
        assert!(
            guided != frames,
            "{route}: the negative prompt reaches the render"
        );
    }

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::video_nag_through_the_provider_is_bit_identical_off_and_guides_every_route");
}
