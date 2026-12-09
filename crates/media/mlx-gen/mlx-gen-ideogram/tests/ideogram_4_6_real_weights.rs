//! Explicit registry proof using the pinned official Ideogram 4.6 BF16 checkpoint.

use std::path::PathBuf;

use gen_core_family::ideogram_4_6::artifacts::{pack_dev_snapshot, AffineComponent, AffineTier};
use mlx_gen::gen_core::{GenerationMemory, TransformerComponent};
use mlx_gen::{LoadShape, LoadSpec, OffloadPolicy, Quant, WeightsSource};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_generation_and_edit() {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let generator = mlx_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load(
            "ideogram_4_6_dev",
            &LoadSpec::new(WeightsSource::Dir(snapshot)),
        )
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run(generator.as_ref(), &output);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_generation_and_edit_sequential() {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let spec = LoadSpec::new(WeightsSource::Dir(snapshot))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
    let generator = mlx_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &spec)
        .expect("registered Ideogram 4.6 model");
    let memory = GenerationMemory {
        stage_residency: true,
        stream_transformer_blocks: true,
        transformer_window_size: Some(4),
        transformer_window_component: Some(TransformerComponent::Dit),
        ..Default::default()
    };
    gen_core_testkit::ideogram_4_6_probe::run_with_memory(
        generator.as_ref(),
        &output,
        Some(memory),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_generation_and_edit_sequential");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_magic_prompt() {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let spec = LoadSpec::new(WeightsSource::Dir(snapshot))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
    let generator = mlx_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &spec)
        .expect("registered Ideogram 4.6 model");
    let memory = GenerationMemory {
        stage_residency: true,
        stream_transformer_blocks: true,
        transformer_window_size: Some(4),
        transformer_window_component: Some(TransformerComponent::Dit),
        ..Default::default()
    };
    gen_core_testkit::ideogram_4_6_probe::run_magic_prompt(generator.as_ref(), &output, memory);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_magic_prompt");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_q4_generation_and_edit() {
    run_affine(Quant::Q4, AffineTier::Q4);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_q4_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_q8_generation_and_edit() {
    run_affine(Quant::Q8, AffineTier::Q8);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_q8_generation_and_edit");
}

fn run_affine(quant: Quant, tier: AffineTier) {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let installed = tempfile::tempdir().expect("owned affine conversion directory");
    let pack = installed.path().join("affine-pack");
    pack_dev_snapshot(&snapshot, &pack, tier).expect("derive the selected gated pack");
    std::fs::copy(
        pack.join("ideogram-affine-pack.json"),
        output.join("ideogram-affine-pack.json"),
    )
    .expect("publish affine manifest receipt");
    let component = |kind| WeightsSource::Dir(pack.join(tier.component_subdir(kind)));
    let spec = LoadSpec::new(WeightsSource::Dir(snapshot))
        .with_resolved_route("ideogram_4_6_dev")
        .with_quant(quant)
        .with_component(
            AffineComponent::Transformer.id(),
            component(AffineComponent::Transformer),
        )
        .with_component(
            AffineComponent::TextEncoder.id(),
            component(AffineComponent::TextEncoder),
        )
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
    let generator = mlx_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &spec)
        .expect("registered Ideogram 4.6 affine model");
    gen_core_testkit::ideogram_4_6_probe::run_with_memory(
        generator.as_ref(),
        &output,
        Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(4),
            transformer_window_component: Some(TransformerComponent::Dit),
            ..Default::default()
        }),
    );
}

/// The dedicated training lane supplies its own scratch output and the authenticated BF16
/// snapshot. Exercise the registered trainer and generator together, including on-disk reload.
fn train_and_reload(edit: bool) {
    use mlx_gen::train::ideogram_4_6::{self as contract, adapters};
    use mlx_gen::{
        gen_core::{
            self,
            train::{TrainingItem, TrainingProgress, TrainingRequest},
        },
        AdapterKind, AdapterSpec, CancelFlag, GenerationOutput, GenerationRequest,
    };
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let root =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"))
            .join(if edit { "paired" } else { "captioned" });
    std::fs::create_dir_all(&root).unwrap();
    let pixels = |flip| {
        image::RgbImage::from_fn(256, if flip { 288 } else { 256 }, |x, y| {
            let a = (x / 32 + y / 32) % 2 == 0;
            image::Rgb(if a ^ flip {
                [229, 31, 41]
            } else {
                [30, 65, 218]
            })
        })
    };
    let target = root.join("target.png");
    let reference = root.join("reference.png");
    pixels(false).save(&target).unwrap();
    pixels(true).save(&reference).unwrap();
    let prompt = if edit {
        "Swap the red and blue squares."
    } else {
        "A red and blue checkerboard."
    };
    let item = if edit {
        TrainingItem::edit_pair(target, prompt.into(), vec![reference.clone()])
    } else {
        TrainingItem::captioned(target, prompt.into())
    };
    let mut config = contract::default_training_config();
    config.rank = 4;
    config.alpha = 4.;
    config.resolution = 256;
    config.learning_rate = 1e-3;
    config.steps = 3;
    config.save_every = 2;
    // The seeded draw keeps conditioning twice and selects the empty bundle on update three.
    config.seed = 8;
    config.cache_latents = edit;
    // Default surface, with the same 34 blocks and 238 independent projections as the release recipe.
    let req = TrainingRequest {
        items: vec![item],
        config,
        output_dir: root.clone(),
        file_name: "trained.safetensors".into(),
        trigger_words: vec![],
        cancel: CancelFlag::new(),
    };
    let reg = mlx_gen_ideogram::provider_registry().unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(snapshot));
    let mut gen_req = GenerationRequest {
        prompt: prompt.into(),
        width: 256,
        height: 256,
        seed: Some(37),
        ..Default::default()
    };
    if edit {
        gen_req
            .conditioning
            .push(gen_core::Conditioning::Reference {
                image: mlx_gen::train::dataset::decode_image(&reference).unwrap(),
                strength: None,
            });
    }
    let render = |spec: &LoadSpec, request: &GenerationRequest| {
        let generator = reg.load(contract::TRAINER_ID, spec).unwrap();
        let GenerationOutput::Images(mut images) =
            generator.generate(request, &mut |_| {}).unwrap()
        else {
            panic!("expected images")
        };
        assert_eq!(images.len(), 1);
        images.pop().unwrap()
    };
    let baseline = render(&spec, &gen_req);
    let mut trainer = reg.load_trainer(contract::TRAINER_ID, &spec).unwrap();
    trainer.validate(&req).unwrap();
    let mut losses = Vec::new();
    let trained = trainer
        .train(&req, &mut |event| {
            if let TrainingProgress::Training { loss, .. } = event {
                assert!(loss.is_finite() && loss > 0.);
                losses.push(loss);
            }
        })
        .unwrap();
    assert_eq!(trained.steps, 3);
    assert_eq!(losses.len(), req.config.steps as usize);
    drop(trainer);
    let raw = &trained.adapter_path;
    let ema = root.join("ema/trained.safetensors");
    let keys = adapters::resolve_targets(&[]).unwrap();
    for path in [raw, &ema] {
        let layout = gen_core::weightsmeta::safetensors_file_tensor_locations(path).unwrap();
        let projections = adapters::inspect_layout(path, &layout, None, |_| {
            panic!("Diffusers factor-only export")
        })
        .unwrap();
        adapters::verify_targets(&projections, &keys).unwrap();
        assert_eq!(layout.tensors.len(), 476);
        let mut reader = mlx_gen::safetensors_stream::SafetensorsStreamReader::open(path).unwrap();
        assert_eq!(
            reader.metadata("trainingMode"),
            Some(if edit { "edit" } else { "captioned" })
        );
        let bytes = reader
            .read_bytes("transformer.layers.0.attention.to_q.lora_B.weight")
            .unwrap();
        let vals = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert!(vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| *v != 0.));
    }
    let raw_hash = gen_core::snapshot_inventory::sha256_file(raw).unwrap();
    let ema_hash = gen_core::snapshot_inventory::sha256_file(&ema).unwrap();
    assert_ne!(raw_hash, ema_hash);
    spec.adapters
        .push(AdapterSpec::new(raw.clone(), 1., AdapterKind::Lora));
    let adapted = render(&spec, &gen_req);
    let changed = baseline
        .pixels
        .iter()
        .zip(&adapted.pixels)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 0,
        "reloading the learned factors must change the same-seed render"
    );
    for (name, img) in [("base", &baseline), ("reload", &adapted)] {
        image::save_buffer(
            root.join(format!("{name}.png")),
            &img.pixels,
            img.width,
            img.height,
            image::ColorType::Rgb8,
        )
        .unwrap();
    }
    gen_req.guidance = Some(2.);
    let guided = render(&spec, &gen_req);
    assert_ne!(adapted.pixels, guided.pixels);
    use gen_core::snapshot_inventory::hex_lower;
    let receipt = serde_json::json!({
        "trainer": contract::TRAINER_ID,
        "backend": "mlx",
        "mode": if edit { "edit" } else { "captioned" },
        "kernel": if edit { contract::EDIT_KERNEL } else { contract::CAPTIONED_KERNEL },
        "baseModel": contract::TRAINER_ID,
        "family": contract::FAMILY,
        "rank": req.config.rank,
        "alpha": req.config.alpha,
        "optimizer_updates": trained.steps / req.config.gradient_accumulation,
        "losses": losses,
        "steps": trained.steps,
        "targets": keys.len(),
        "training_seed": req.config.seed,
        "seed": gen_req.seed.unwrap(),
        "changed_rgb_bytes": changed,
        "sha256": hex_lower(&raw_hash),
        "ema_sha256": hex_lower(&ema_hash),
        "request_fingerprint": mlx_gen::train::resume::request_fingerprint(&req).unwrap()
    });
    std::fs::write(
        root.join("training-receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "dedicated Ideogram 4.6 MLX training workflow with authenticated real weights"]
fn trains_captioned_and_reloads() {
    train_and_reload(false);
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::trains_captioned_and_reloads"
    );
}

#[test]
#[ignore = "dedicated Ideogram 4.6 MLX training workflow with authenticated real weights"]
fn trains_edit_pair_and_reloads() {
    train_and_reload(true);
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::trains_edit_pair_and_reloads"
    );
}
