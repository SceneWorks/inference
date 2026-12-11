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

fn train_and_reload(mode: gen_core_testkit::ideogram_4_6_training_probe::TrainingMode) {
    let snapshot = PathBuf::from(
        std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned official BF16 snapshot"),
    );
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("private proof output directory"),
    );
    let registry = mlx_gen_ideogram::provider_registry().expect("MLX provider registry");
    gen_core_testkit::ideogram_4_6_training_probe::run(&registry, &snapshot, &output, mode);
}

#[test]
#[ignore = "dedicated Ideogram 4.6 MLX training workflow with authenticated real weights"]
fn trains_captioned_and_reloads() {
    train_and_reload(gen_core_testkit::ideogram_4_6_training_probe::TrainingMode::Captioned);
    #[cfg(feature = "model-inference-proof")]
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::trains_captioned_and_reloads"
    );
}

#[test]
#[ignore = "dedicated Ideogram 4.6 MLX training workflow with authenticated real weights"]
fn trains_edit_pair_and_reloads() {
    train_and_reload(gen_core_testkit::ideogram_4_6_training_probe::TrainingMode::Edit);
    #[cfg(feature = "model-inference-proof")]
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::trains_edit_pair_and_reloads"
    );
}
