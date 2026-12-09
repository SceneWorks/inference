//! Explicit registry proof using the pinned official Ideogram 4.6 BF16 checkpoint.

use std::path::PathBuf;

use mlx_gen::gen_core::{GenerationMemory, TransformerComponent};
use mlx_gen::{LoadShape, LoadSpec, OffloadPolicy, WeightsSource};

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
