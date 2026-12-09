//! Explicit registry proof using the pinned official Ideogram 4.6 BF16 checkpoint.

use std::path::PathBuf;

use candle_gen::gen_core::{LoadSpec, WeightsSource};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_generation_and_edit() {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load(
            "ideogram_4_6_dev",
            &LoadSpec::new(WeightsSource::Dir(snapshot)).with_resolved_route("ideogram_4_6_dev"),
        )
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run(generator.as_ref(), &output);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_magic_prompt() {
    let snapshot =
        PathBuf::from(std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned BF16 snapshot"));
    let output =
        PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"));
    let spec = LoadSpec::new(WeightsSource::Dir(snapshot)).with_resolved_route("ideogram_4_6_dev");
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &spec)
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run_magic_prompt(
        generator.as_ref(),
        &output,
        Default::default(),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_magic_prompt");
}
