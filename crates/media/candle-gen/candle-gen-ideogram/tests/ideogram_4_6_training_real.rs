//! Registered native Dev training and deployed renderer replay on the pinned BF16 snapshot.

use std::path::PathBuf;

use gen_core_testkit::ideogram_4_6_training_probe::{run, TrainingMode};

fn verify(mode: TrainingMode) {
    let snapshot = PathBuf::from(
        std::env::var_os("IDEOGRAM_4_6_SNAPSHOT").expect("pinned official BF16 snapshot"),
    );
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("private proof output directory"),
    );
    let registry = candle_gen_ideogram::provider_registry().expect("Candle provider registry");
    run(&registry, &snapshot, &output, mode);
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn trains_captioned_and_reloads() {
    verify(TrainingMode::Captioned);
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_training_real::trains_captioned_and_reloads"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn trains_edit_pair_and_reloads() {
    verify(TrainingMode::Edit);
    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_training_real::trains_edit_pair_and_reloads"
    );
}
