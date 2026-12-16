//! MiniMax-H3-Image renders with NAG off and on (SW-7517): one 1024x1024 q4 image per case, from
//! text and as an edit. Built with `flash-attn`, the attention path that `runtime-cuda` ships.
#![cfg(all(feature = "cuda", feature = "model-inference-proof"))]

use std::path::PathBuf;

use candle_gen::fused_attention::attention_path_counts;
use candle_gen::testkit::{
    cuda_mempool_used_high_bytes, generate_nag_probe_report, reset_cuda_mempool_high_water,
};
use candle_gen_minimax_h3::image_model::MiniMaxH3Image;
use gen_core_testkit::nag_render::{self, Case, Measured, H3_IMAGE_EDIT, H3_IMAGE_TEXT_TO_IMAGE};

fn render(case: Case) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    let generator =
        MiniMaxH3Image::load(&nag_render::h3_image_q4_spec()).expect("load MiniMax-H3-Image q4");
    assert!(
        reset_cuda_mempool_high_water(0),
        "reset CUDA live-allocation peak"
    );
    nag_render::run(&case, &generator, &output, &|request, progress| {
        let before = attention_path_counts();
        let report = generate_nag_probe_report(&generator, request, progress, "minimax_h3", 0)?;
        Ok(Measured {
            report,
            peak_memory_bytes: cuda_mempool_used_high_bytes(0),
            facts: serde_json::json!({
                "attention_paths": format!("{:?}", attention_path_counts().since(&before)),
            }),
        })
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_text_to_image_render() {
    let case = Case {
        nag: false,
        ..H3_IMAGE_TEXT_TO_IMAGE
    };
    render(case);
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_text_to_image_render"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_nag_text_to_image_render() {
    render(H3_IMAGE_TEXT_TO_IMAGE);
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_nag_text_to_image_render"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_edit_render() {
    let case = Case {
        nag: false,
        ..H3_IMAGE_EDIT
    };
    render(case);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_edit_render");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_nag_edit_render() {
    render(H3_IMAGE_EDIT);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_nag_edit_render");
}

/// The edit at twice the default NAG strength (phi 8, alpha 0.5), to tell a default that is too weak
/// for edits from a negative the edit cannot suppress at all.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_strong_nag_edit_render() {
    render(Case {
        nag_strength: Some((8.0, 0.5)),
        ..H3_IMAGE_EDIT
    });
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_strong_nag_edit_render"
    );
}

/// The edit at twice the default phi with the default alpha (phi 8, alpha 0.25): the strong render
/// suppressed the footprints but drifted from the reference, and this separates phi from alpha.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_strong_phi_nag_edit_render() {
    render(Case {
        nag_strength: Some((8.0, 0.25)),
        ..H3_IMAGE_EDIT
    });
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_strong_phi_nag_edit_render"
    );
}
