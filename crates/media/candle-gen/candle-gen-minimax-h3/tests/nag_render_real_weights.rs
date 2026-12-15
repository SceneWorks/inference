//! MiniMax-H3-Image renders with NAG off and on (SW-7517): one 1024x1024 q4 image per case, from
//! text and as an edit, the edit with each way to encode its negative prompt. Built with
//! `flash-attn`, the attention path that `runtime-cuda` ships.
#![cfg(all(feature = "cuda", feature = "model-inference-proof"))]

use std::path::PathBuf;

use candle_gen::fused_attention::attention_path_counts;
use candle_gen::testkit::{
    cuda_mempool_used_high_bytes, generate_nag_probe_report, reset_cuda_mempool_high_water,
};
use candle_gen_minimax_h3::image_model::MiniMaxH3Image;
use gen_core_h3::h3_image_nag::NegativeEdit;
use gen_core_testkit::nag_render::{self, Case, Measured, H3_IMAGE_EDIT, H3_IMAGE_TEXT_TO_IMAGE};

/// `negative_edit` chooses how a NAG edit encodes its negative prompt; `None` keeps the default.
fn render(case: Case, negative_edit: Option<NegativeEdit>) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    let mut generator =
        MiniMaxH3Image::load(&nag_render::h3_image_q4_spec()).expect("load MiniMax-H3-Image q4");
    if let Some(variant) = negative_edit {
        generator.set_nag_negative_edit(variant);
    }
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
                "negative_edit": negative_edit.map(|variant| format!("{variant:?}")),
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
    render(case, None);
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_text_to_image_render"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_nag_text_to_image_render() {
    render(H3_IMAGE_TEXT_TO_IMAGE, None);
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
    render(case, None);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_edit_render");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_nag_edit_full_render() {
    render(H3_IMAGE_EDIT, Some(NegativeEdit::Full));
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_nag_edit_full_render"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_image_nag_edit_reuse_render() {
    render(H3_IMAGE_EDIT, Some(NegativeEdit::ReuseVision));
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::h3_image_nag_edit_reuse_render"
    );
}
