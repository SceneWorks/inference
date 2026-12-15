//! MiniMax-H3-Image renders with NAG off and on (SW-7517): one 1024x1024 q4 image per case, from
//! text and as an edit, the edit with each way to encode its negative prompt.
use std::path::PathBuf;

use gen_core_h3::h3_image_nag::NegativeEdit;
use gen_core_testkit::nag_render::{self, Case, Measured, H3_IMAGE_EDIT, H3_IMAGE_TEXT_TO_IMAGE};
use mlx_gen::gen_core::Generator;

/// `negative_edit` chooses how a NAG edit encodes its negative prompt; `None` keeps the default.
fn render(case: Case, negative_edit: Option<NegativeEdit>) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    let mut generator =
        mlx_gen_minimax_h3::h3_image::model::load_image(&nag_render::h3_image_q4_spec())
            .expect("load MiniMax-H3-Image q4");
    if let Some(variant) = negative_edit {
        generator.set_nag_negative_edit(variant);
    }
    mlx_rs::memory::clear_cache();
    mlx_rs::memory::reset_peak_memory();
    nag_render::run(&case, &generator, &output, &|request, progress| {
        let completed = generator.generate_with_execution_report(request, progress)?;
        mlx_gen::testing::nag::assert_nag_attention_recorded(request, &completed.execution);
        Ok(Measured {
            report: completed.generation,
            peak_memory_bytes: Some(mlx_rs::memory::get_peak_memory() as u64),
            facts: serde_json::json!({
                "negative_edit": negative_edit.map(|variant| format!("{variant:?}")),
                "execution": completed.execution,
            }),
        })
    });
    #[cfg(target_os = "macos")]
    crate::model_inference_device::record_model_inference_device();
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
