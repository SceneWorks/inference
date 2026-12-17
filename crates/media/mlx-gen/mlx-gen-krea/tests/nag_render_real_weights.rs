//! One 1024x1024 Krea 2 Turbo Q4 render with NAG on per case (SW-7516), to compare the output of
//! two source revisions.
use std::path::PathBuf;

use gen_core_testkit::nag_render::{self, Case, Measured, KREA_EDIT, KREA_TEXT_TO_IMAGE};
use mlx_gen::gen_core::Generator;
use mlx_gen::{AdapterKind, AdapterSpec, LoadSpec, Quant, WeightsSource};

fn spec() -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(PathBuf::from(
        std::env::var_os("KREA_TURBO_DIR")
            .expect("set KREA_TURBO_DIR to the pinned Q4 tier directory"),
    )))
    .with_quant(Quant::Q4)
}

fn render(generator: &dyn Generator, case: &Case) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    mlx_rs::memory::clear_cache();
    mlx_rs::memory::reset_peak_memory();
    nag_render::run(case, generator, &output, &|request, progress| {
        let completed = generator.generate_with_execution_report(request, progress)?;
        mlx_gen::testing::nag::assert_nag_attention_recorded(request, &completed.execution);
        Ok(Measured {
            report: completed.generation,
            peak_memory_bytes: Some(mlx_rs::memory::get_peak_memory() as u64),
            facts: serde_json::json!({ "execution": completed.execution }),
        })
    });
    #[cfg(target_os = "macos")]
    crate::model_inference_device::record_model_inference_device();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_nag_text_to_image_render() {
    let generator = mlx_gen_krea::model::load(&spec()).expect("load Krea 2 Turbo Q4");
    render(generator.as_ref(), &KREA_TEXT_TO_IMAGE);
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::krea_nag_text_to_image_render"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_nag_edit_render() {
    let lora = PathBuf::from(
        std::env::var_os("KREA_EDIT_LORA").expect("set KREA_EDIT_LORA to the pinned edit LoRA"),
    );
    let spec = spec().with_adapters(vec![AdapterSpec::new(lora, 1.0, AdapterKind::Lora)]);
    let generator = mlx_gen_krea::model::load_turbo_edit(&spec).expect("load Krea 2 Turbo Edit Q4");
    render(generator.as_ref(), &KREA_EDIT);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::krea_nag_edit_render");
}
