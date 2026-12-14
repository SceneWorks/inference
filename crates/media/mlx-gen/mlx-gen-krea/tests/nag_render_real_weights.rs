//! One 1024x1024 Krea 2 Turbo Q4 render with NAG on per case (SW-7516), to compare the output of
//! two source revisions.
use std::path::PathBuf;

use mlx_gen::gen_core::Generator;
use mlx_gen::{AdapterKind, AdapterSpec, LoadSpec, Quant, WeightsSource};

/// The shared proof body for one route: `krea_nag_render::{run_text_to_image, run_edit}`.
type Run = fn(&dyn Generator, &std::path::Path, &gen_core_testkit::krea_nag_render::Execute<'_>);

fn spec() -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(PathBuf::from(
        std::env::var_os("KREA_TURBO_DIR")
            .expect("set KREA_TURBO_DIR to the pinned Q4 tier directory"),
    )))
    .with_quant(Quant::Q4)
}

fn render(generator: &dyn Generator, run: Run) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    mlx_rs::memory::clear_cache();
    mlx_rs::memory::reset_peak_memory();
    run(generator, &output, &|request, progress| {
        let completed = generator.generate_with_execution_report(request, progress)?;
        let facts = serde_json::json!({
            "execution": completed.execution,
            "peak_active_bytes": mlx_rs::memory::get_peak_memory(),
        });
        Ok((completed.generation, facts))
    });
    #[cfg(target_os = "macos")]
    crate::model_inference_device::record_model_inference_device();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_nag_text_to_image_render() {
    let generator = mlx_gen_krea::model::load(&spec()).expect("load Krea 2 Turbo Q4");
    render(
        generator.as_ref(),
        gen_core_testkit::krea_nag_render::run_text_to_image,
    );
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
    render(
        generator.as_ref(),
        gen_core_testkit::krea_nag_render::run_edit,
    );
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::krea_nag_edit_render");
}
