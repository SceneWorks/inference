//! One 1024x1024 Krea 2 Turbo Q4 render with NAG on per case (SW-7516), to compare the output of
//! two source revisions. Built with `flash-attn`, the attention path that `runtime-cuda` ships.
#![cfg(all(feature = "cuda", feature = "model-inference-proof"))]

use std::path::{Path, PathBuf};

use candle_gen::fused_attention::attention_path_counts;
use candle_gen::gen_core::{AdapterKind, AdapterSpec, Generator, LoadSpec, WeightsSource};
use candle_gen::testkit::{
    cuda_mempool_used_high_bytes, generate_nag_probe_report, reset_cuda_mempool_high_water,
};
use gen_core_testkit::krea_nag_render::{run_edit, run_text_to_image, Execute};

/// The shared proof body for one route: `krea_nag_render::{run_text_to_image, run_edit}`.
type Run = fn(&dyn Generator, &Path, &Execute<'_>);

fn spec() -> LoadSpec {
    LoadSpec::new(WeightsSource::Dir(PathBuf::from(
        std::env::var_os("KREA_TURBO_DIR")
            .expect("set KREA_TURBO_DIR to the pinned Q4 tier directory"),
    )))
}

fn render(generator: &dyn Generator, run: Run) {
    let output = PathBuf::from(
        std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
    );
    assert!(
        reset_cuda_mempool_high_water(0),
        "reset CUDA live-allocation peak"
    );
    run(generator, &output, &|request, progress| {
        let before = attention_path_counts();
        // The budget argument applies only to a request with chunked attention.
        let report = generate_nag_probe_report(generator, request, progress, "krea", 0)?;
        let counts = attention_path_counts().since(&before);
        assert!(counts.flash > 0, "{counts:?}");
        let facts = serde_json::json!({
            "attention_paths": format!("{counts:?}"),
            "cuda_pool_peak_live_bytes": cuda_mempool_used_high_bytes(0),
        });
        Ok((report, facts))
    });
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn krea_nag_text_to_image_render() {
    let generator = candle_gen_krea::load(&spec()).expect("load Krea 2 Turbo Q4");
    render(generator.as_ref(), run_text_to_image);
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
    let generator = candle_gen_krea::load_turbo_edit(&spec).expect("load Krea 2 Turbo Edit Q4");
    render(generator.as_ref(), run_edit);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED nag_render_real_weights::krea_nag_edit_render");
}
