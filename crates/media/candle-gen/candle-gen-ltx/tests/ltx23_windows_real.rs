//! Guarded Candle/CUDA proof of native LTX-2.3 continuous windows.

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ltx23_native_windows_real() {
    let scope = std::env::var("MODEL_INFERENCE_CASE_FQN").ok();
    assert_eq!(
        scope
            .as_deref()
            .filter(|_| cfg!(all(feature = "cuda", feature = "model-inference-proof"))),
        Some("ltx23_windows_real::ltx23_native_windows_real"),
        "requires the registered CUDA model proof"
    );
    #[cfg(feature = "model-inference-proof")]
    {
        use candle_gen::gen_core::{LoadSpec, OffloadPolicy, Precision, Quant, WeightsSource};
        use std::path::PathBuf;

        fn path(key: &str) -> PathBuf {
            std::env::var_os(key)
                .unwrap_or_else(|| panic!("missing proof asset {key}"))
                .into()
        }

        let mut spec = LoadSpec::new(WeightsSource::Dir(path("LTX_CARRY_MODEL_DIR")))
            .with_text_encoder(WeightsSource::Dir(path("LTX_CARRY_GEMMA_DIR")))
            .with_quant(Quant::Q4)
            .with_offload_policy(OffloadPolicy::Sequential);
        spec.precision = Precision::Bf16;
        gen_core_ltx::ltx_windows_proof::verify_windows(
            || candle_gen_ltx::load(&spec).expect("pinned Candle Q4 and dense Gemma"),
            "candle-cuda",
            &path("MODEL_PROOF_OUTPUT_DIR"),
            |path, sheet| {
                image::RgbImage::from_raw(sheet.width, sheet.height, sheet.pixels)
                    .expect("RGB contact sheet")
                    .save(path)
                    .unwrap()
            },
        );
        println!("\nMODEL_INFERENCE_BODY_COMPLETED ltx23_windows_real::ltx23_native_windows_real");
    }
}
