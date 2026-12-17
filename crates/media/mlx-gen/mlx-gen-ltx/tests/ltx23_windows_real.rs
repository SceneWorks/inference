//! Dedicated MLX real-weight proof for continuous two-stage LTX-2.3 video and audio.

#[cfg(feature = "model-inference-proof")]
use mlx_gen::gen_core::SourceInventory;
#[cfg(feature = "model-inference-proof")]
use mlx_gen::{LoadSpec, Quant, WeightsSource};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ltx23_native_windows_real() {
    let scope = std::env::var("MODEL_INFERENCE_CASE_FQN").ok();
    assert_eq!(
        scope
            .as_deref()
            .filter(|_| cfg!(feature = "model-inference-proof")),
        Some("ltx23_windows_real::ltx23_native_windows_real"),
        "requires the registered MLX LTX-2.3 windows model proof"
    );

    #[cfg(feature = "model-inference-proof")]
    {
        let fixture = |name: &str| {
            std::path::PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
        };
        assert!(
            matches!(
                mlx_rs::Stream::task_local_or_default()
                    .get_device()
                    .unwrap()
                    .get_type()
                    .unwrap(),
                mlx_rs::DeviceType::Gpu
            ),
            "the real-weight LTX-2.3 MLX windows proof requires Metal"
        );
        let output = fixture("MODEL_PROOF_OUTPUT_DIR");
        let mut spec = LoadSpec::new(WeightsSource::Dir(fixture("LTX_CARRY_MODEL_DIR")))
            .with_quant(Quant::Q4)
            .with_text_encoder(WeightsSource::Dir(fixture("LTX_CARRY_GEMMA_DIR")));
        let sources =
            SourceInventory::capture(&spec).expect("seal the authenticated proof sources");
        spec.bind_source_inventory(sources)
            .expect("bind the proof sources to the loaded route");

        gen_core_ltx::ltx_windows_proof::verify_windows(
            || mlx_gen_ltx::load(&spec).expect("load the native LTX-2.3 MLX provider"),
            "mlx-metal",
            &output,
            |path, sheet| {
                image::RgbImage::from_raw(sheet.width, sheet.height, sheet.pixels)
                    .expect("RGB contact sheet")
                    .save(path)
                    .expect("write the MLX windows contact sheet");
            },
        );
        println!("MODEL_INFERENCE_BODY_COMPLETED ltx23_windows_real::ltx23_native_windows_real");
    }
}
